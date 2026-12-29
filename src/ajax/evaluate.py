import dataclasses
from typing import Any, Callable, NamedTuple, Optional, TypeVar

import jax
import jax.numpy as jnp
from gymnax.environments.environment import EnvParams
from jax.tree_util import Partial as partial

from ajax.controller import (
    Controller,
    call_expert,
    init_observers,
    observe_features,
    observe_inputs,
)
from ajax.environments.create import (
    add_ajax_wrappers,
    build_record_of,
    prepare_env,
    rebuild_for_evaluation,
    strip_ajax_wrappers,
)
from ajax.environments.interaction import (
    APPLIED_ACTION_KEY,
    applied_action,
    get_raw_obs,
    reset,
    step,
)
from ajax.environments.row_collector import PolicyFn, check_unnormalized_env
from ajax.environments.system_class import env_params_is_batched
from ajax.environments.utils import (
    ExpertInAgentUnits,
    agent_action_to_env,
    agent_episode_length,
    check_if_environment_has_continuous_actions,
    env_action_repeat,
    env_keys,
    flatten_action_column,
    get_action_dim,
    get_env_type,
    get_state_action_shapes,
    steps_in_python,
)
from ajax.networks.memory import tree_where_reset
from ajax.policy import frozen_progress, make_act, normalised_reward

# get_deterministic_action_and_entropy_fn moved with the acting code; its
# name stays importable here, where downstream projects import it from.
from ajax.policy import (
    get_deterministic_action_and_entropy_fn as get_deterministic_action_and_entropy_fn,
)
from ajax.random_keys import derive_key, fold_index
from ajax.state import EnvironmentConfig
from ajax.wrappers import NormalizationInfo

T = TypeVar("T")  # generic type for pytrees

#: The reward rate's evaluation (avg_reward_mode) is APO's reference's,
#: whatever num_episodes is: xtma/apo's rlpyt sampler runs 10 envs sharing
#: 10,000 steps, 1,000 each, and stops once 10 trajectories have ended
#: (apo/experiments/configs/mujoco/apg/mujoco_appo.py:30-32;
#: rlpyt/samplers/parallel/base.py:73).
_RATE_ENVS = 10
_RATE_STEPS = 10_000 // _RATE_ENVS
_RATE_TRAJECTORIES = 10


@dataclasses.dataclass(frozen=True)
class ValueEstimate:
    """An agent's critic, read for the value bias evaluate returns:
    value(agent_state, obs, action) is its estimate (one per env) of the
    return from obs taking action, of the rewards times
    reward_scale discounted by gamma, as its targets are.

    The value function is part of the evaluation's program; gamma and
    reward_scale are its arguments, since a sweep member's are traced
    numbers (ActorCritic.train's sweep)."""

    value: Callable[[Any, jax.Array, jax.Array], jax.Array]
    gamma: float
    reward_scale: float = 1.0


jax.tree_util.register_dataclass(
    ValueEstimate, data_fields=["gamma", "reward_scale"], meta_fields=["value"]
)


def _value_bias(
    values: jax.Array, rewards: jax.Array, running: jax.Array, gamma: float
) -> jax.Array:
    """The mean over the evaluated steps (running; each (steps,
    envs)) of the value estimate minus the return realised from the step:
    its reward and the later ones, discounted by gamma, to the episode's
    end."""

    def back(later: jax.Array, step: tuple) -> tuple[jax.Array, jax.Array]:
        reward, run = step
        realised = run * (reward + gamma * later)
        return realised, realised

    _, realised = jax.lax.scan(
        back, jnp.zeros_like(rewards[0]), (rewards, running), reverse=True
    )
    return jnp.sum(running * (values - realised)) / jnp.maximum(running.sum(), 1.0)


def repeat_first_entry(tree: T, num_repeats: int) -> T:
    return jax.tree.map(
        lambda x: jnp.broadcast_to(x[0], (num_repeats, *x.shape[1:])), tree
    )


def evaluation_physics(env: Any) -> str:
    """The physics engine the evaluation of env's task steps: the training
    env's, but MJX's pure-JAX physics in place of MuJoCo Warp on a device
    that is not a GPU (an asynchronous evaluator on the CPU,
    LoggingConfig.evaluation_device), where Warp cannot run. Both step
    the same model; tasks with contacts drift apart over an episode."""
    physics = build_record_of(env).physics
    device = jax.config.jax_default_device  # set by the evaluator's thread
    platform = getattr(device, "platform", device)
    if physics == "warp" and platform not in (None, "gpu", "cuda"):
        return "jax"
    return physics


def setup_environment(
    env,
    env_params,
    num_episodes,
    norm_info,
    *,
    action_repeat: int = 1,
    episode_length: Optional[int] = None,
):
    """The training env's stack, rebuilt for evaluation (gymnax or brax).

    Ajax's own layers come off (ajax.environments.create.strip_ajax_wrappers)
    and go back on as training composed them
    (ajax.environments.create.add_ajax_wrappers): the clip to a
    continuous action space's bounds, the observation normaliser frozen at
    norm_info (None: no normaliser) and applied to the observations
    only where training applied it, rewards never normalised. The task
    under them -- the user's wrappers, the flattening -- is kept as trained
    on (gymnax).

    brax / playground tasks are rebuilt from their id with num_episodes
    parallel envs, and the wrappers over the stack the builder returned go
    back over the rebuilt one (rebuild_for_evaluation, on the physics of
    evaluation_physics). episode_length (simulator steps) and
    action_repeat are the training env's; the defaults are None ->
    the env's native episode length, falling back to 1000, and repeat 1.
    gymnax envs do not support action_repeat > 1.
    """
    env, layers = strip_ajax_wrappers(env)
    mode = get_env_type(env)
    continuous = check_if_environment_has_continuous_actions(env, env_params)

    if mode == "brax":
        env = rebuild_for_evaluation(
            env, num_episodes, episode_length, action_repeat, evaluation_physics(env)
        )
    elif action_repeat > 1:
        raise NotImplementedError(
            "action_repeat > 1 is not supported on gymnax envs (see"
            " ajax.environments.create.build_env_from_id)."
        )
    elif steps_in_python(env):
        from ajax.environments.gymnasium import with_own_copies

        # Evaluation steps copies of its own: stepping the training ones
        # would cut the episodes training is in.
        env = with_own_copies(env)

    normaliser: dict = {}
    if norm_info is not None:
        normaliser = {
            "normalize_obs": norm_info.obs is not None,
            "train": False,
            "norm_info": repeat_first_entry(norm_info, num_repeats=num_episodes),
        }
    return add_ajax_wrappers(env, **normaliser), mode, continuous


def _expert_obs(state, env, mode, env_params) -> jax.Array:
    """The observations an expert is given, as the collector gives them
    (ajax.environments.interaction.get_raw_obs): the environment's
    own under the run's env_params, before any observation normalisation; an
    expert is defined in the environment's units."""
    raw = get_raw_obs(state, env, mode, env_params)
    return raw.astype(jnp.float32)


class EpisodeRecord(NamedTuple):
    """Each episode of a rollout, one entry per episode, to its first done.
    cost_per_step: the mean of minus the reward over the episode's steps,
    every one of them. trips: the steps the plant tripped on, as the env
    reports them (info["tripped"]); NaN from an env reporting none, whose
    count is unknown, not zero."""

    cost_per_step: Any
    trips: Any


class EvaluationResult(NamedTuple):
    """What evaluate measures, by name and in the order callers unpack it:
    the mean return, the policy's entropy, the average reward
    (avg_reward_mode), the value bias (value_estimate), the mean episode
    length and the expert's return, each NaN without what it needs."""

    mean_return: Any
    entropy: Any
    average_reward: Any
    value_bias: Any
    episode_length: Any
    expert_return: Any


class ControlledEvaluationResult(NamedTuple):
    """EvaluationResult's six, then the share of the evaluated steps a
    controller's choosers handed the expert. A type of its own, not a
    seventh field on every result, since callers unpack an evaluation
    without choosers into six and read its last value as the expert's
    return."""

    mean_return: Any
    entropy: Any
    average_reward: Any
    value_bias: Any
    episode_length: Any
    expert_return: Any
    expert_share: Any


class _EpisodeTally(NamedTuple):
    """A per-episode rollout's counts, per env, to the env's first done."""

    steps: jax.Array
    trips: jax.Array


def _count_step(
    tally: Optional[_EpisodeTally], still_running: jax.Array, info: Any
) -> Optional[_EpisodeTally]:
    """Add this step to each env's tally, leaving out the steps after the
    env's first done."""
    if tally is None:
        return None
    running = still_running.astype(jnp.float32)
    tripped = info.get("tripped", jnp.nan)
    return _EpisodeTally(tally.steps + running, tally.trips + running * tripped)


def _reward_rate(rewards: jax.Array, ends: jax.Array) -> jax.Array:
    """The reward rate xtma/apo's evaluation reports, from each step's
    (steps, envs) rewards and episode ends (a time limit's included:
    rlpyt keeps gym's done there, rlpyt/envs/gym.py:70-73). The envs step
    together, each restarting when its trajectory ends, until the step
    after which the module's number of rate trajectories have ended (rlpyt's
    serial rule, rlpyt/samplers/serial/collectors.py:41-62); the rate is the mean over
    those of return / length (apo/envs/traj_info.py:10). A trajectory
    still running at the last step is left out; none ended: NaN."""

    def step(carry, reward_end):
        returns, lengths, ended, total = carry
        reward, end = reward_end
        returns, lengths = returns + reward, lengths + 1.0
        # Every trajectory ending at a step counts while fewer than
        # _RATE_TRAJECTORIES had ended before it.
        counted = end & (ended < _RATE_TRAJECTORIES)
        total = total + jnp.where(counted, returns / lengths, 0.0).sum()
        ended = ended + counted.sum()
        returns, lengths = jnp.where(end, 0.0, returns), jnp.where(end, 0.0, lengths)
        return (returns, lengths, ended, total), None

    envs = rewards.shape[1]
    start = (jnp.zeros(envs), jnp.zeros(envs), jnp.zeros((), jnp.int32), jnp.zeros(()))
    (_, _, ended, total), _ = jax.lax.scan(step, start, (rewards, ends))
    return jnp.where(ended > 0, total / jnp.maximum(ended, 1), jnp.nan)


def _steps_taken(step_fn, carry, steps: int) -> tuple[jax.Array, jax.Array]:
    """Each step's (rewards, episode ends) over the number of steps given by the
    steps argument, from carry."""

    def body(carry, _):
        carry = step_fn(carry)
        return carry, (carry.last_reward, carry.last_done)

    _, (rewards, ends) = jax.lax.scan(body, carry, None, length=steps)
    return rewards, ends


class _EvalCarry(NamedTuple):
    """The evaluation scan's carry; per env unless noted."""

    rewards: jax.Array  # the return, accumulated until the env's first done
    rng: jax.Array
    obs: jax.Array
    done: jax.Array  # int8: the env's first done has come
    state: Any  # the env's
    entropy_sum: jax.Array  # (1,): summed over steps, meaned over running envs
    step_count: jax.Array  # (1,): the mean episode length so far
    last_reward: jax.Array  # this step's reward (the value bias's, the rate's)
    last_done: jax.Array  # bool: this step ended the env's episode (the rate's)
    value: jax.Array  # this step's value estimate (the value bias's); else 0
    expert_state: Any  # a stateful expert's; a dummy otherwise
    actor_hidden: Any  # the actor's memory; a dummy when feedforward
    command: Any  # a command-conditioned actor's command; a dummy otherwise
    observer_states: Any = None  # the observation features'; None without
    # (1,): the steps a chooser handed the expert, meaned over running envs;
    # None without a chooser.
    expert_steps: Any = None
    tally: Any = None  # an _EpisodeTally in a per-episode rollout; else None


def _init_eval_carry(
    num_episodes: int,
    key,
    obs,
    state,
    expert_state,
    actor_hidden=None,
    command=None,
    observer_states=None,
    expert_steps=None,
    tally=None,
) -> _EvalCarry:
    return _EvalCarry(
        rewards=jnp.zeros(num_episodes),
        rng=key,
        obs=obs,
        done=jnp.zeros(num_episodes, dtype=jnp.int8),
        state=state,
        entropy_sum=jnp.zeros(1),
        step_count=jnp.zeros(1),
        last_reward=jnp.zeros(num_episodes),
        last_done=jnp.zeros(num_episodes, dtype=bool),
        value=jnp.zeros(num_episodes),
        expert_state=expert_state,
        actor_hidden=jnp.zeros((1,)) if actor_hidden is None else actor_hidden,
        command=jnp.zeros((1,)) if command is None else command,
        observer_states=observer_states,
        expert_steps=expert_steps,
        tally=tally,
    )


def _init_expert_state(expert_policy, num_episodes: int):
    """A stateful expert's (one with init_state) initial state; a dummy
    without one."""
    if hasattr(expert_policy, "init_state"):
        return expert_policy.init_state(num_episodes)
    return jnp.zeros((1,))


def step_environment(
    mode,
    env,
    env_params,
    recurrent,
    actor_state,
    continuous,
    expert_policy=None,
    agent_state=None,
    controller: Optional[Controller] = None,
    value_estimate: Optional[ValueEstimate] = None,
    command: Optional[Any] = None,
    norm_info: Optional[Any] = None,
):
    """Return a pure function stepping the evaluation (carrying an eval carry).

    Each step acts as the evaluated policy acts (ajax.policy.make_act: the
    controller, the actor, the expert in agent units and the choosers, on
    keys derived from the carry's), then steps the env on the executed
    action mapped onto its bounds (agent_action_to_env), as in
    collection. The expert's state is tracked statefully, as collection
    tracks it, and restarts with each episode.

    value_estimate: the critic's estimate at the actor's input and the
    action collection stores, each step: the executed action in agent units,
    the actor's (the gains') under gain mode.

    command: a command-conditioned actor's (see evaluate): the
    actor reads command.actor_input(obs, c), and each step's reward, in
    the agent's units (norm_info, normalised_reward), and end
    update c.
    """

    controller = Controller() if controller is None else controller
    progress_now = frozen_progress(agent_state)
    expert_is_stateful = expert_policy is not None and hasattr(
        expert_policy, "init_state"
    )
    act = make_act(
        actor_state,
        recurrent,
        continuous,
        expert_policy,
        agent_state,
        controller,
        command,
    )

    def fn(carry: _EvalCarry) -> _EvalCarry:
        obs, done, state = carry.obs, carry.done, carry.state
        rng, step_key = jax.random.split(carry.rng)
        step_keys = env_keys(step_key, mode, obs.shape[0])
        # The expert acts on the environment's own observations, as in
        # collection: not normalised, without the training-fraction column.
        reads_expert = expert_policy is not None or controller.choosers
        expert_obs = _expert_obs(state, env, mode, env_params) if reads_expert else None
        acted = act(
            obs,
            done,
            expert_obs,
            carry.expert_state,
            carry.actor_hidden,
            carry.command,
            rng,
        )
        actions, entropy = acted.actions, acted.entropy
        new_expert_state = acted.expert_state
        expert_steps = carry.expert_steps
        if acted.handed is not None:  # a chooser's
            expert_steps = expert_steps + (acted.handed * (1 - done)).mean()
        value = (
            carry.value
            if value_estimate is None
            else value_estimate.value(
                agent_state,
                acted.actor_input,
                # What the critics score: the gains under gain mode.
                acted.actor_actions if controller.actuates else actions,
            )
        )
        obs, new_state, new_rewards, new_term, new_trunc, info = step(
            step_keys,
            state,
            agent_action_to_env(actions, env, env_params, controller.action_units),
            env,
            mode,
            env_params,
        )
        if controller.tracker is not None and APPLIED_ACTION_KEY in info:
            new_expert_state = controller.tracker.track_memory(
                expert_policy,
                carry.expert_state,
                expert_obs,
                actions,
                applied_action(info, actions, env, env_params),
            )

        new_done = jnp.logical_or(new_term, new_trunc)
        still_running = 1 - done
        new_command = carry.command
        if command is not None:
            new_command = command.update(
                carry.command, normalised_reward(new_rewards, norm_info), new_done
            )

        # Reset the expert's internal state per-env when the episode just ended
        # (autoreset produces the fresh first obs of the next episode).
        if expert_is_stateful:
            new_expert_state = tree_where_reset(
                new_done, expert_policy.init_state(obs.shape[0]), new_expert_state
            )
        # The observation features, as collection appends them: from fresh
        # observer states where the episode ended.
        observer_states = carry.observer_states
        if controller.observers:
            fresh = init_observers(controller.observers, obs.shape[0])
            observer_states = tree_where_reset(new_done, fresh, observer_states)
            inputs = observe_inputs(
                controller.observers,
                _expert_obs(new_state, env, mode, env_params),
                env,
                env_params,
                actions,
                new_rewards,
                expert=expert_policy,
                expert_state=new_expert_state if expert_is_stateful else None,
                progress=progress_now,
            )
            obs, observer_states = observe_features(
                obs, inputs, controller.observers, observer_states
            )

        return _EvalCarry(
            rewards=carry.rewards + new_rewards * still_running,
            rng=rng,
            obs=obs,
            done=done | new_done,
            state=new_state,
            entropy_sum=carry.entropy_sum + (entropy.mean() * still_running).mean(),
            step_count=carry.step_count + still_running.mean(),
            last_reward=new_rewards,
            last_done=new_done,
            value=value,
            expert_state=new_expert_state,
            actor_hidden=acted.actor_hidden,
            command=new_command,
            observer_states=observer_states,
            expert_steps=expert_steps,
            tally=_count_step(carry.tally, still_running, info),
        )

    return fn


def step_environment_expert(mode, env, env_params, expert_policy):
    """Step function for the expert's own rollout, called as the agent's
    rollout calls it (step_environment): a stateful expert (one with
    init_state) as expert_policy(state, obs) -> (action, state), a
    stateless one as expert_policy(obs) -> action, in agent units and
    mapped onto the env's bounds. A discrete expert's action index comes as
    an (n, 1) column, as a replay keeps it; the env takes (n,)."""
    continuous = check_if_environment_has_continuous_actions(env, env_params)

    def fn(carry: _EvalCarry) -> _EvalCarry:
        rng, step_key = jax.random.split(carry.rng)
        step_keys = (
            jax.random.split(step_key, carry.obs.shape[0])
            if mode == "gymnax" and carry.obs.ndim > 1
            else step_key
        )

        expert_obs = _expert_obs(carry.state, env, mode, env_params)  # as there
        actions, new_expert_state = call_expert(
            expert_policy, carry.expert_state, expert_obs
        )
        actions = flatten_action_column(actions, continuous)
        obs, new_state, new_rewards, new_term, new_trunc, info = step(
            step_keys,
            carry.state,
            agent_action_to_env(actions, env, env_params),
            env,
            mode,
            env_params,
        )
        new_done = jnp.logical_or(new_term, new_trunc)
        still_running = 1 - carry.done
        return carry._replace(
            rewards=carry.rewards + new_rewards * still_running,
            rng=rng,
            obs=obs,
            done=carry.done | new_done,
            state=new_state,
            step_count=carry.step_count + still_running.mean(),
            last_reward=new_rewards,
            last_done=new_done,
            expert_state=new_expert_state,
            tally=_count_step(carry.tally, still_running, info),
        )

    return fn


def infer_episode_steps(env, env_params) -> int:
    """An upper bound on an episode's length, from the env's time limit.

    Gymnax envs expose max_steps_in_episode via env_params; brax/playground
    envs expose episode_length through the EpisodeWrapper (propagated through
    outer wrappers by their attribute-lookup hook). That length counts
    simulator steps;
    with an action repeat an episode lasts ceil(episode_length / repeat)
    env.step calls (the length itself when the repeat is 1).
    """
    if env_params is not None and hasattr(env_params, "max_steps_in_episode"):
        return int(env_params.max_steps_in_episode)
    if hasattr(env, "episode_length"):
        return -(-int(env.episode_length) // env_action_repeat(env))
    return 1000


def _reset_eval_env(env, env_params, num_episodes, norm_info, rng):
    """The evaluation env, reset from rng: (env, mode, continuous,
    key, obs, state), key the rollout's.

    The rebuild (setup_environment) repeats each action as often as
    the training env does (1 for every env built without a repeat: the
    default rebuild) and runs its time limit: brax / playground envs carry
    it on the EpisodeWrapper, gymnax envs in env_params.
    """
    env, mode, continuous = setup_environment(
        env,
        env_params,
        num_episodes,
        norm_info,
        action_repeat=env_action_repeat(env),
        episode_length=(
            getattr(env, "episode_length", None)
            if get_env_type(env) == "brax"
            else None
        ),
    )
    return env, mode, continuous, *_reset_envs(env, mode, env_params, num_episodes, rng)


def _reset_envs(env, mode, env_params, num_episodes, rng):
    """(key, obs, state): the num_episodes envs reset from one half
    of rng (split per env on gymnax), key the other, the rollout's."""
    key, reset_key = jax.random.split(rng)
    reset_keys = env_keys(reset_key, mode, num_episodes)
    return (key, *reset(reset_keys, env, mode, env_params))


def _expert_rollout(
    mode, env, env_params, expert_policy, key, obs, state, num_episodes, length, tally
) -> _EvalCarry:
    """The last carry of the expert's rollout of num_episodes episodes
    from the reset (obs, state), length steps, each env's after its
    first done masked."""
    carry = _init_eval_carry(
        num_episodes,
        key,
        obs,
        state,
        _init_expert_state(expert_policy, num_episodes),
        tally=tally,
    )
    step_fn = step_environment_expert(mode, env, env_params, expert_policy)
    final, _ = jax.lax.scan(
        lambda carry, _: (step_fn(carry), None), carry, None, length=length
    )
    return final


class _PolicyRollout(NamedTuple):
    """An evaluation's rollout, ready to scan a number of steps (the steps
    argument) of step_fn from carry: the evaluation env, its mode, and the
    reset the expert's rollout starts from too (the rollout's key, obs, state)."""

    env: Any
    mode: str
    key: jax.Array
    obs: jax.Array
    state: Any
    carry: _EvalCarry
    step_fn: Callable[[_EvalCarry], _EvalCarry]
    steps: int


def _start_rollout(
    env,
    actor_state,
    num_episodes: int,
    rng: jax.Array,
    env_params: Optional[EnvParams],
    recurrent: bool,
    norm_info: Optional[NormalizationInfo],
    expert_policy: Optional[Callable],
    max_eval_steps: Optional[int],
    agent_state: Any,
    controller: Controller,
    value_estimate: Optional[ValueEstimate],
    command: Optional[Any],
) -> _PolicyRollout:
    """The evaluation env reset from rng and the policy's rollout on it,
    from fresh memory, features and expert state."""
    env, mode, continuous, key, obs, state = _reset_eval_env(
        env, env_params, num_episodes, norm_info, rng
    )
    # Fresh actor memory for evaluation: same structure as the live carry,
    # but batch-sized to num_episodes and zeroed (every supported memory
    # cell has a zero initial carry). Without this the eval loop would
    # reuse the training envs' carry, whose batch size doesn't even match.
    actor_hidden = None  # feedforward: a dummy slot
    if (
        recurrent
        and actor_state is not None
        and getattr(actor_state, "hidden_state", None) is not None
    ):
        actor_hidden = jax.tree.map(
            lambda x: jnp.zeros((num_episodes,) + x.shape[1:], x.dtype),
            actor_state.hidden_state,
        )

    first_obs = obs
    expert_state = _init_expert_state(expert_policy, num_episodes)
    observer_states = None
    if controller.observers:
        stateful = expert_policy is not None and hasattr(expert_policy, "init_state")
        inputs = observe_inputs(
            controller.observers,
            _expert_obs(state, env, mode, env_params),
            env,
            env_params,
            expert=expert_policy,
            expert_state=expert_state if stateful else None,
            progress=frozen_progress(agent_state),
        )
        first_obs, observer_states = observe_features(
            first_obs,
            inputs,
            controller.observers,
            init_observers(controller.observers, num_episodes),
        )
    init_carry_agent = _init_eval_carry(
        num_episodes,
        key,
        first_obs,
        state,
        expert_state,
        actor_hidden,
        None if command is None else command.initial(agent_state, num_episodes),
        observer_states,
        jnp.zeros(1) if controller.choosers else None,
    )

    step_fn = step_environment(
        mode,
        env,
        env_params,
        recurrent,
        actor_state,
        continuous,
        expert_policy=expert_policy,
        agent_state=agent_state,
        controller=controller,
        value_estimate=None if recurrent else value_estimate,
        command=command,
        norm_info=norm_info,
    )

    # Main loop. We use scan with a fixed length rather than while_loop
    # because mjx-warp kernels (mujoco_playground's physics backend) fail
    # contact_dim shape assertions under vmap + while_loop but compose
    # cleanly under vmap + scan. The step_fn already done-masks via
    # still_running = 1 - done, so iterating past the natural termination
    # of every lane is a no-op on the accumulated reward/entropy/step_count.
    steps_bound = (
        int(max_eval_steps)
        if max_eval_steps is not None
        else infer_episode_steps(env, env_params)
    )
    return _PolicyRollout(
        env, mode, key, obs, state, init_carry_agent, step_fn, steps_bound
    )


@partial(
    jax.jit,
    static_argnames=[
        "recurrent",
        "env_params",
        "num_episodes",
        "env",
        "avg_reward_mode",
        "expert_policy",
        "max_eval_steps",
        "controller",
        "eval_expert_policy",
        "command",
        "episode_returns",
    ],
)
def evaluate(
    env,
    actor_state,
    num_episodes: int,
    rng: jax.Array,
    env_params: Optional[EnvParams],
    recurrent: bool = False,
    gamma: float = 0.99,  # noqa: ARG001 -- kept for callers; evaluation never normalises rewards
    norm_info: Optional[NormalizationInfo] = None,
    avg_reward_mode: bool = False,
    expert_policy: Optional[Callable] = None,
    max_eval_steps: Optional[int] = None,
    agent_state=None,
    controller: Optional[Controller] = None,
    eval_expert_policy: Optional[Callable] = None,
    value_estimate: Optional[ValueEstimate] = None,
    command: Optional[Any] = None,
    episode_returns: bool = False,
) -> Any:
    """Evaluate the actor's deterministic policy on num_episodes
    episodes; with expert_policy (the training expert, which builds the
    actor's input) the expert's return too, that of eval_expert_policy
    when given, on the same episodes (the same reset and key). The experts
    speak env units: they are read in agent units here
    (ExpertInAgentUnits; an agent's are already).

    command evaluates a command-conditioned actor (UDRL's desired
    return and horizon): command.initial(agent_state, num_episodes) is
    each episode's first command, the actor reads command.actor_input(obs,
    c), and command.update(c, reward, done) follows each step, the
    reward in the agent's units, normalised as in training: the units of
    its targets.

    Returns an EvaluationResult: the mean return, entropy, average reward
    (avg_reward_mode), value bias (value_estimate), episode length and
    expert's return, each NaN without what it needs. The average reward
    follows APO's reference (_reward_rate) and always uses 10 envs for 1,000
    steps each, whatever num_episodes is. With num_episodes=10 it reuses the
    evaluated envs, and steps them on past the evaluation when their time
    limit is shorter than 1,000 steps; otherwise it starts 10 new envs. The value
    bias is the mean over the evaluated steps of the critic's estimate
    (ValueEstimate) minus the discounted return realised from the
    step, in the critic's units: the rewards normalised as in training
    (normalised_reward) and scaled. A recurrent critic's memory is
    not run here: NaN then. A controller with choosers (step_environment)
    returns a ControlledEvaluationResult instead, whose seventh value is the
    share of the evaluated steps they handed the expert. With episode_returns
    it returns (result, returns), returns each episode's, (num_episodes,).
    """
    expert_policy = ExpertInAgentUnits.wrap(expert_policy, env, env_params)
    eval_expert_policy = ExpertInAgentUnits.wrap(eval_expert_policy, env, env_params)
    controller = Controller() if controller is None else controller
    rollout_args = {
        "actor_state": actor_state,
        "rng": rng,
        "env_params": env_params,
        "recurrent": recurrent,
        "norm_info": norm_info,
        "expert_policy": expert_policy,
        "max_eval_steps": max_eval_steps,
        "agent_state": agent_state,
        "controller": controller,
        "value_estimate": value_estimate,
        "command": command,
    }
    rollout = _start_rollout(env, num_episodes=num_episodes, **rollout_args)

    def _scan_body(carry, _):
        stepped = rollout.step_fn(carry)
        evaluated = (1 - carry.done).astype(jnp.float32)
        return stepped, (
            stepped.value,
            stepped.last_reward,
            stepped.last_done,
            evaluated,
        )

    final_carry, (values, step_rewards, step_ends, evaluated) = jax.lax.scan(
        _scan_body, rollout.carry, None, length=rollout.steps
    )
    rewards, step_count = final_carry.rewards, final_carry.step_count

    bias: jax.Array | float = jnp.nan
    if value_estimate is not None and not recurrent:
        scale = value_estimate.reward_scale
        bias = _value_bias(
            values,
            scale * normalised_reward(step_rewards, norm_info),
            evaluated,
            value_estimate.gamma,
        )

    expert_reward: jax.Array | float = jnp.nan
    if expert_policy is not None or eval_expert_policy is not None:
        expert_reward = jnp.nanmean(
            _expert_rollout(
                rollout.mode,
                rollout.env,
                env_params,
                eval_expert_policy or expert_policy,
                rollout.key,
                rollout.obs,
                rollout.state,
                num_episodes,
                rollout.steps,
                None,
            ).rewards
        )

    avg_reward: jax.Array | float = jnp.nan
    if avg_reward_mode:
        if num_episodes == _RATE_ENVS:
            # The rate's envs are these, reset alike: their steps, and more
            # past a time limit shorter than the rate's.
            more = _RATE_STEPS - rollout.steps
            rate_rewards, rate_ends = step_rewards, step_ends
            if more > 0:
                extra = _steps_taken(rollout.step_fn, final_carry, more)
                extra_rewards, extra_ends = extra
                rate_rewards = jnp.concatenate([rate_rewards, extra_rewards])
                rate_ends = jnp.concatenate([rate_ends, extra_ends])
        else:
            rate = _start_rollout(env, num_episodes=_RATE_ENVS, **rollout_args)
            rate_rewards, rate_ends = _steps_taken(
                rate.step_fn, rate.carry, _RATE_STEPS
            )
        avg_reward = _reward_rate(rate_rewards[:_RATE_STEPS], rate_ends[:_RATE_STEPS])

    avg_entropy = final_carry.entropy_sum / jnp.maximum(step_count, 1.0)

    result = EvaluationResult(
        mean_return=rewards.mean(axis=-1),
        entropy=avg_entropy.mean(axis=-1),
        average_reward=jnp.asarray(avg_reward, jnp.float32),
        value_bias=jnp.asarray(bias, jnp.float32),
        episode_length=step_count.mean(),
        expert_return=expert_reward,
    )
    out: EvaluationResult | ControlledEvaluationResult = result
    if controller.choosers:
        handed = final_carry.expert_steps / jnp.maximum(step_count, 1.0)
        out = ControlledEvaluationResult(*result, expert_share=handed.mean())
    return (out, rewards) if episode_returns else out


def _fresh_tally(num_episodes: int) -> _EpisodeTally:
    return _EpisodeTally(jnp.zeros(num_episodes), jnp.zeros(num_episodes))


def _episode_record(final: _EvalCarry) -> EpisodeRecord:
    return EpisodeRecord(-final.rewards / final.tally.steps, final.tally.trips)


@partial(
    jax.jit,
    static_argnames=[
        "recurrent",
        "env_params",
        "num_episodes",
        "env",
        "expert_policy",
        "controller",
    ],
)
def policy_episodes(
    env,
    actor_state,
    num_episodes: int,
    rng: jax.Array,
    env_params: Optional[EnvParams],
    recurrent: bool = False,
    norm_info: Optional[NormalizationInfo] = None,
    expert_policy: Optional[Callable] = None,
    agent_state: Any = None,
    controller: Optional[Controller] = None,
) -> EpisodeRecord:
    """The record of each of num_episodes episodes, one per env, of the
    policy evaluate runs on rng. A diverged episode, whose
    rewards went NaN, costs inf: what the policy did, where a NaN cost means
    a broken measurement.

    The env's draws come from rng alone: the rollout splits its own key
    before it acts, and an action's draws derive from that key by name
    (ajax.policy.make_act), so a policy sampling its action moves
    none of them."""
    expert_policy = ExpertInAgentUnits.wrap(expert_policy, env, env_params)
    rollout = _start_rollout(
        env,
        actor_state,
        num_episodes,
        rng,
        env_params,
        recurrent,
        norm_info,
        expert_policy,
        None,
        agent_state,
        Controller() if controller is None else controller,
        None,
        None,
    )
    final, _ = jax.lax.scan(
        lambda carry, _: (rollout.step_fn(carry), None),
        rollout.carry._replace(tally=_fresh_tally(num_episodes)),
        None,
        length=rollout.steps,
    )
    record = _episode_record(final)
    cost = record.cost_per_step
    return record._replace(cost_per_step=jnp.where(jnp.isnan(cost), jnp.inf, cost))


@partial(
    jax.jit, static_argnames=["env", "expert_policy", "num_episodes", "env_params"]
)
def expert_episodes(
    env,
    expert_policy: Callable,
    num_episodes: int,
    rng: jax.Array,
    env_params: Optional[EnvParams],
) -> EpisodeRecord:
    """policy_episodes of the expert alone, on the same reset and the
    same steps for the same rng; it speaks env units
    (ExpertInAgentUnits). Its NaN costs stay NaN: a reference that
    diverged is a broken baseline, which the score refuses."""
    expert_policy = ExpertInAgentUnits.wrap(expert_policy, env, env_params)
    env, mode, _, key, obs, state = _reset_eval_env(
        env, env_params, num_episodes, None, rng
    )
    return _episode_record(
        _expert_rollout(
            mode,
            env,
            env_params,
            expert_policy,
            key,
            obs,
            state,
            num_episodes,
            infer_episode_steps(env, env_params),
            _fresh_tally(num_episodes),
        )
    )


def evaluate_policy(
    env_args: EnvironmentConfig,
    policy_fn: PolicyFn,
    init_carry_fn: Callable[[int], Any],
    num_episodes: int,
    key: jax.Array,
    agent_state: Any = None,
) -> tuple[jax.Array, jax.Array]:
    """Mean return and mean length of one episode in each of num_episodes envs.

    The evaluation protocol of the agents that own their collection (the
    world-model agents, DESIGN §5.4), for a *stateful* policy with the row
    collector's protocol policy_fn(carry, obs, is_first, key) -> (action,
    carry, extras) (extras ignored):

    * the env is rebuilt through setup_environment with
      num_episodes parallel envs and the *training* action_repeat
      and episode length; actions go through
      ajax.environments.utils.agent_action_to_env, as in the row
      collector, so train and eval act on the env identically (the env's
      clip to its bounds is then a no-op);
    * the envs are reset with key (the same reset-key derivation as
      evaluate, so both see the same initial states for one key);
    * the policy starts from init_carry_fn(num_episodes) (a zero carry)
      with is_first set on the first step only;
    * every env runs exactly one episode: a scan over the episode length in
      agent steps (ajax.environments.utils.agent_episode_length)
      with rewards and lengths masked after each env's first done;
    * every observation carries its features (env_args.observers) at the
      progress the collector of agent_state holds, frozen as evaluate holds it.

    Preconditions (they raise): the training env does not normalise
    observations or rewards (the rebuild is the raw env, see
    ajax.environments.row_collector.check_unnormalized_env), and
    env_params describes one system (per-env, batched params cannot be
    rebuilt with num_episodes envs; evaluate a nominal system instead).
    """
    check_unnormalized_env(env_args.env, "evaluate_policy")
    env, mode, env_params, horizon = _raw_evaluation_env(env_args, num_episodes)

    key, obs, env_state = _reset_envs(env, mode, env_params, num_episodes, key)
    observers, progress_now = env_args.observers, frozen_progress(agent_state)

    def observe(
        obs: jax.Array,
        states: Any,
        action: Optional[jax.Array],
        reward: Optional[jax.Array],
    ) -> tuple[jax.Array, Any]:
        """obs with the features, after action and the reward it earned
        (None: a reset)."""
        inputs = observe_inputs(
            observers,
            obs.astype(jnp.float32),
            env,
            env_params,
            action,
            reward,
            progress=progress_now,
        )
        return observe_features(obs, inputs, observers, states)

    observer_states = None
    if observers:
        fresh = init_observers(observers, num_episodes)
        obs, observer_states = observe(obs, fresh, None, None)

    def body(carry, _):
        (
            obs,
            env_state,
            policy_carry,
            is_first,
            done,
            ret,
            length,
            key,
            observer_states,
        ) = carry
        key, policy_key, step_key = jax.random.split(key, 3)
        action, policy_carry, _ = policy_fn(policy_carry, obs, is_first, policy_key)
        obs, env_state, reward, terminated, truncated, _ = step(
            env_keys(step_key, mode, num_episodes),
            env_state,
            agent_action_to_env(action, env, env_params, env_args.action_units),
            env,
            mode,
            env_params,
        )
        running = jnp.logical_not(done)
        ret = ret + jnp.where(running, reward, 0.0)
        length = length + running.astype(jnp.float32)
        done = done | (terminated > 0) | (truncated > 0)
        # Each env runs one episode, masked after its end: its features need no restart.
        if observers:
            obs, observer_states = observe(obs, observer_states, action, reward)
        return (
            obs,
            env_state,
            policy_carry,
            jnp.zeros_like(is_first),
            done,
            ret,
            length,
            key,
            observer_states,
        ), None

    init = (
        obs,
        env_state,
        init_carry_fn(num_episodes),
        jnp.ones(num_episodes, bool),
        jnp.zeros(num_episodes, bool),
        jnp.zeros(num_episodes, jnp.float32),
        jnp.zeros(num_episodes, jnp.float32),
        key,
        observer_states,
    )
    final, _ = jax.lax.scan(body, init, None, length=horizon)
    return final[5].mean(), final[6].mean()


def held_out_env_args(
    env_args: EnvironmentConfig, env: Any = None, env_params: Any = None
) -> EnvironmentConfig:
    """The training environment env_args with env in its place (an id, as
    an agent's constructor takes, or an env object) and env_params as its
    params; env not given keeps the training environment under the given
    params. The policy must read the same observations and take the same
    actions there: an environment differing in either is refused.

    An id is built at its own defaults (episode length included) with the
    training action repeat; the policy's actions in [-1, 1] map onto this
    environment's action bounds, as in training they map onto the training
    environment's."""
    if env is None and env_params is None:
        return env_args
    if env is None:
        if get_env_type(env_args.env) == "brax":
            raise ValueError(
                "A Brax or Playground task takes no env_params: its builder"
                " configures it. Pass env= a task built with other settings."
            )
        held_out = env_args.replace(env_params=env_params)
    else:
        built, params, _, continuous = prepare_env(
            env, env_params=env_params, action_repeat=env_args.action_repeat
        )
        held_out = env_args.replace(env=built, env_params=params, continuous=continuous)
    trained, other = _spaces(env_args), _spaces(held_out)
    for name, train_space, other_space in zip(
        ("observations", "actions"), trained, other, strict=False
    ):
        if train_space != other_space:
            raise ValueError(
                f"The policy cannot run on this environment: its {name} are"
                f" {other_space}, the training environment's {train_space}."
                " Evaluate on an environment with the same observations and"
                " actions."
            )
    return held_out


def _spaces(env_args: EnvironmentConfig) -> tuple[str, str]:
    """How env_args' environment observes, and how it is acted on, in words
    for an error: what a policy needs to be the same to run there."""
    obs_shape, _ = get_state_action_shapes(env_args.env)
    width = get_action_dim(env_args.env, env_params=env_args.env_params)
    if env_args.continuous:
        actions = f"{width} continuous"
    else:
        actions = f"one of {width} discrete"
    return f"of shape {tuple(obs_shape)}", actions


def _raw_evaluation_env(env_args: EnvironmentConfig, num_episodes: int) -> tuple:
    """(env, mode, env_params, horizon): env_args' env rebuilt raw for
    num_episodes envs (no normalisation: a policy's parts normalise as
    the agent does), with the training action repeat and episode length,
    and the agent steps an episode lasts at most."""
    env, env_params = env_args.env, env_args.env_params
    if env_params_is_batched(env_params):
        raise ValueError(
            "agent.evaluate, agent.render and evaluate_policy run one system:"
            " pass unbatched env_params (e.g. a system class's nominal params),"
            " not per-env params."
        )
    # Brax and Playground envs carry their episode length, in simulator
    # steps, on the EpisodeWrapper; gymnax envs carry it in env_params.
    train_episode_length = (
        getattr(env, "episode_length", None) if get_env_type(env) == "brax" else None
    )
    env, mode, _ = setup_environment(
        env,
        env_params,
        num_episodes,
        norm_info=None,
        action_repeat=env_args.action_repeat,
        episode_length=train_episode_length,
    )
    horizon = agent_episode_length(env, env_params, env_args.action_repeat)
    return env, mode, env_params, horizon


class _PartsRollout(NamedTuple):
    """Where a rollout of a policy's parts stands, per env: the observation
    they act on next, the env's state, their carry, whether an episode
    starts at the next step, and the reward the env paid for the last
    action."""

    obs: jax.Array
    env_state: Any
    policy_carry: Any
    starts: jax.Array
    reward: jax.Array


def _step_policy_parts(
    parts: Any,
    env: Any,
    mode: str,
    env_params: Optional[EnvParams],
    key: jax.Array,
    index: int | jax.Array,
    at: _PartsRollout,
) -> tuple[_PartsRollout, jax.Array]:
    """Step index of a rollout of a policy's parts, from at: the parts act,
    then the envs step on their action, each on keys named from key folded
    with index. Returns where the rollout then stands, and whether the step
    ended each env's episode."""
    n_envs = at.starts.shape[0]
    step_key = fold_index(key, index)
    policy_key = derive_key(step_key, "rollout_action")
    action, policy_carry = parts.step(
        at.obs, at.policy_carry, at.starts, at.reward, policy_key
    )
    obs, env_state, reward, terminated, truncated, _ = step(
        env_keys(derive_key(step_key, "rollout_env_step"), mode, n_envs),
        at.env_state,
        action,
        env,
        mode,
        env_params,
    )
    ended = (terminated.reshape(n_envs) > 0) | (truncated.reshape(n_envs) > 0)
    reward = reward.reshape(n_envs).astype(jnp.float32)
    stepped = _PartsRollout(
        obs, env_state, policy_carry, jnp.zeros_like(at.starts), reward
    )
    return stepped, ended


def policy_episode(
    env_args: EnvironmentConfig,
    parts: Any,
    key: jax.Array,
    max_steps: Optional[int] = None,
    snapshot: Optional[Callable[[Any, Any], Any]] = None,
) -> tuple[Any, list, list[float]]:
    """One episode under a trained policy's parts, kept step by step for
    drawing: the env it ran on (policy_returns' rebuilt one, a
    single copy), that env's state at the reset and after every step but
    the one ending the episode (whose state is already the next episode's),
    each with its leading axis of one env, and every step's reward. It
    stops at the episode's end, or after max_steps steps. The steps run
    one by one from Python, each compiled: the states are kept, which a
    compiled loop would have to hold for the longest episode possible.
    snapshot(env, state) replaces each kept state by what it returns,
    taken when the env stands there: a Gymnasium env's state lives in its
    simulator, which the next step moves."""
    env, mode, env_params, horizon = _raw_evaluation_env(env_args, 1)
    key, obs, env_state = _reset_envs(env, mode, env_params, 1, key)

    @jax.jit
    def advance(at: _PartsRollout, index: int) -> tuple[_PartsRollout, jax.Array]:
        return _step_policy_parts(parts, env, mode, env_params, key, index, at)

    at = _PartsRollout(
        obs, env_state, parts.initial(1), jnp.ones(1, bool), jnp.zeros(1, jnp.float32)
    )

    def kept(env_state: Any) -> Any:
        if snapshot is None:
            return env_state
        # The reset or step that led here has run once its outputs exist.
        jax.block_until_ready(env_state)
        return snapshot(env, env_state)

    states, rewards = [kept(env_state)], []
    for index in range(horizon if max_steps is None else min(horizon, max_steps)):
        at, ended = advance(at, index)
        rewards.append(float(at.reward[0]))
        if bool(ended[0]):
            break
        states.append(kept(at.env_state))
    return env, states, rewards


class _ReturnsCarry(NamedTuple):
    """policy_returns' scan carry: where the rollout stands, and each env's
    end, return and length, counted to its episode's first end."""

    rollout: _PartsRollout
    done: jax.Array
    episode_return: jax.Array
    length: jax.Array


def policy_returns(
    env_args: EnvironmentConfig, parts: Any, num_episodes: int, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The return and the length of one episode in each of num_episodes
    envs, under a trained policy's parts (ajax.policy.PolicyParts,
    from agent.policy_parts() on one seed's state): what
    agent.evaluate runs.

    The env is rebuilt raw (no normalisation: the parts normalise as the
    agent does) with the training action repeat and episode length, and
    reset from key. The parts act in the env's units from the env's own
    observations, starting an episode on the first step; every env runs one
    episode, its rewards and steps counted until its first end.
    """
    env, mode, env_params, horizon = _raw_evaluation_env(env_args, num_episodes)
    key, obs, env_state = _reset_envs(env, mode, env_params, num_episodes, key)

    def body(carry: _ReturnsCarry, index: jax.Array) -> tuple[_ReturnsCarry, None]:
        rollout, ended = _step_policy_parts(
            parts, env, mode, env_params, key, index, carry.rollout
        )
        running = jnp.logical_not(carry.done)
        # One episode per env, counted until its first end: no restart.
        return _ReturnsCarry(
            rollout,
            carry.done | ended,
            carry.episode_return + jnp.where(running, rollout.reward, 0.0),
            carry.length + running.astype(jnp.float32),
        ), None

    zeros = jnp.zeros(num_episodes, jnp.float32)
    starts = jnp.ones(num_episodes, bool)
    first = _PartsRollout(obs, env_state, parts.initial(num_episodes), starts, zeros)
    carry = _ReturnsCarry(first, jnp.zeros(num_episodes, bool), zeros, zeros)
    final, _ = jax.lax.scan(body, carry, jnp.arange(horizon))
    return final.episode_return, final.length
