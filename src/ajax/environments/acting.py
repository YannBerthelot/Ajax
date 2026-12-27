"""How an agent chooses its action at one collection step.

get_pi runs the actor on an observation. policy_pipeline (the default) and
explore_pipeline (a behaviour policy such as DQN's epsilon_greedy) turn the
actor's output, or the warm-up's uniform draw, into the ActionPipelineResult
that collect_experience executes and stores. Look here to change what an
agent does at a step; how the step is collected is in
ajax.environments.interaction.
"""

import math
from typing import Any, Callable, NamedTuple, Optional, Tuple

import chex
import distrax
import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from jax.tree_util import Partial as partial

from ajax.controller import (
    ActingState,
    TransformInputs,
    WarmupInputs,
    choose_warmup_actions,
    find_expert_action_in_choice_space,
    warmup_expert_flags,
)
from ajax.environments.obs_norm import (
    apply_obs_norm,
)
from ajax.environments.utils import (
    flatten_action_column,
)
from ajax.networks.convolution import one_seed_at_a_time
from ajax.networks.distributions import (
    ILLEGAL_LOGIT,
    Squash,
    latent,
    sample_with_raw,
)
from ajax.schedule import Schedule, schedule_value_at
from ajax.state import (
    BaseAgentState,
    LoadedTrainState,
)


def get_pi(
    actor_state: LoadedTrainState,
    actor_params: FrozenDict,
    obs: jax.Array,
    done: Optional[jax.Array] = None,
    recurrent: bool = False,
    acting: bool = False,
) -> Tuple[distrax.Distribution, LoadedTrainState]:
    """Get the policy distribution for the given observation and actor state.

    Args:
        done: Done flags for recurrent mode.
        acting: the policy acts (nothing differentiates it), so seeds
            batched together run a network with a large convolution one at
            a time (ajax.networks.convolution.one_seed_at_a_time).

    Returns:
        The policy distribution and the updated actor state.
    """
    # Agent-side obs normalisation, applied here rather than by each caller
    # of get_pi. Stats are synced into actor_state.obs_norm_info after every
    # online collection step. None disables normalisation.
    obs = apply_obs_norm(obs, getattr(actor_state, "obs_norm_info", None))
    obs = maybe_add_axis(obs, recurrent)

    def run(network: Callable, *args: Any) -> Any:
        return one_seed_at_a_time(network, *args) if acting else network(*args)

    if recurrent:
        assert done is not None
        done = maybe_add_axis(done, recurrent)
        pi, new_actor_hidden_state = run(
            lambda params, obs, hidden, done: actor_state.apply(
                params, obs, hidden_state=hidden, done=done
            ),
            actor_params,
            obs,
            actor_state.hidden_state,
            done,
        )
    else:
        pi = run(actor_state.apply, actor_params, obs)
        new_actor_hidden_state = None
    return pi, actor_state.replace(hidden_state=new_actor_hidden_state)


def get_pi_sequence(
    actor_state: LoadedTrainState,
    actor_params: FrozenDict,
    obs: jax.Array,
    resets: jax.Array,
    initial_hidden: Any,
) -> Tuple[distrax.Distribution, Any]:
    """Run a recurrent actor over a time-major sequence (training/BPTT path).

    Unlike get_pi (single-step path, which reads/advances the live
    carry on actor_state), this takes an explicit initial carry — e.g.
    the rollout-start carry for on-policy updates, or a burned-in carry for
    replayed sequences — and does NOT mutate the actor state.

    Args:
        obs: (T, B, obs_dim) observations.
        resets: (T, B) episode-start flags aligned with obs.
        initial_hidden: carry valid for obs[0].

    Returns:
        (pi, final_hidden): distribution over (T, B, ...) and the carry
        after consuming the sequence.
    """
    obs = apply_obs_norm(obs, getattr(actor_state, "obs_norm_info", None))
    return actor_state.apply(
        actor_params, obs, hidden_state=initial_hidden, done=resets
    )


def maybe_add_axis(arr: jax.Array, recurrent: bool) -> jax.Array:
    """Add an axis to the array if in recurrent mode."""
    return arr[jnp.newaxis, :] if recurrent else arr


def sample_policy(
    rng,
    agent_state: BaseAgentState,
    obs: jnp.ndarray,
    done: Optional[jax.Array] = None,
    recurrent: bool = False,
):
    """The policy at the current observation and a sample of it:
    (pi, action, log_probs, raw_action, agent_state), those of
    get_action_and_new_agent_state after the distribution sampled
    (over a single-step sequence, (1, B, ...), when recurrent)."""
    if recurrent:
        chex.assert_tree_no_nones(done)

    pi, new_actor_state = get_pi(
        actor_state=agent_state.actor_state,
        actor_params=agent_state.actor_state.params,
        obs=obs,
        done=done,
        recurrent=recurrent,
        acting=True,
    )
    # raw_action, the pre-tanh sample, lets PPO/APO recompute the log-prob
    # without arctanh.
    action, log_probs, raw_action = sample_with_raw(pi, rng)
    if recurrent:
        # get_pi ran the actor on a single-step sequence (1, B, ...);
        # drop the time axis so callers (env step, buffer writes) see the
        # same (B, ...) shapes as in the feedforward path.
        action = action.squeeze(0)
        log_probs = log_probs.squeeze(0)
        raw_action = raw_action.squeeze(0)

    return (
        pi,
        action,
        log_probs,
        raw_action,
        agent_state.replace(actor_state=new_actor_state),
    )


@partial(jax.jit, static_argnames=["recurrent"])
def get_action_and_new_agent_state(
    rng,
    agent_state: BaseAgentState,
    obs: jnp.ndarray,
    done: Optional[jax.Array] = None,
    recurrent: bool = False,
):
    """Get the action and updated agent state based on the current observation.

    Args:
        done: Done flags for recurrent mode.

    Returns:
        (action, log_probs, raw_action, agent_state).
    """
    return sample_policy(rng, agent_state, obs, done, recurrent)[1:]


def get_action_and_log_probs(
    action_key: chex.PRNGKey,
    agent_state: BaseAgentState,
    recurrent: bool,
    acting: ActingState,
) -> Tuple[Any, jax.Array, jax.Array, jax.Array, BaseAgentState]:
    """Sample an action from the policy at acting's observation, from
    its carry.

    Returns (pi, action, log_probs, raw_action, agent_state): pi the
    distribution sampled (sample_policy), raw_action the pre-tanh
    sample (PPO/APO recompute log_prob without arctanh).
    The updated agent state must be kept by callers: recurrent actors
    advance their hidden state on every forward pass, and dropping it
    would freeze the policy's memory at zero for the whole collection
    phase.
    """
    actor = agent_state.actor_state.replace(hidden_state=acting.carry)
    return sample_policy(
        action_key,
        agent_state.replace(actor_state=actor),
        acting.obs,
        acting.done,
        recurrent=recurrent,
    )


class ActionPipelineResult(NamedTuple):
    """What an action_pipeline hands collect_experience.

    The first two fields are required. The others default to None, and
    collect_experience then falls back: zero log-probs, no expert acting,
    no value box, the env action stored, no expert state or action
    threaded, and the actor's carry as the pipeline found it.
    """

    # Executed in the environment once agent_action_to_env maps it onto the
    # env's bounds: in agent units, [-1, 1], as every action below.
    env_action: jax.Array
    policy_action: jax.Array  # the actor's action, stored in the transition
    log_probs: Optional[jax.Array] = None
    is_expert_flag: Optional[jax.Array] = None  # 1 where an expert acted
    in_value_box: Optional[jax.Array] = None  # value-box membership
    entry_bonus: Optional[jax.Array] = None  # value-box entry bonus
    # A stateful expert's state after this step (PID integrator, CPG phase).
    new_expert_state: Optional[Any] = None
    # Written to the replay buffer instead of env_action: a gain policy's
    # raw output, a discrete action's (n_envs, 1) column.
    buffer_action: Optional[jax.Array] = None
    # The expert's action this step, computed with its true internal state,
    # so the residual-RL losses need not recompute it from a zero state.
    a_expert: Optional[jax.Array] = None
    # A recurrent actor's advanced carry: a pipeline that runs the policy
    # hands it back, or the actor's memory would stay frozen.
    new_actor_hidden: Optional[Any] = None
    # A stateful expert's state at an episode start (its init_state): the
    # state the next row's observation carries where this step ended one.
    initial_expert_state: Optional[Any] = None
    # The pre-tanh sample PPO/APO recompute a log-prob from. Without it the
    # transition stores the action itself (pipelines act post-tanh, and no
    # agent with a pipeline of its own recomputes log-probs).
    raw_action: Optional[jax.Array] = None
    # 1 where the step entered the value box, which ends the agent's
    # episode whatever the sign of the entry bonus. None: no box.
    box_entry: Optional[jax.Array] = None
    # The policy action at which the step executes the agent's expert's
    # action (a residual's 0), from a pipeline storing its choice apart from
    # the executed action: the replay keeps it where the action stage hands
    # the expert the step. None: the pipeline stores no such choice.
    policy_action_for_expert: Optional[jax.Array] = None
    # The policy action the replay keeps (its policy_action column), where
    # the action stage handed the expert the step; None: policy_action, the
    # choice, which StorePolicyAction and the transition keep.
    stored_policy_action: Optional[jax.Array] = None
    # Q(s, .) at the step's observation, from the acting pass of a greedy
    # Q-network policy (explore_pipeline's keep_q_values): the bootstrap of
    # the step before, which PQN reads instead of a pass on its rollout's
    # next observations. None: no such values kept.
    q_values: Optional[jax.Array] = None
    # The actor's draw and the warm-up's, of which a replay may record the
    # one a row stores (BEHAVIOUR_FIELDS). None: the pipeline keeps none.
    behaviour: Optional["BehaviourDraws"] = None


def policy_pipeline(
    agent_state: BaseAgentState,
    acting: ActingState,
    raw_obs: jax.Array,
    rng: jax.Array,
    uniform: jax.Array,
    mix_key: jax.Array,
    action_key: jax.Array,
    *,
    recurrent: bool,
    n_envs: int,
    transform: Any = None,
    after_choice: bool = False,
    warmups: tuple = (),
) -> ActionPipelineResult:
    """The default action pipeline: the policy's action or, where the uniform flag
    is set (the warm-up), a uniform one in [-1, 1]. With after_choice the run's
    residual transform (its transform_action) acts on the chosen
    action, so the warm-up draws residuals around the expert, and the policy
    action stored is the one chosen. The run's warm-up chooser (warmups:
    ExpertWarmup) may take a warm-up step instead of the uniform action, the
    expert's action entering in the space the warm-up draws, and the replay
    flags the steps the expert took. rng, the collection's carry, is the
    action stage's (apply_action_extensions). The result keeps the actor's
    draw and the warm-up's (behaviour_draws)."""
    del rng
    pi, action, log_probs, raw_action, agent_state = get_action_and_log_probs(
        action_key=action_key,
        agent_state=agent_state,
        recurrent=recurrent,
        acting=acting,
    )
    uniform_action = jax.random.uniform(
        mix_key, minval=-1.0, maxval=1.0, shape=action.shape
    )
    # A discrete policy's action is stepped and stored as a float, the
    # uniform draw's dtype.
    action = action.astype(uniform_action.dtype)
    # Before a warm-up chooser or a residual's choice replaces either draw.
    draws = None
    if not recurrent:
        draws = behaviour_draws(pi, action, log_probs, uniform_action, uniform)
    # Traced only with a warm-up chooser: a run without one is unchanged.
    if warmups:
        expert_action = find_expert_action_in_choice_space(
            transform, after_choice, acting.expert_action, action
        )
        uniform_action, expert_took = choose_warmup_actions(
            warmups, uniform_action, WarmupInputs(expert_action, mix_key)
        )
    no_box = jnp.zeros((n_envs, 1), dtype=jnp.float32)
    # An elementwise choice, as explore_pipeline's.
    if after_choice:
        action = jnp.where(uniform, uniform_action, action)
        env_action = executed_action(transform, action, acting, raw_obs)
    else:
        executed = executed_action(transform, action, acting, raw_obs)
        env_action = jnp.where(uniform, uniform_action, executed)
    if warmups:
        # The warm-up flags the steps the expert took; no later step is.
        took_this_step = jnp.logical_and(uniform, expert_took)
        is_expert_flag = warmup_expert_flags(took_this_step, action)
    else:
        is_expert_flag = jnp.zeros_like(action[..., :1], dtype=jnp.float32)
    # The stored choice is apart from the executed action: where the action
    # stage hands the expert the step, the replay keeps the choice that
    # executes the expert's action.
    policy_action_for_expert = None
    if after_choice:
        policy_action_for_expert = find_expert_action_in_choice_space(
            transform, after_choice, acting.expert_action, action
        )
    return ActionPipelineResult(
        env_action=env_action,
        policy_action=action,
        log_probs=log_probs,
        is_expert_flag=is_expert_flag,
        in_value_box=no_box,
        entry_bonus=no_box,
        new_actor_hidden=agent_state.actor_state.hidden_state,
        raw_action=raw_action,
        policy_action_for_expert=policy_action_for_expert,
        behaviour=draws,
    )


def default_pipeline(
    action_pipeline: Optional[Callable], recurrent: bool, n_envs: int, **keywords: Any
) -> Callable:
    """action_pipeline, or the policy's (policy_pipeline) where an agent
    brings none; keywords (a transform, warm-up choosers) go to the policy's."""
    if action_pipeline is not None:
        return action_pipeline
    return partial(policy_pipeline, recurrent=recurrent, n_envs=n_envs, **keywords)


class BehaviourDraws(NamedTuple):
    """The draws a step's stored action may be, per env: the actor's, with
    its tanh-squashed Gaussian's loc and log-scale and its log-prob summed
    over the action's dimensions ([n_envs, 1]), and the warm-up's uniform
    one where the uniform flag is set (a step of the warm-up)."""

    action: jax.Array
    loc: jax.Array
    log_scale: jax.Array
    log_prob: jax.Array
    uniform_action: jax.Array
    uniform: jax.Array


def behaviour_draws(
    pi: Any,
    action: jax.Array,
    log_probs: jax.Array,
    uniform_action: jax.Array,
    uniform: jax.Array,
) -> Optional[BehaviourDraws]:
    """The step's draws, the actor pi's action (log_probs per
    dimension) and the warm-up's uniform_action; None unless pi is a
    tanh-squashed diagonal Gaussian, whose replay keeps none."""
    gaussian = latent(pi)
    if not (isinstance(pi, Squash) and isinstance(gaussian, distrax.Normal)):
        return None
    return BehaviourDraws(
        action=action,
        loc=gaussian.loc,
        log_scale=jnp.log(gaussian.scale),
        log_prob=jnp.sum(log_probs, axis=-1, keepdims=True),
        uniform_action=uniform_action,
        uniform=uniform,
    )


def stored_behaviour(draws: BehaviourDraws, stored: jax.Array) -> dict:
    """The BEHAVIOUR_FIELDS of the rows storing stored: the actor's
    values where a row stores its draw, the uniform density where it stores
    the warm-up's, NaN elsewhere. A row stores a draw where its action is
    the draw's to the bit: two continuous draws, or an expert's action and
    a draw, are never equal."""

    def stores(draw: jax.Array) -> jax.Array:
        return jnp.all(stored == draw, axis=-1, keepdims=True)

    by_actor = stores(draws.action)
    by_uniform = jnp.logical_and(draws.uniform, stores(draws.uniform_action))
    # The uniform density on [-1, 1]^d, rounded once to float32.
    uniform_log_prob = -stored.shape[-1] * math.log(2.0)
    log_prob = jnp.where(by_uniform, uniform_log_prob, jnp.nan)
    fields = {
        "behaviour_loc": jnp.where(by_actor, draws.loc, jnp.nan),
        "behaviour_log_scale": jnp.where(by_actor, draws.log_scale, jnp.nan),
        "behaviour_log_prob": jnp.where(by_actor, draws.log_prob, log_prob),
    }
    return {name: value.astype(jnp.float32) for name, value in fields.items()}


#: explore(pi, key, step) -> action: a behaviour policy. From the
#: policy pi at the last observations (a distribution; DQN's greedy
#: Q-policy), a key of its own and the timestep, the actions to take: in
#: [-1, 1], or a discrete action's index (explore_pipeline).
Explore = Callable[[Any, jax.Array, jax.Array], jax.Array]


def acts_on_the_choice(transform: Any) -> bool:
    """Whether transform is a residual one, whose base the warm-up keeps: it
    acts on the chosen action, a uniform one included."""
    return transform is not None and (
        "transform_action" in transform.implemented_phases()
    )


def executed_action(
    transform: Any, action: jax.Array, acting: ActingState, raw_obs: jax.Array
) -> jax.Array:
    """The policy's action through a residual transform (its
    transform_action), from the expert's action on acting; the
    action itself otherwise (gain mode's actuation comes after the choice)."""
    if transform is None or "transform_action" not in transform.implemented_phases():
        return action
    inputs = TransformInputs(raw_obs=raw_obs, expert_action=acting.expert_action)
    return transform.transform_action(action, inputs)


def explore_pipeline(
    explore: Explore,
    recurrent: bool,
    n_actions: Optional[int] = None,
    warmup: bool = True,
    transform: Any = None,
    warmups: tuple = (),
    keep_q_values: bool = False,
) -> Callable:
    """The action pipeline of the behaviour policy explore (n_actions:
    a discrete action space's size), or uniform actions, on mix_key,
    during the warm-up; an agent that never warms up (warmup=False, an
    on-policy one) draws none. The run's residual transform acts on
    either, so the warm-up draws residuals around the expert, and the policy
    action stored is the one chosen. The run's warm-up chooser (warmups:
    ExpertWarmup) may take a warm-up step instead of the uniform action,
    the expert's action entering in the space the warm-up draws, and the
    replay flags the steps the expert took.

    A recurrent actor advances its carry, its one-step time axis dropped
    from the action. A discrete action is stored as an (n_envs, 1)
    column. No log-probs or value box. keep_q_values: a greedy
    Q-network policy's Q-values are kept (ActionPipelineResult.q_values).
    """

    def pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        del rng  # the collection's carry, the action stage's
        actor = agent_state.actor_state.replace(hidden_state=acting.carry)
        pi, actor = get_pi(
            actor, actor.params, acting.obs, acting.done, recurrent, acting=True
        )
        action = explore(pi, action_key, acting.timestep)
        action = action.squeeze(0) if recurrent else action
        env_action = executed_action(transform, action, acting, raw_obs)
        discrete = n_actions is not None
        is_expert_flag = None
        after_choice = acts_on_the_choice(transform)
        if warmup:
            if n_actions is None:
                uniform_action = jax.random.uniform(
                    mix_key, minval=-1.0, maxval=1.0, shape=action.shape
                )
            else:
                legal = legal_actions_of(pi)
                if legal is None:
                    uniform_action = jax.random.randint(
                        mix_key, action.shape, minval=0, maxval=n_actions
                    )
                else:
                    uniform_action = legal_uniform_actions(
                        mix_key, action.shape, n_actions, legal
                    )
                uniform_action = uniform_action.astype(action.dtype)
            # Traced only with a warm-up chooser: a run without one is
            # unchanged.
            if warmups:
                expert_action = find_expert_action_in_choice_space(
                    transform, after_choice, acting.expert_action, action
                )
                # A discrete expert's (n_envs, 1) index column would broadcast
                # against the policy's (n_envs,) indices in the choice.
                if discrete:
                    expert_action = flatten_action_column(expert_action, False)
                    expert_action = expert_action.astype(action.dtype)
                uniform_action, expert_took = choose_warmup_actions(
                    warmups, uniform_action, WarmupInputs(expert_action, mix_key)
                )
                # The warm-up flags the steps the expert took; no later step is.
                took_this_step = jnp.logical_and(uniform, expert_took)
                stored_policy_action = action[:, None] if discrete else action
                is_expert_flag = warmup_expert_flags(
                    took_this_step, stored_policy_action
                )
            # An elementwise choice, not a cond: the same values, but on a GPU
            # a cond in the step is a conditional node of its CUDA graph, far
            # slower than the select XLA fuses with the draws
            # (PERFORMANCE_REPORT.md, DQN's warm-up choice).
            if after_choice:
                action = jnp.where(uniform, uniform_action, action)
                env_action = executed_action(transform, action, acting, raw_obs)
            else:
                env_action = jnp.where(uniform, uniform_action, env_action)
        policy_action_for_expert = None
        if after_choice:
            policy_action_for_expert = find_expert_action_in_choice_space(
                transform, after_choice, acting.expert_action, action
            )
        q_values = None
        if keep_q_values:
            q_values = pi.q_values.squeeze(0) if recurrent else pi.q_values
        return ActionPipelineResult(
            env_action=env_action,
            policy_action=action[:, None] if discrete else action,
            is_expert_flag=is_expert_flag,
            buffer_action=env_action[:, None] if discrete else None,
            new_actor_hidden=actor.hidden_state if recurrent else None,
            policy_action_for_expert=policy_action_for_expert,
            q_values=q_values,
        )

    return pipeline


def legal_uniform_actions(
    key: jax.Array, shape: tuple, n_actions: int, legal: jax.Array
) -> jax.Array:
    """Actions of the given shape drawn uniformly over the legal ones (legal:
    a mask of shape (*shape, n_actions)): exploration's and the warm-up's
    random draws under ActionMask. Without a mask the callers draw with
    jax.random.randint where they stand, so an unmasked run's draws and
    their recorded call sites stay what they were (the conformance tests
    find each draw by the function that makes it)."""
    logits = jnp.where(jnp.reshape(legal, (*shape, n_actions)), 0.0, ILLEGAL_LOGIT)
    return jax.random.categorical(key, logits)


def legal_actions_of(pi: Any) -> Optional[jax.Array]:
    """The legal-action mask a greedy Q-network policy carries (ActionMask);
    None for any other policy, or where every action is legal."""
    return getattr(pi, "legal", None)


def epsilon_greedy(epsilon: Schedule, n_actions: int) -> Explore:
    """DQN's behaviour policy: with probability epsilon (a schedule of
    the timestep) a uniform action, over the legal ones under a mask
    (ActionMask), else the greedy one."""

    def explore(pi: Any, key: jax.Array, step: jax.Array) -> jax.Array:
        greedy_action = pi.mode()  # argmax_a Q(s, a)
        explore_key, random_key = jax.random.split(key)
        legal = legal_actions_of(pi)
        if legal is None:
            random_action = jax.random.randint(
                random_key, shape=greedy_action.shape, minval=0, maxval=n_actions
            )
        else:
            random_action = legal_uniform_actions(
                random_key, greedy_action.shape, n_actions, legal
            )
        random_action = random_action.astype(jnp.int32)
        explore = jax.random.uniform(explore_key, shape=greedy_action.shape)
        return jnp.where(
            explore < schedule_value_at(epsilon, step), random_action, greedy_action
        )

    return explore


def with_action_noise_keys(
    action_pipeline: Optional[Callable], extensions: Any, recurrent: bool, n_envs: int
) -> Optional[Callable]:
    """action_pipeline (the policy's, when None) sampling its policy with
    the key its stack's action_noise_key phases make of the collector's
    (GSDE: one per exploration period); action_pipeline itself when no
    extension has the phase, decided before tracing."""
    if not any("action_noise_key" in e.implemented_phases() for e in extensions):
        return action_pipeline
    inner = default_pipeline(action_pipeline, recurrent, n_envs)

    def keyed(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        action_key = extensions.apply_action_noise_key(
            agent_state, action_key, acting.timestep
        )
        return inner(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key)

    return keyed
