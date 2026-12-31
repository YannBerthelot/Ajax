"""The training loop the agents share.

An agent's make_train builds a TrainLoop and hands it what
makes the agent its algorithm: how to initialise its state and how to
update it. The loop owns everything else, the same for every agent::

    fresh run:  state = init(key), then every extension's initial state
                and one-shot pretraining
    resumed:    state = the checkpointed state
    iterate:    collect one step per env (off-policy) or a rollout (on-policy)
                if timestep >= learning_starts and the tick reaches a
                multiple of update_every (on-policy: always):
                    state, aux = update(state, experience)
                    apply the extensions' post_update
                else:
                    aux = the last update's metrics (NaN before the first)
                evaluate and log every log_frequency steps

An off-policy agent that acts, trains and evaluates its own way (the world
models: a planner or a filtered latent acts through the row collector, a
train ratio schedules the updates) supplies those steps too, and the loop
runs them in the same order (TrainLoop.off_policy)::

    iterate:    state, experience = collect(state, tick)
                repeat n_updates(tick, state) times:
                    state, _ = update(state, experience)
                    apply the extensions' post_update
                evaluate and log every evaluation.every ticks

A replay agent given a dataset trains offline instead
(TrainLoop.offline)::

    fresh run:  the replay and the normalisers start from the dataset
    iterate:    state, aux = update(state, None)   # no environment step
                apply the extensions' post_update
                evaluate and log every log_frequency updates

The result is train(key, index, initial_state, resume_from_state),
which ajax.agents.base.ActorCritic.train vmaps over seeds. Without a
logging config it is ajax.perf_utils.build_resumable_train's one
jitted scan and returns (state, None) with the evaluation not even traced
(tracing alone rebuilds the evaluation env), or in chunks when a stop request
(train's checkpoint_path) splits it. With one it evaluates every
log_frequency steps, whether or not a backend (W&B, TensorBoard) records
the logs, and returns (state, evaluations): every logged key's values at
the evaluations, in order, padded to the most a call makes with -1 (integer
leaves, the timestep) and NaN. It then trains in chunks, the ticks up to the
next evaluation, each a jitted scan, and evaluates between them in a program
of its own (ajax.perf_utils.build_chunked_train), as Brax does: an
evaluation inside the training program slows every tick of it. The ticks
that evaluate are known before the run, from the steps each tick takes, so
the evaluations come on the ticks and states they would in one scan.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.tree_util import Partial as partial

from ajax.agents.update_steps import (
    all_of,
    apply_post_update,
    reached,
    reaches_multiple,
    run_if,
)
from ajax.async_evaluation import AsyncEvaluator
from ajax.buffers.dataset import TransitionDataset, fill_replay
from ajax.buffers.successors import check_final_observations
from ajax.controller import Controller, make_run_controller, reads_progress
from ajax.environments.create import strip_ajax_wrappers
from ajax.environments.interaction import (
    collect_experience,
    expert_collect_kwargs,
    force_reset,
    preallocate_last_rollout,
    reward_statistics,
    should_use_uniform_sampling,
    with_action_noise_keys,
    with_reward_statistics,
)
from ajax.environments.obs_norm import mirror_obs_norm, update_obs_norm
from ajax.environments.utils import raw_obs_columns, steps_in_python
from ajax.extensions.base import Extension, ExtensionStack
from ajax.interrupt import StopRequest
from ajax.log import (
    MetricsWindow,
    compose_eval_metrics,
    evaluate_and_log,
    maybe_eval_and_log,
    unevaluated,
)
from ajax.logging.wandb_logging import LoggingConfig, start_async_logging, vmap_log
from ajax.networks.sharing import mirror_shared_encoder
from ajax.perf_utils import (
    PlannedTicks,
    build_chunked_train,
    build_resumable_train,
    plan_ticks,
    run_planned,
)
from ajax.random_keys import derive_key
from ajax.state import EnvironmentConfig
from ajax.types import NormalizationInfo
from ajax.user_warnings import warn_user
from ajax.utils import online_normalize

#: The phases of an on-policy agent acting with its own Gaussian policy,
#: which the loop's collector samples (GSDE): the policy network's settings
#: and the key of its noise.
POLICY_NOISE_PHASES = frozenset({"network_settings", "action_noise_key"})

#: The extension phases the loop applies for every agent: a fresh run's
#: one-shot pretrain, post_update after each update, eval_metrics at each
#: evaluation, observe wherever the shared collector and evaluation meet an
#: observation, action in the shared collector's action stage, track_memory
#: after its env step and eval_action in the shared evaluation (an agent
#: rolling out on its own removes those four), and optimizer_settings when
#: the agent is built (one with optimisers of its own removes it). An agent
#: adds the phases its own update applies
#: (ActorCritic.supported_extension_phases).
LOOP_PHASES = frozenset(
    {
        "pretrain",
        "optimizer_settings",
        "post_update",
        "eval_metrics",
        "observe",
        "action",
        "eval_action",
        "track_memory",
    }
)


#: init(key) -> agent_state: a fresh agent state. One-shot pretraining
#: (behaviour cloning) is an extension's, on a key the loop splits off.
Init = Callable[[jax.Array], Any]
#: update(agent_state, experience) -> (agent_state, aux): one update on
#: the experience just collected (a replay agent samples its buffer instead).
Update = Callable[[Any, Any], tuple[Any, Any]]
#: update(agent_state, rollout, agent_state_at_rollout_start) -> (agent_state,
#: aux): one update on the rollout just collected from the agent state
#: agent_state_at_rollout_start (a recurrent agent replays the rollout from
#: the memories it started with).
RolloutUpdate = Callable[[Any, Any, Any], tuple[Any, Any]]
#: collect(agent_state, tick) -> (agent_state, experience): an agent's
#: own acting and storing of one step per env on the absolute tick (the
#: argument tick);
#: experience is what its updates read (a replay agent: the tick, which
#: locates the replay's newest rows).
Collect = Callable[[Any, Any], tuple[Any, Any]]
#: iteration(agent_state, index, tick) -> (agent_state, aux): one tick,
#: tick the absolute, unbatched scan index (offset on resume by
#: ActorCritic.resume_iteration_offset); aux is what its evaluation
#: logs of it (an agent returning every iteration's output: that output).
Iteration = Callable[[Any, Any, Any], tuple[Any, Any]]
#: log(agent_state, aux, index, tick) -> (agent_state, metrics): the
#: evaluation after the given tick and its logs; metrics are what it
#: logged (the sentinel when its gate stayed shut).
Log = Callable[[Any, Any, Any, Any], tuple[Any, Optional[dict]]]


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """An agent's own evaluation, every N ticks (the field every; None: never),
    or, given steps_before(tick) (the env steps, summed over envs, of the
    absolute ticks before tick), on each tick whose steps reach a
    multiple of every env steps (the field every): an agent whose ticks are not all env
    steps (TD-MPC2's held ticks) cannot keep a step cadence in ticks. The
    gate reads the unbatched tick, not the per-seed timestep, so that its
    lax.cond stays a real cond under the seed vmap.

    metrics(agent_state, aux) are its training metrics (timestep
    included), updated with its policy's evaluate(agent_state, key)
    when it has one and the extensions' eval_metrics;
    after_log(agent_state, logged) runs on every tick after the gate.
    """

    metrics: Callable[[Any, Any], dict]
    every: Optional[int]
    evaluate: Optional[Callable[[Any, jax.Array], dict]] = None
    after_log: Optional[Callable[[Any, jax.Array], Any]] = None
    steps_before: Optional[Callable[[Any], Any]] = None

    def due(self, tick: Any) -> Optional[jax.Array]:
        """Whether the given tick evaluates; None when none does."""
        if not self.every:
            return None
        if self.steps_before is None:
            return (tick + 1) % self.every == 0
        multiples_after = self.steps_before(tick + 1) // self.every
        return self.steps_before(tick) // self.every < multiples_after

    def ticks(self, ticks: np.ndarray) -> np.ndarray:
        """The due method over a NumPy array of absolute ticks."""
        due = self.due(ticks)
        return np.zeros(ticks.shape, dtype=bool) if due is None else np.asarray(due)

    def count(self, n_ticks: int) -> int:
        """The most evaluations n_ticks consecutive ticks make."""
        return -(-n_ticks // self.every) if self.every else 0


def record(rows: dict, count: jax.Array, metrics: dict) -> tuple[dict, jax.Array]:
    """Write metrics into row number count of rows when they are an
    evaluation (their timestep is not the -1 sentinel), else nothing.

    Returns the rows and the count of evaluations written.
    """
    past_end = jax.tree.leaves(rows)[0].shape[0]
    if not past_end:  # a call too short to evaluate
        return rows, count
    evaluated = metrics["timestep"] >= 0
    row = jnp.where(evaluated, count, past_end)  # out of bounds: dropped
    rows = jax.tree.map(lambda r, m: r.at[row].set(m, mode="drop"), rows, metrics)
    return rows, count + evaluated


def fresh_state(
    init: Init,
    extensions: ExtensionStack,
    total_steps: int,
    key: Any,
    **context: Any,
) -> Any:
    """A fresh run's state: init(init_key) on split(key), then the
    extensions' initial states and one-shot pretraining on
    extension_key (ExtensionStack.apply_init; context: the
    pretraining's static context fields)."""
    init_key, extension_key = jax.random.split(key)
    env_args = context.get("env_args")
    state = with_obs_norm(init(init_key), env_args)
    state = with_horizon(state, env_args, total_steps)
    state = extensions.apply_init(state, extension_key, total_steps, **context)
    # The pretraining may have stepped a critic whose encoder the actor reads.
    return mirror_shared_encoder(state)


def summed_in_window(iteration: Callable[..., tuple[Any, Any]]) -> Callable:
    """iteration, its aux also added to the state's window
    (BaseAgentState.metrics_window) where the state has one."""

    def summed(agent_state: Any, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        agent_state, aux = iteration(agent_state, *args, **kwargs)
        window = agent_state.metrics_window
        if window is None:
            return agent_state, aux
        return agent_state.replace(metrics_window=window.add(aux)), aux

    return summed


def logging_means(log: Log) -> Log:
    """log reading the window's means in place of the last tick's aux, and
    the window emptied once a log is written (n_logs moved)."""

    def log_means(
        agent_state: Any, aux: Any, index: Any, tick: Any
    ) -> tuple[Any, Optional[dict]]:
        window = agent_state.metrics_window
        if window is None:
            return log(agent_state, aux, index, tick)
        logs = agent_state.n_logs
        agent_state, metrics = log(agent_state, window.mean(), index, tick)
        window = window.reset_where(agent_state.n_logs != logs)
        return agent_state.replace(metrics_window=window), metrics

    return log_means


def with_actor_metrics_slot(agent_state: Any, one_update: Callable[[Any], Any]) -> Any:
    """agent_state with the slot its update keeps the actor's last metrics
    in (BaseAgentState.last_actor_metrics, update_steps.run_actor_if):
    their structure, read from the trace of one_update (a state to the
    state after one update), NaN until the actor's first step, so the scan
    carry keeps one structure from the first update. A state that has the
    slot keeps it."""
    if agent_state.last_actor_metrics is not None:
        return agent_state
    kept = jax.eval_shape(one_update, agent_state).last_actor_metrics
    return agent_state.replace(last_actor_metrics=unevaluated(kept))


def with_update_metrics_slot(
    agent_state: Any, first_metrics: Callable[[Any], Any]
) -> Any:
    """agent_state with the slot a run updating every few steps keeps its
    last update's metrics in (BaseAgentState.last_update_metrics,
    TrainLoop.maybe_update): their structure, read from the trace of
    first_metrics (a state to the metrics of an update), NaN until the first
    update. A state that has the slot keeps it."""
    if agent_state.last_update_metrics is not None:
        return agent_state
    metrics = jax.eval_shape(first_metrics, agent_state)
    return agent_state.replace(last_update_metrics=unevaluated(metrics))


def with_metrics_window(agent_state: Any, tick_metrics: Callable[[Any], Any]) -> Any:
    """agent_state with the window a run logging means sums its training
    metrics in (BaseAgentState.metrics_window), empty: their structure is
    read from the trace of tick_metrics (a state to a tick's metrics). A
    state that has the window keeps it, and one whose ticks hand no metrics
    (an agent keeping its own) gets none."""
    if agent_state.metrics_window is not None:
        return agent_state
    shapes = jax.eval_shape(tick_metrics, agent_state)
    if not jax.tree.leaves(shapes):
        return agent_state
    return agent_state.replace(metrics_window=MetricsWindow.zeros(shapes))


def with_horizon(agent_state: Any, env_args: Any, total_steps: int) -> Any:
    """A state whose collector keeps the run's horizon total_steps,
    which a feature reading the training progress needs
    (ajax.controller.reads_progress); a resumed run measures its
    progress against the run's horizon too (TrainLoop.continued)."""
    if env_args is None or not reads_progress(env_args):
        return agent_state
    horizon = jnp.asarray(total_steps, jnp.int32)
    collector = agent_state.collector_state.replace(max_timesteps=horizon)
    return agent_state.replace(collector_state=collector)


def with_obs_norm(agent_state: Any, env_args: Any = None) -> Any:
    """An agent normalising its own observations (the collector's
    obs_norm_info) with those statistics mirrored on its networks, which
    apply them; collection refreshes the mirror at every step, and setting
    it at init keeps the scan carry's structure fixed. An agent storing
    normalised observations (env_args.store_normalized_obs) gets no
    mirror: its networks read them as stored."""
    collector = getattr(agent_state, "collector_state", None)
    stats = None if collector is None else collector.obs_norm_info
    if stats is None or getattr(env_args, "store_normalized_obs", False):
        return agent_state
    return mirror_obs_norm(agent_state, stats)


def seed_replay(
    agent_state: Any, data: TransitionDataset, env_args: EnvironmentConfig
) -> Any:
    """agent_state with data's rows in its replay, where they stay
    (ajax.buffers.dataset.fill_replay), and in the normalisers it
    has (count_in_normalisers)."""
    collector = agent_state.collector_state
    collector = collector.replace(
        buffer_state=fill_replay(
            collector.buffer_state, data, env_args.keep_terminal_obs
        )
    )
    agent_state = agent_state.replace(collector_state=collector)
    return count_in_normalisers(
        agent_state, data.obs, data.reward, data.terminated, data.truncated, env_args
    )


def count_in_normalisers(
    agent_state: Any,
    obs: Any,
    rewards: Any,
    terminated: Any,
    truncated: Any,
    env_args: EnvironmentConfig,
) -> Any:
    """The agent state with rows written to its replay before training
    counted in the normalisers it has, each row once, as collection counts
    its own: their observations in its own observation statistics, mirrored
    on its networks, and in the env's reward statistics the reward or, with
    the normaliser's gamma, the discounted return of the episode so far (its
    running return left as it is). Time runs along the first axis of the
    rewards and the episode ends, the envs along the others; the
    observations keep their columns last. A normaliser the agent lacks
    costs nothing."""
    collector = agent_state.collector_state
    env = env_args.env
    if collector.obs_norm_info is not None:
        obs = jnp.asarray(obs)
        _, obs_stats = update_obs_norm(
            obs.reshape(-1, obs.shape[-1]),
            collector.obs_norm_info,
            raw_obs_columns(env),
        )
        collector = collector.replace(obs_norm_info=obs_stats)
    stats = reward_statistics(collector.env_state)
    if stats is not None:
        gamma = strip_ajax_wrappers(env)[1].get("gamma") or 0.0
        ends = jnp.logical_or(jnp.asarray(terminated), jnp.asarray(truncated))

        # The reward normaliser's running return, as the env's normaliser
        # steps through the rows: restarted after each episode's end.
        def add_reward(running: jax.Array, row: tuple) -> tuple[jax.Array, jax.Array]:
            reward, end = row
            running = reward + gamma * running
            return jnp.where(end, 0.0, running), running

        rewards = jnp.asarray(rewards, jnp.float32)
        _, returns = jax.lax.scan(
            add_reward, jnp.zeros_like(rewards[0]), (rewards, ends)
        )
        returns = returns.reshape(-1, 1)
        _, count, mean, mean_2, var = online_normalize(
            returns,
            stats.count,
            stats.mean,
            stats.mean_2,
            shift=False,
            returns=returns,
        )
        stats = NormalizationInfo(var, count, mean, mean_2, stats.returns)
        env_state = with_reward_statistics(collector.env_state, stats)
        collector = collector.replace(_env_state=env_state)
    return with_obs_norm(agent_state.replace(collector_state=collector))


def check_replay(agent_state: Any) -> None:
    """Stop a run whose replay overwrote final observations its rows still
    needed (ajax.buffers.successors.check_final_observations)."""
    collector = getattr(agent_state, "collector_state", None)
    check_final_observations(getattr(collector, "buffer_state", None))


def whole_call(
    planned: Optional[PlannedTicks], num_updates: int
) -> Optional[Callable[[Any, Any, Any], Any]]:
    """A call's num_updates ticks as planned (build_resumable_train's
    run_ticks), keeping no aux; None without a plan, or where it leaves the
    ticks to gate their updates."""
    layout = None if planned is None else planned.layout(0, num_updates)
    if planned is None or layout is None:
        return None

    def run_ticks(agent_state: Any, index: Any, first_tick: Any) -> Any:
        return planned.run(agent_state, index, first_tick, layout, keep_aux=False)[0]

    return run_ticks


class CallHooks:
    """Where one train call's callbacks report: its progress, its printer
    (on_evaluation) and its runs' identifiers, set for each call. A program
    train keeps between calls (ActorCritic._member_runner) calls the hooks
    it was built with: callbacks closing over a call's own objects would
    report a later call to the first one's progress bar and runs."""

    def __init__(self) -> None:
        self.progress: Optional[Callable] = None
        self.on_evaluation: Optional[Callable] = None
        self.run_ids: Optional[Sequence[str]] = None
        #: Whether a call is using them: a second call at the same time
        #: builds a program of its own.
        self.busy = False

    def set_for(
        self, logging_config: Optional[LoggingConfig], run_ids: Optional[Sequence[str]]
    ) -> None:
        self.progress = getattr(logging_config, "on_progress", None)
        self.on_evaluation = getattr(logging_config, "on_evaluation", None)
        self.run_ids = run_ids

    def report_progress(self, done: float, index: Any) -> None:
        if self.progress is not None:
            self.progress(done, index)

    def log(self, metrics: dict, index: Any) -> None:
        # In the training process first, then to the backends' worker.
        if self.on_evaluation is not None:
            self.on_evaluation(metrics, index)
        vmap_log(metrics, index, run_ids=self.run_ids or ())


@dataclasses.dataclass(frozen=True, eq=False)
class TrainLoop:
    """One call's environment, budget, extensions and logging (compared and
    hashed by identity: the environment's parameters are arrays).

    A call trains from start_timestep (a resumed run's timestep, else 0)
    to end_timestep (None: the horizon); total_timesteps is the
    run's horizon: every schedule (the extensions' total_steps, the
    training fraction, the logging's end) runs over the whole run, so a run
    split into calls follows the schedules of one call; the call's own
    iterations come from its budget.
    """

    env_args: EnvironmentConfig
    total_timesteps: int
    num_episode_test: int
    extensions: ExtensionStack
    log: bool
    log_fn: Callable
    log_frequency: Optional[int]
    start_timestep: int = 0
    end_timestep: Optional[int] = None
    #: The agent's expert_policy, whose actions collection stores.
    expert_policy: Any = None
    #: A transition dataset to train on alone (offline).
    offline_data: Optional[TransitionDataset] = None
    #: Evaluate only in the last fifth of training
    #: (LoggingConfig.evaluate_last_fifth_only).
    evaluate_last_fifth_only: bool = False
    #: Log each test episode's return (LoggingConfig.episode_returns).
    episode_returns: bool = False
    #: Log each training metric's mean over the updates since the last log,
    #: not the last update's value (LoggingConfig.training_metrics).
    window_means: bool = False
    #: Scores the evaluations on a device of its own while training goes on
    #: (LoggingConfig.evaluation_device); None: each evaluation runs between
    #: chunks of training.
    evaluator: Optional[AsyncEvaluator] = None
    #: Called as training goes on, about twenty to a hundred times a call
    #: (LoggingConfig.on_progress, build_chunked_train).
    progress: Optional[Callable[[float, Any], None]] = None
    #: train's unroll_ticks: a group of ticks between two updates runs its
    #: ticks one after another in its program, not in a loop (run_planned).
    unroll_ticks: bool = False
    #: Whether off_policy's ticks run as their updates were planned
    #: (planned_ticks). None: on accelerators, where each tick's cond is a
    #: conditional node of its CUDA graph. On a CPU the gated ticks keep the
    #: update a computation of its own, inside its cond's branch, which ran
    #: SAC, TD3, REDQ and ASAC 5%, IQL 7% and DAgger 13% faster there.
    plans_ticks: Optional[bool] = None
    #: train's checkpoint_path: the signals' request the chunks stop on
    #: (ajax.interrupt), which then trains in pieces even without logging.
    stop: Optional[StopRequest] = None

    @classmethod
    def create(
        cls,
        env_args: EnvironmentConfig,
        total_timesteps: int,
        num_episode_test: int,
        run_ids: Optional[Sequence[str]] = None,
        logging_config: Optional[LoggingConfig] = None,
        extensions: Sequence[Extension] = (),
        start_timestep: int = 0,
        end_timestep: Optional[int] = None,
        expert_policy: Any = None,
        offline_data: Optional[TransitionDataset] = None,
        unroll_ticks: bool = False,
        stop: Optional[StopRequest] = None,
        plans_ticks: Optional[bool] = None,
        hooks: Optional[CallHooks] = None,
    ) -> TrainLoop:
        """The loop of one make_train call; starts the logging worker
        when logging_config names a backend. Its callbacks report through
        hooks, set here for this call when none are given."""
        log_frequency, evaluator = None, None
        if hooks is None:
            hooks = CallHooks()
            hooks.set_for(logging_config, run_ids)
        log_fn = hooks.log
        if logging_config is not None:
            if logging_config.backend:
                start_async_logging()
            log_frequency = logging_config.log_frequency
            device = logging_config.evaluation_device
            if device is not None and steps_in_python(env_args.env):
                raise ValueError(
                    "An environment stepped in Python (Gymnasium) is evaluated"
                    " in the training process: it takes no evaluation_device."
                )
            if device is not None:
                evaluator = AsyncEvaluator(device, len(run_ids or ()), log_fn)
        return cls(
            env_args=env_args,
            total_timesteps=total_timesteps,
            num_episode_test=num_episode_test,
            extensions=ExtensionStack(extensions),
            log=logging_config is not None,
            log_fn=log_fn,
            log_frequency=log_frequency,
            start_timestep=start_timestep,
            end_timestep=end_timestep,
            expert_policy=expert_policy,
            offline_data=offline_data,
            evaluate_last_fifth_only=(
                logging_config is not None and logging_config.evaluate_last_fifth_only
            ),
            episode_returns=getattr(logging_config, "episode_returns", False)
            or any(extension.logs_episode_returns for extension in extensions),
            window_means=logging_config is not None
            and (
                getattr(logging_config, "training_metrics", "last") == "mean"
                or any(extension.logs_window_means for extension in extensions)
            ),
            evaluator=evaluator,
            progress=(
                None
                if getattr(logging_config, "on_progress", None) is None
                else hooks.report_progress
            ),
            unroll_ticks=unroll_ticks,
            stop=stop,
            plans_ticks=plans_ticks,
        )

    def check_stop(self, returns_iterations: bool) -> None:
        """Refuse a stop (train's checkpoint_path) a train function cannot
        honour."""
        if returns_iterations:
            raise ValueError(
                "An agent returning every iteration's output trains in one"
                " program: it takes no checkpoint_path."
            )

    @property
    def mode(self) -> str:
        return self.env_args.mode

    @property
    def budget(self) -> int:
        """The timesteps this call trains for."""
        end = self.total_timesteps if self.end_timestep is None else self.end_timestep
        return end - self.start_timestep

    def replay_rows_per_env(self) -> int:
        """The rows per env a fresh run writes to its replay: those its
        extensions write before training (ExpertPrefill, PriorData), an
        offline dataset's, then one per tick up to the run's horizon, none
        offline. A call of no step (a checkpoint skeleton) writes none."""
        n_envs = self.env_args.n_envs
        rows = sum(extension.replay_rows(n_envs) for extension in self.extensions)
        if self.offline_data is not None:
            return -(-(rows + len(self.offline_data.reward)) // n_envs)
        ticks = (self.total_timesteps - self.start_timestep) // n_envs
        return -(-rows // n_envs) + (ticks if self.budget else 0)

    def warn_if_partial(self, per_iteration: int, unit: str) -> None:
        """Warn when the budget is not a whole number of iterations of
        per_iteration env steps (unit names them): the iterations
        stop at a multiple of it, not at the call's end, so the run trains
        another number of steps than asked and an evaluation due at that end
        never happens: the evaluations returned hold no column for it."""
        if self.budget % per_iteration:
            end = self.start_timestep + self.budget
            message = (
                f"n_timesteps={self.budget} is not a multiple of the"
                f" {per_iteration} env steps of one iteration ({unit}): the run"
                f" stops at a multiple of {per_iteration}, so an evaluation due"
                f" at timestep {end} does not happen."
                f" Pass a multiple of {per_iteration}."
            )
            if self.start_timestep + per_iteration > self.total_timesteps:
                message += (
                    " The one iteration that runs ends past the run's last"
                    " timestep, so no evaluation is recorded."
                )
            warn_user(message)

    def warn_if_inside_warmup(self, learning_starts: int) -> None:
        """Warn when the call ends before the first update, at
        learning_starts steps collected: the run collects random steps
        and its evaluations score a policy that never trained, which a short
        test run met in silence."""
        end = self.start_timestep + self.budget
        if self.budget > 0 and end < learning_starts:
            warn_user(
                f"This call ends at timestep {end}, before the first update at"
                f" learning_starts={learning_starts} steps collected: the agent"
                " does not train, and its evaluations score the untrained"
                " policy. Pass more n_timesteps, or a lower learning_starts."
            )

    def n_rollouts(self, n_steps: int, timesteps: Optional[int] = None) -> int:
        """The iterations of on_policy for n_steps rollouts over
        timesteps (None: the budget, warning when it is not whole
        rollouts): the whole rollouts it holds, as purejaxrl, ppo2, CleanRL
        and purejaxql train, and one when it holds none (as UDRL and APG)."""
        per_rollout = self.env_args.n_envs * n_steps
        if timesteps is None:
            self.warn_if_partial(per_rollout, "n_envs x n_steps")
            timesteps = self.budget
        return max(timesteps // per_rollout, 1)

    @property
    def n_evaluations(self) -> int:
        """The most evaluations one call ending at its budget makes
        (evaluations_until)."""
        return self.evaluations_until(self.start_timestep + self.budget)

    def evaluations_until(self, timestep: int) -> int:
        """The most evaluations one call reaching timestep makes:
        ajax.log's gate counts each one as a log point, so the k-th of
        the run comes at timestep k * log_frequency or later, and none
        comes past the horizon."""
        if not self.log or not self.log_frequency:
            return 0
        f = self.log_frequency
        return min(self.total_timesteps, timestep) // f - self.start_timestep // f

    def logging_ticks(self, steps_per_tick: int) -> Callable[[np.ndarray], np.ndarray]:
        """Which ticks of this call (a NumPy array) evaluate_and_log's gate
        opens after, each tick taking steps_per_tick steps from the call's
        start_timestep: those whose steps reach a multiple of log_frequency.
        The gate itself still decides (the horizon, the last fifth alone).
        The ticks count from the call's first, as the families planning with
        it number them (their resume_iteration_offset is 0)."""
        f = self.log_frequency

        def due(ticks: np.ndarray) -> np.ndarray:
            if not f:
                return np.zeros(ticks.shape, dtype=bool)
            before = self.start_timestep + ticks * steps_per_tick
            return (before + steps_per_tick) // f > before // f

        return due

    # -- the steps of an iteration -----------------------------------------
    def collect_kwargs(self, recurrent: bool, **kwargs: Any) -> dict:
        """collect_experience's arguments for this run. With the agent's
        expert, its action pipeline also stores the expert's actions from the
        expert's tracked state, the run's action extensions act on its
        result, gain mode actuates the chosen action through the expert, and
        the default pipeline runs the run's warm-up chooser
        (expert_collect_kwargs); without it, the action extensions acting
        with an expert of their own (IBRL)."""
        common = {"recurrent": recurrent, "mode": self.mode, "env_args": self.env_args}
        args = dict(common)
        # An extension reading each step (after_collect) reads the action each
        # env executed, which the transition then keeps.
        if "after_collect" in self.extensions.implemented_phases():
            args["store_executed_action"] = True
        args.update(kwargs)
        n_envs = self.env_args.n_envs
        # The policy samples its noise with the extensions' key (GSDE's),
        # inside every stage below.
        pipeline = with_action_noise_keys(
            kwargs.get("action_pipeline"), self.extensions, recurrent, n_envs
        )
        if pipeline is not None:
            args["action_pipeline"] = pipeline
        if self.expert_policy is None:
            stage = expert_collect_kwargs(
                None,
                pipeline,
                recurrent,
                n_envs,
                extensions=self.extensions,
                total_timesteps=self.total_timesteps,
            )
            args.update(stage)
            return args
        # The observation features read the expert the collector tracks.
        expert = {"expert": self.expert_policy} if self.env_args.observers else {}
        transform = next(iter(self.env_args.transforms), None)
        warmups = self.env_args.warmups
        args.update(
            expert_collect_kwargs(
                self.expert_policy,
                pipeline,
                recurrent,
                n_envs,
                transform,
                warmups,
                self.extensions,
                self.total_timesteps,
            )
        )
        args.update(expert)
        return args

    def after_collect(self, agent_state: Any, transition: Any) -> Any:
        """apply_after_collect on the step's transition, on a key derived
        from the collection's, which it leaves as it is."""
        if "after_collect" not in self.extensions.implemented_phases():
            return agent_state
        return self.extensions.apply_after_collect(
            agent_state,
            transition,
            derive_key(agent_state.collector_state.rng, "after_collect"),
            self.total_timesteps,
        )

    def post_update(self, agent_state: Any) -> Any:
        """apply_post_update at the collector's timestep, then the
        actor's copy of a shared encoder taken from the critic the update
        stepped (mirror_shared_encoder)."""
        agent_state = apply_post_update(
            self.extensions,
            agent_state,
            agent_state.collector_state.timestep,
            self.total_timesteps,
        )
        return mirror_shared_encoder(agent_state)

    def maybe_update(
        self,
        agent_state: Any,
        learning_starts: int,
        update: Callable[[Any], tuple[Any, Any]],
        timestep: Optional[jax.Array] = None,
        trains: Any = True,
        planned: Optional[bool] = None,
    ) -> tuple[Any, Any]:
        """update and apply post_update on a tick that trains (trains, by
        default every one) once timestep, by default the steps collected,
        reaches learning_starts; otherwise the metrics have the update's
        structure, filled with NaN (which the logger drops), or, on a state
        keeping them (last_update_metrics) in a run that logs, those of the
        last update. planned, the Python True or False, is that decision
        taken before the run (off_policy's plan): no gate is traced."""

        def do_update(agent_state: Any) -> tuple[Any, Any]:
            # A jit of its own around the update, a deliberate workaround for
            # XLA's CPU scheduling: JAX lowers it to a call of its own, which
            # XLA's CPU pipeline runs up to about 10% faster than the same
            # operations inlined in the training step (DQN, SAC, AVG;
            # PERFORMANCE_REPORT.md). The outputs move by rounding at most.
            agent_state, aux = jax.jit(update)(agent_state)
            # One (1,)-shaped leaf per metric: the metric-flattening contract.
            aux = jax.tree.map(lambda x: jnp.reshape(x, (1,)), aux)
            return self.post_update(agent_state), aux

        if timestep is None:
            timestep = agent_state.collector_state.timestep
        # No gate at learning_starts <= 0 (reached's Python True): a traced
        # one, always true there, still made every seed of a vmapped run
        # compute the update and select each leaf of its state, each step.
        gate = all_of(reached(learning_starts, timestep), trains)
        if planned is not None:
            gate = planned
        # A run that logs nothing reads no metrics: its state's slot stays
        # as it is (NaN in a fresh run), so XLA drops what only the metrics
        # need (the loss statistics, the gradients' norm) from every update.
        if not self.log:
            return run_if(gate, do_update, agent_state)
        if trains is True or agent_state.last_update_metrics is None:
            return run_if(gate, do_update, agent_state)
        # A run logging window means counts each update once: a tick without
        # one hands NaN, which the window leaves out.
        if self.window_means:
            return run_if(gate, do_update, agent_state)
        kept = agent_state.last_update_metrics

        # Between two updates an evaluation logs the last one's metrics, as a
        # skipped actor step does (as run_actor_if does): kept on
        # the state, NaN before the first update.
        def update_and_keep() -> tuple[Any, Any]:
            stepped, metrics = do_update(agent_state)
            return stepped.replace(last_update_metrics=metrics), metrics

        if gate is True:
            return update_and_keep()
        if gate is False:
            return agent_state, kept
        # The branches close over the state, as run_if's do.
        return jax.lax.cond(gate, update_and_keep, lambda: (agent_state, kept))

    def planned_ticks(
        self,
        iteration: Callable[..., tuple[Any, Any]],
        learning_starts: int,
        update_every: int,
        before_collection: bool,
    ) -> PlannedTicks:
        """off_policy's ticks with their updates planned before the run.
        Each tick collects n_envs steps from start_timestep on, so where
        maybe_update's gate holds is known for every tick of the call: the
        same rules (reached, reaches_multiple) on the same counts, the steps
        collected before the tick (before_collection: an update learning
        from its own step) or after it. The ticks then run with no gate
        traced: on a GPU a lax.cond in a tick is a conditional node of
        its CUDA graph, about 18 µs a tick on DQN's (PERFORMANCE_REPORT.md,
        "Ticks in groups"). train runs them so where plans_ticks says (on
        accelerators, by default). iteration(agent_state, index, tick,
        planned) is a tick, planned the update's decision."""
        n_envs = self.env_args.n_envs
        size = update_every // n_envs if update_every > n_envs else 1

        def layout(begin: int, length: int) -> Optional[tuple]:
            collected = self.start_timestep + n_envs * np.arange(begin, begin + length)
            counted = collected if before_collection else collected + n_envs
            updates = np.logical_and(
                reached(learning_starts, counted),
                reaches_multiple(update_every, collected, n_envs),
            )
            return plan_ticks(np.broadcast_to(updates, collected.shape), size)

        run = partial(
            run_planned,
            partial(iteration, planned=False),
            partial(iteration, planned=True),
            unroll=self.unroll_ticks,
        )
        return PlannedTicks(layout, run)

    def used_plan(self, planned: Optional[PlannedTicks]) -> Optional[PlannedTicks]:
        """planned where plans_ticks runs it (None: on accelerators), else
        None: the ticks gate their updates."""
        plans = self.plans_ticks
        if plans is None:
            plans = jax.default_backend() != "cpu"
        return planned if plans else None

    def in_window(
        self, iteration: Iteration, log: Optional[Log], records: bool
    ) -> tuple[Iteration, Optional[Log], Callable[[Any], Any]]:
        """For a run logging window means: iteration summing its aux in the
        state's window, log reading the window's means, and the function
        giving a state its window. Any other run: the three as they are."""
        if not (self.window_means and records) or log is None:
            return iteration, log, lambda agent_state: agent_state

        def tick_metrics(agent_state: Any) -> Any:
            return iteration(agent_state, jnp.asarray(0), jnp.asarray(0))[1]

        return (
            summed_in_window(iteration),
            logging_means(log),
            partial(with_metrics_window, tick_metrics=tick_metrics),
        )

    def repeat_update(
        self, agent_state: Any, n: Any, update: Callable[[Any], tuple[Any, Any]]
    ) -> Any:
        """update then post_update, n times; the updates keep what
        they log on the state. An n derived from unbatched values (the
        tick, static hyperparameters) keeps the loop a single while loop
        under the seed vmap; one read from the per-seed state runs it to the
        largest count, each seed's state frozen after its own."""
        return jax.lax.fori_loop(
            0,
            n,
            lambda _, agent_state: self.post_update(update(agent_state)[0]),
            agent_state,
        )

    def evaluate_and_log(
        self,
        agent_state: Any,
        aux: Any,
        index: Any,
        recurrent: bool = False,
        agent_metrics: Optional[Callable[[Any], dict]] = None,
        **kwargs: Any,
    ) -> tuple[Any, Optional[dict]]:
        """Evaluate and log every log_frequency steps
        (ajax.log.evaluate_and_log), the agent's family's agent_metrics and
        the extensions' eval metrics included; returns the state and the
        metrics (None without logging), only in the last fifth of training
        when the logging configuration says so. An agent storing normalised
        observations evaluates with them normalised by its running
        statistics, unless its own controller says how it acts."""
        controller = make_run_controller(
            self.env_args, kwargs.get("controller"), self.extensions
        )
        if controller != Controller():
            kwargs.update({"controller": controller})
        if self.evaluate_last_fifth_only:
            kwargs.setdefault("last_fifth_only", True)
        if self.episode_returns:
            kwargs.setdefault("episode_returns", True)
        return evaluate_and_log(
            agent_state,
            aux,
            index,
            self.mode,
            self.env_args,
            self.num_episode_test,
            recurrent,
            self.log,
            self.log_fn,
            self.log_frequency,
            self.total_timesteps,
            extra_eval_metrics=compose_eval_metrics(
                self.extensions,
                self.total_timesteps,
                agent_metrics,
                agent_state.collector_state.env_state,
            ),
            evaluator=self.evaluator,
            **kwargs,
        )

    def evaluate_every(
        self, agent_state: Any, aux: Any, index: Any, tick: Any, evaluation: Evaluation
    ) -> tuple[Any, Optional[dict]]:
        """An agent's own evaluation and logs on the ticks
        Evaluation.due picks (ajax.log.maybe_eval_and_log,
        the extensions' eval metrics included); returns the state and the
        metrics (None without logging)."""
        logs = agent_state.n_logs
        agent_state, metrics = maybe_eval_and_log(
            agent_state,
            aux,
            index,
            evaluation.due(tick),
            metrics_fn=evaluation.metrics,
            evaluate_fn=evaluation.evaluate or (lambda *_: {}),
            extra_eval_metrics=compose_eval_metrics(
                self.extensions,
                self.total_timesteps,
                env_state=getattr(agent_state.collector_state, "env_state", None),
            ),
            log=self.log,
            log_fn=self.log_fn,
            evaluator=self.evaluator,
        )
        if evaluation.after_log is not None:
            agent_state = evaluation.after_log(agent_state, agent_state.n_logs != logs)
        return agent_state, metrics

    # -- the train function ------------------------------------------------
    def continued(self, agent_state: Any) -> Any:
        """A resumed state, its training progress measured against the
        run's horizon (a fresh state is built with it)."""
        return with_horizon(agent_state, self.env_args, self.total_timesteps)

    def train(
        self,
        init: Init,
        iteration: Iteration,
        num_updates: int,
        last_rollout: Optional[tuple[int, dict]] = None,
        evaluations: Optional[int] = None,
        update: Optional[Update] = None,
        buffer: Any = None,
        one_update: Optional[Callable[[Any], Any]] = None,
        update_metrics: Optional[Callable[[Any], Any]] = None,
        resume: Optional[Callable[[Any], Any]] = None,
        returns_iterations: bool = False,
        log: Optional[Log] = None,
        due: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        planned: Optional[PlannedTicks] = None,
    ) -> Callable:
        """The resumable train function: init (fresh runs only), then
        num_updates ticks iteration(agent_state, index, tick) -> (agent_state,
        aux). Logging, log(agent_state, aux, index, tick) evaluates after
        each tick due(ticks) marks (a NumPy array of absolute ticks to bools),
        between chunks of ticks (build_chunked_train), and the evaluations
        are recorded (see the module docstring): n_evaluations rows, or
        evaluations.

        last_rollout, a (length, collect_kwargs) pair, pre-allocates
        agent_state.last_rollout for an agent exposing its rollouts.
        The extensions' pretraining gets the env, update and the replay
        buffer (ajax.extensions.base.ExtensionContext).
        one_update, a state to the state after one update, is given by an
        update keeping its actor's last metrics: a fresh or resumed state gets
        their slot (with_actor_metrics_slot). update_metrics, a state to its
        update's metrics, is given by an update that runs every few steps:
        a fresh or resumed state gets the slot of its last metrics
        (with_update_metrics_slot). resume transforms a resumed
        state after continued (APG rebuilds its optimiser). With
        returns_iterations, iteration evaluates itself and the train
        function returns every iteration's output, stacked, logging or not,
        instead of the rows. planned (planned_ticks) runs the ticks with
        their updates decided before the run, where plans_ticks says. A run
        logging window means (window_means) sums each tick's aux on the
        state and logs the means since the last log; its planned ticks sum
        theirs (off_policy).
        """
        rows = self.n_evaluations if evaluations is None else evaluations
        planned = self.used_plan(planned)
        records = self.log and not returns_iterations
        iteration, log, with_window = self.in_window(iteration, log, records)
        if self.evaluator is not None and returns_iterations:
            raise ValueError(
                "An agent returning every iteration's output evaluates inside"
                " its training program: it takes no evaluation_device."
            )

        def with_slot(agent_state: Any) -> Any:
            if update_metrics is not None:
                agent_state = with_update_metrics_slot(agent_state, update_metrics)
            if one_update is not None:
                agent_state = with_actor_metrics_slot(agent_state, one_update)
            # Last: the window's structure is read from a tick of the state
            # as it trains, its slots in place.
            return with_window(agent_state)

        context = {"env_args": self.env_args, "update": update, "buffer": buffer}

        def init_fn(key: jax.Array, index: Any) -> Any:
            agent_state = fresh_state(
                init,
                self.extensions,
                self.total_timesteps,
                key,
                seed_index=index,
                **context,
            )
            if last_rollout is not None:
                length, collect_kwargs = last_rollout
                agent_state = preallocate_last_rollout(
                    agent_state, length, **collect_kwargs
                )
            return with_slot(agent_state)

        def resume_transform(agent_state: Any, _key: Any) -> Any:
            agent_state = with_slot(self.continued(agent_state))
            return agent_state if resume is None else resume(agent_state)

        if self.stop is not None:
            self.check_stop(returns_iterations)
            if not records:  # chunks of no evaluation, for the stop's pieces
                return build_chunked_train(
                    init_fn=init_fn,
                    tick_fn=iteration,
                    log_fn=lambda state, _aux, out, _index, _tick: (state, out),
                    due=lambda ticks: np.zeros(ticks.shape, dtype=bool),
                    num_updates=num_updates,
                    carry_out=lambda _state, _index: None,
                    resume_transform=resume_transform,
                    planned=planned,
                    stop=self.stop,
                    check=check_replay,
                )
        if not records:

            def make_scan_fn(_state: Any, _resume: bool, _key: Any, index: Any) -> Any:
                if returns_iterations:
                    return lambda agent_state, tick: iteration(agent_state, index, tick)
                return lambda agent_state, tick: (
                    iteration(agent_state, index, tick)[0],
                    None,
                )

            return build_resumable_train(
                init_fn=init_fn,
                make_scan_fn=make_scan_fn,
                num_updates=num_updates,
                resume_transform=resume_transform,
                run_ticks=(
                    None if returns_iterations else whole_call(planned, num_updates)
                ),
            )
        if log is None or due is None:
            raise ValueError("A logging run's loop needs its log and due.")

        def logged(agent_state: Any, index: Any, tick: Any) -> tuple[Any, Any]:
            agent_state, aux = iteration(agent_state, index, tick)
            return log(agent_state, aux, index, tick)

        def empty_rows(agent_state: Any, index: Any) -> tuple[dict, jax.Array]:
            shapes = jax.eval_shape(
                lambda s, i: logged(s, i, jnp.asarray(0))[1], agent_state, index
            )
            return unevaluated(shapes, (rows,)), jnp.asarray(0)

        def log_and_record(
            agent_state: Any, aux: Any, out: Any, index: Any, tick: Any
        ) -> tuple[Any, Any]:
            agent_state, metrics = log(agent_state, aux, index, tick)
            assert metrics is not None  # logging: always the metrics
            rows, count = out
            return agent_state, record(rows, count, metrics)

        train = build_chunked_train(
            init_fn=init_fn,
            tick_fn=iteration,
            log_fn=log_and_record,
            due=due,
            num_updates=num_updates,
            carry_out=empty_rows,
            resume_transform=resume_transform,
            progress=self.progress,
            planned=planned,
            stop=self.stop,
            check=check_replay,
        )

        def train_with_evaluations(
            key: Any, index: Any = None, *args: Any, **kwargs: Any
        ) -> tuple[Any, dict]:
            agent_state, (rows, _) = train(key, index, *args, **kwargs)
            if self.evaluator is None:
                return agent_state, rows
            # The rows hold NaN where the evaluator's scores go, its k
            # evaluations the first k rows, in order; each seed gets its own.
            jax.effects_barrier()  # every evaluation handed over
            rows = dict(rows)
            for name, scores in self.evaluator.wait().items():
                done = scores.shape[1]
                rows[name] = rows[name].at[:done].set(jnp.asarray(scores)[index])
            return agent_state, rows

        return train_with_evaluations

    def off_policy(
        self,
        init: Init,
        update: Update,
        learning_starts: int = 0,
        *,
        uniform_steps: Optional[int] = None,
        recurrent: bool = False,
        expose_rollout: bool = False,
        after_collect: Optional[Callable[[Any, Any], Any]] = None,
        collect_kwargs: Optional[dict] = None,
        eval_kwargs: Optional[dict] = None,
        collect: Optional[Collect] = None,
        n_updates: Optional[Callable[[Any, Any], Any]] = None,
        evaluation: Optional[Evaluation] = None,
        num_ticks: Optional[int] = None,
        keeps_actor_metrics: bool = False,
        pretrain_update: Optional[Update] = None,
        update_every: int = 1,
    ) -> Callable:
        """Train on one environment step per env per iteration (a tick).

        Each tick collects a step (uniform actions before uniform_steps,
        by default learning_starts; 0: the policy's from the first step,
        as TQC's authors act), applies after_collect(agent_state,
        transition) when given, then from learning_starts runs
        update(agent_state, transition) (without a replay, from the step
        collected at learning_starts) on the ticks whose steps collected
        reach a multiple of update_every (reaches_multiple), then
        evaluates the actor (evaluate_and_log).
        expose_rollout keeps the step on agent_state.last_rollout as
        a T = 1 rollout. The budget is budget // n_envs ticks.

        An agent acting, training and evaluating its own way (the module
        docstring) supplies those steps: collect replaces the collection
        and the arguments configuring it; n_updates(tick, agent_state)
        updates (of the absolute, unbatched tick: a train ratio, a burst;
        or of the collected state: the env steps the tick took) replace the
        learning_starts and update_every gate (repeat_update);
        evaluation replaces the actor's evaluation
        (evaluate_every); num_ticks the budget.

        keeps_actor_metrics: the update keeps its actor's last metrics on
        the state (update_steps.run_actor_if), which then gets their slot.
        pretrain_update, by default update, is the update the
        extensions' pretraining runs, before any env step.
        With offline_data it trains offline instead (offline).
        """
        collect_args = self.collect_kwargs(recurrent, **(collect_kwargs or {}))
        if self.offline_data is not None:
            if collect is not None or n_updates is not None or evaluation is not None:
                raise ValueError(
                    "Offline training runs the agent's update on a replay of the"
                    " dataset; an agent collecting its own way has no such loop."
                )
            return self.offline(
                init,
                update,
                collect_args["buffer"],
                recurrent,
                eval_kwargs,
                keeps_actor_metrics,
                pretrain_update,
            )

        def collect_step(agent_state: Any, tick: Any) -> tuple[Any, Any]:
            if collect is not None:
                return collect(agent_state, tick)
            timestep = agent_state.collector_state.timestep
            warmup = learning_starts if uniform_steps is None else uniform_steps
            uniform = should_use_uniform_sampling(timestep, warmup)
            agent_state, transition = collect_experience(
                agent_state, None, uniform=uniform, **collect_args
            )
            if expose_rollout:
                rollout = jax.tree.map(lambda x: x[None], transition)
                agent_state = agent_state.replace(last_rollout=rollout)
            agent_state = self.after_collect(agent_state, transition)
            if after_collect is not None:
                agent_state = after_collect(agent_state, transition)
            return agent_state, transition

        # An update without a replay learns from its step alone, so its gate
        # reads the timestep the step was collected at: it never learns from
        # a warm-up step. A replay's gate reads the steps it holds.
        learns_from_its_step = collect_args.get("buffer") is None

        def iteration(
            agent_state: Any, index: Any, tick: Any, planned: Optional[bool] = None
        ) -> tuple[Any, Any]:
            del index
            collected_at = agent_state.collector_state.timestep
            agent_state, experience = collect_step(agent_state, tick)

            def step(agent_state: Any) -> tuple[Any, Any]:
                return update(agent_state, experience)

            aux = None
            if n_updates is None:
                # The timestep is equal across seeds (the shared counters):
                # the gate stays one branch under the seed vmap, never both.
                n_envs = self.env_args.n_envs
                trains = reaches_multiple(update_every, collected_at, n_envs)
                agent_state, aux = self.maybe_update(
                    agent_state,
                    learning_starts,
                    step,
                    collected_at if learns_from_its_step else None,
                    trains,
                    planned,
                )
            else:
                agent_state = self.repeat_update(
                    agent_state, n_updates(tick, agent_state), step
                )
            return agent_state, aux

        def log(
            agent_state: Any, aux: Any, index: Any, tick: Any
        ) -> tuple[Any, Optional[dict]]:
            if evaluation is not None:
                return self.evaluate_every(agent_state, aux, index, tick, evaluation)
            return self.evaluate_and_log(
                agent_state, aux, index, recurrent, **(eval_kwargs or {})
            )

        if n_updates is None:
            self.warn_if_inside_warmup(learning_starts)
            if self.stop is not None:
                # The first tick whose gate holds: a replay's reads the steps
                # held once the tick collected, one tick before a gate on
                # the steps collected before it.
                ahead = learning_starts - self.start_timestep
                ticks_ahead = -(-ahead // self.env_args.n_envs)
                ticks_ahead -= int(not learns_from_its_step)
                self.stop.updates_from = max(0, ticks_ahead)
        if num_ticks is None:
            self.warn_if_partial(self.env_args.n_envs, "n_envs")
            num_ticks = self.budget // self.env_args.n_envs
        evaluations = None
        if evaluation is not None and evaluation.steps_before is not None:
            evaluations = self.n_evaluations
        elif evaluation is not None:
            evaluations = evaluation.count(num_ticks)
        due = self.logging_ticks(self.env_args.n_envs)
        if evaluation is not None:
            due = evaluation.ticks

        def first_update_metrics(agent_state: Any) -> Any:
            agent_state, experience = collect_step(agent_state, jnp.asarray(0))
            first = self.maybe_update(agent_state, 0, lambda s: update(s, experience))
            return first[1]

        # A tick that can skip its update (reaches_multiple's gate) keeps the
        # last update's metrics for the evaluations between two updates.
        skips = n_updates is None and update_every > self.env_args.n_envs
        planned = None
        if n_updates is None and collect is None:
            # Planned ticks run in place of train's: they sum their own aux
            # in the window of a run logging means.
            planned = self.planned_ticks(
                summed_in_window(iteration) if self.window_means else iteration,
                learning_starts,
                update_every,
                learns_from_its_step,
            )
        return self.train(
            init,
            iteration,
            num_ticks,
            last_rollout=(1, collect_args) if expose_rollout else None,
            evaluations=evaluations,
            log=log,
            due=due,
            update=pretrain_update or update,
            buffer=collect_args.get("buffer"),
            one_update=(
                (lambda state: update(*collect_step(state, jnp.asarray(0)))[0])
                if keeps_actor_metrics
                else None
            ),
            update_metrics=first_update_metrics if skips else None,
            planned=planned,
        )

    def offline(
        self,
        init: Init,
        update: Update,
        buffer: Any,
        recurrent: bool = False,
        eval_kwargs: Optional[dict] = None,
        keeps_actor_metrics: bool = False,
        pretrain_update: Optional[Update] = None,
    ) -> Callable:
        """Train on offline_data alone, with no environment step.

        A fresh run's replay and normalisers start from the dataset's rows
        (seed_replay). Each tick runs update(agent_state, None)
        on that replay, applies post_update and counts the update in the
        collector's timestep: the schedules run over the updates, and the
        evaluations (evaluate_and_log) come every log_frequency
        updates and log the updates done as their timestep. The budget is
        budget updates.
        """
        data = self.offline_data
        assert data is not None
        # The rows the pretraining writes (ExpertPrefill) come after the
        # dataset's: past the replay's capacity its ring would overwrite them.
        n_envs = self.env_args.n_envs
        added = sum(extension.replay_rows(n_envs) for extension in self.extensions)

        def seeded(key: jax.Array) -> Any:
            agent_state = init(key)
            experience = agent_state.collector_state.buffer_state.experience
            replay_envs, rows_per_env = jax.tree.leaves(experience)[0].shape[:2]
            capacity = replay_envs * rows_per_env
            if len(data.reward) + added > capacity:
                raise ValueError(
                    f"The dataset's {len(data.reward)} rows and the {added} the"
                    " extensions write before training outnumber the replay's"
                    f" {capacity}, which would overwrite dataset rows: raise"
                    " buffer_size or write fewer."
                )
            return seed_replay(agent_state, data, self.env_args)

        def iteration(agent_state: Any, index: Any, tick: Any) -> tuple[Any, Any]:
            del index, tick
            agent_state, aux = update(agent_state, None)
            # One (1,)-shaped leaf per metric, as maybe_update hands them.
            aux = jax.tree.map(lambda x: jnp.reshape(x, (1,)), aux)
            agent_state = self.post_update(agent_state)
            collector = agent_state.collector_state
            collector = collector.replace(timestep=collector.timestep + 1)
            return agent_state.replace(collector_state=collector), aux

        def log(
            agent_state: Any, aux: Any, index: Any, tick: Any
        ) -> tuple[Any, Optional[dict]]:
            del tick
            return self.evaluate_and_log(
                agent_state,
                aux,
                index,
                recurrent,
                phase="offline",
                **(eval_kwargs or {}),
            )

        return self.train(
            seeded,
            iteration,
            self.budget,
            log=log,
            due=self.logging_ticks(1),
            update=pretrain_update or update,
            buffer=buffer,
            one_update=(
                (lambda state: update(state, None)[0]) if keeps_actor_metrics else None
            ),
        )

    def forced_reset(
        self, agent_state: Any, n_steps: int, resets_per_eval: int, num_evals: int
    ) -> Any:
        """brax's num_resets_per_eval: every env reset
        (ajax.environments.interaction.force_reset) every
        reset_every updates, resets_per_eval times per evaluation
        after the first of num_evals.

        Playground envs draw a fresh initial state at every episode end by
        default (build_env_from_id(fresh_reset=True)); with fresh_reset=False
        their auto-reset replays the first reset state, and without these
        resets a run sees only n_envs initial conditions.
        """
        # The cadence divides the whole training: the updates of one call
        # over the run, from 0 to its horizon.
        total_n_updates = self.n_rollouts(n_steps, self.total_timesteps)
        num_evals_after_init = max(int(num_evals) - 1, 1)
        reset_every = jnp.maximum(
            1,
            jnp.ceil(total_n_updates / (num_evals_after_init * resets_per_eval)).astype(
                jnp.int32
            ),
        )
        should_reset = (agent_state.n_updates % reset_every == 0) & (
            agent_state.n_updates > 0
        )
        return jax.lax.cond(
            should_reset,
            lambda s: force_reset(s, self.env_args, self.mode, self.expert_policy),
            lambda s: s,
            agent_state,
        )

    def on_policy(
        self,
        init: Init,
        update: RolloutUpdate,
        n_steps: int,
        *,
        recurrent: bool = False,
        expose_rollout: bool = False,
        forced_resets: tuple[int, int] = (0, 1),
        collect_kwargs: Optional[dict] = None,
        eval_kwargs: Optional[dict] = None,
    ) -> Callable:
        """Train on an n_steps rollout per env per iteration.

        Each iteration collects the rollout from the agent state
        agent_state_at_rollout_start (collect_experience with
        collect_kwargs), then runs update(agent_state, rollout,
        agent_state_at_rollout_start), resets every env on brax's
        cadence when forced_resets, (resets_per_eval, num_evals),
        asks for any (forced_reset), and applies post_update;
        expose_rollout keeps the rollout on agent_state.last_rollout.
        The budget is n_rollouts; a budget under one rollout trains one,
        which reaches past the call's end and evaluates there when the
        horizon is further.
        """
        collect = self.collect_kwargs(recurrent, **(collect_kwargs or {}))

        def iteration(
            agent_state_at_rollout_start: Any, index: Any, tick: Any
        ) -> tuple[Any, Any]:
            del index, tick
            agent_state, rollout = jax.lax.scan(
                partial(collect_experience, **collect),
                agent_state_at_rollout_start,
                xs=None,
                length=n_steps,
            )
            if expose_rollout:
                agent_state = agent_state.replace(last_rollout=rollout)
            agent_state, aux = update(
                agent_state, rollout, agent_state_at_rollout_start
            )
            if forced_resets[0] > 0:
                agent_state = self.forced_reset(agent_state, n_steps, *forced_resets)
            return self.post_update(agent_state), aux

        def log(
            agent_state: Any, aux: Any, index: Any, tick: Any
        ) -> tuple[Any, Optional[dict]]:
            del tick
            return self.evaluate_and_log(
                agent_state, aux, index, recurrent, **(eval_kwargs or {})
            )

        n_rollouts = self.n_rollouts(n_steps)
        reach = self.start_timestep + n_rollouts * self.env_args.n_envs * n_steps
        return self.train(
            init,
            iteration,
            n_rollouts,
            last_rollout=(n_steps, collect) if expose_rollout else None,
            evaluations=self.evaluations_until(reach),
            log=log,
            due=self.logging_ticks(self.env_args.n_envs * n_steps),
        )


__all__ = [
    "LOOP_PHASES",
    "Evaluation",
    "TrainLoop",
    "count_in_normalisers",
    "fresh_state",
    "seed_replay",
]
