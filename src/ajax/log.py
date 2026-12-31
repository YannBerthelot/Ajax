import dataclasses
from collections.abc import MutableMapping, Sequence
from typing import TYPE_CHECKING, Any, Callable, Dict, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from flax.serialization import to_state_dict
from jax.tree_util import Partial as partial

from ajax.controller import Controller, make_run_controller
from ajax.environments.interaction import non_finite_env_steps
from ajax.evaluate import (
    EpisodeRecord,
    ValueEstimate,
    evaluate,
    expert_episodes,
    policy_episodes,
)
from ajax.perf_utils import callback_per_member
from ajax.random_keys import derive_key, fold_index, make_tag
from ajax.state import BaseAgentState, EnvironmentConfig
from ajax.types import Replaceable
from ajax.wrappers import NON_FINITE_STEPS_KEY

if TYPE_CHECKING:
    from ajax.async_evaluation import AsyncEvaluator
    from ajax.extensions.base import ExtensionStack


def compose_eval_metrics(
    extensions: "ExtensionStack",
    total_timesteps: int,
    agent_metrics: Optional[Callable[[Any], dict]] = None,
    env_state: Any = None,
) -> Optional[Callable]:
    """(agent_state, rng) -> dict: the agent's family's agent_metrics(agent_state)
    (the replay's expert share), the count of non-finite steps when env_state's
    stack keeps one, and the stack's apply_eval_metrics at the collector's
    timestep, the extra_eval_metrics of evaluate_and_log and
    maybe_eval_and_log; None without any, so that their zero-overhead branch
    stays."""
    counts_non_finite = NON_FINITE_STEPS_KEY in getattr(env_state, "info", {})
    if not extensions and agent_metrics is None and not counts_non_finite:
        return None

    def eval_metrics(agent_state, rng):
        metrics = {} if agent_metrics is None else dict(agent_metrics(agent_state))
        if counts_non_finite:
            metrics["Train/non-finite env steps"] = non_finite_env_steps(
                agent_state.collector_state.env_state
            )
        if extensions:
            metrics.update(
                extensions.apply_eval_metrics(
                    agent_state,
                    agent_state.collector_state.timestep,
                    rng,
                    total_timesteps,
                )
            )
        return metrics

    return eval_metrics


def unevaluated(shapes: Any, rows: tuple[int, ...] = ()) -> Any:
    """Metrics of the structure shapes (a jax.eval_shape result)
    for no evaluation: -1 in the integer leaves (the timestep sentinel), NaN
    in the others; rows axes in front."""
    return jax.tree.map(
        lambda s: jnp.full(
            (*rows, *s.shape),
            -1 if jnp.issubdtype(s.dtype, jnp.integer) else jnp.nan,
            s.dtype,
        ),
        shapes,
    )


def gated_log_callback(log_fn: Callable, flag: Any, metrics: dict, index: Any) -> None:
    """log_fn(metrics, index) in the host, with NumPy arrays, only when
    flag is set: under the seed vmap once per member whose flag is
    set, the members sharing one call to the host
    (ajax.perf_utils.callback_per_member).

    The logging branch runs inside jax.lax.cond(flag, ...). Under vmap
    with a *batched* predicate (anything derived from a state batched across
    seeds) JAX lowers the cond to a select: both branches execute on
    every iteration and an unconditional callback in the log branch
    fires every time. Fresh and resumed runs keep the counters the gate reads
    unbatched (ajax.agents.base.shared_counters); gating inside the
    callback keeps the side effect correct in both lowerings (each member is
    logged on its own flag).
    """

    def gated(flag: Any, metrics: dict, index: Any) -> None:
        if bool(flag):
            log_fn(metrics, index)

    callback_per_member(gated, flag, metrics, index)


def scores_now_or_later(
    scores: Callable[..., dict],
    agent_state: Any,
    key: jax.Array,
    evaluator: Optional["AsyncEvaluator"],
    *also: Any,
) -> dict:
    """The policy's evaluation, the scores function applied to the agent state,
    a key and any extra arguments; with an asynchronous evaluator, its
    structure filled with NaN: the evaluator scores it later (ajax.async_evaluation)."""
    if evaluator is None:
        return scores(agent_state, key, *also)
    return unevaluated(jax.eval_shape(scores, agent_state, key, *also))


def send_logs(
    log_fn: Callable,
    flag: Any,
    metrics: dict,
    index: Any,
    evaluator: Optional["AsyncEvaluator"],
    scores: Callable[..., dict],
    agent_state: Any,
    key: jax.Array,
    *also: Any,
) -> None:
    """Log metrics when flag is set (gated_log_callback);
    with an asynchronous evaluator, hand them over with what scores
    reads (the state, the key and also), to be logged with its scores."""
    if evaluator is None:
        gated_log_callback(log_fn, flag, metrics, index)
    else:
        evaluator.hand_over(flag, scores, agent_state, key, metrics, index, *also)


def evaluation_keys(
    agent_state: Any, progress: Any, phase: str = "online"
) -> tuple[jax.Array, jax.Array]:
    """(eval_key, extra_key): the keys of the policy's evaluation and of
    the extensions' eval_metrics at progress (the env steps
    collected; offline, the updates done, a count online restarts) in
    phase ("online" or "offline"): fresh at each evaluation, whatever
    the log frequency, and apart from training (eval_rng is split apart
    from rng)."""
    phase_key = derive_key(agent_state.eval_rng, f"{phase}_evaluation")
    eval_key, extra_key = jax.random.split(jax.random.fold_in(phase_key, progress))
    return eval_key, extra_key


#: The episodes of one seed number's set in the final evaluation.
FINAL_EPISODES = 50


def final_evaluation_key(task: str, seed_number: int) -> jax.Array:
    """The key of seed number's episode set on task, from those two alone:
    no method, progress, phase or trained state reaches it, so every arm and
    the expert meet the same episodes, and each seed number has its own set.
    Hashed from a root of its own, it is no PRNGKey(s) of the small seeds the
    experts were tuned on."""
    root = jax.random.PRNGKey(make_tag("final_evaluation"))
    return fold_index(jax.random.fold_in(root, make_tag(task)), seed_number)


class FinalEvaluation(NamedTuple):
    """Three tables of ajax.evaluate.EpisodeRecord, each array
    (seeds, episodes), rows in the order of the seed numbers, matched
    episode by episode: the entries TargetGym's seed_scores reads.

    policy: the arm as it deploys, the expert in the loop where it keeps it
    (hybrid arms); a diverged episode costs inf. expert: the expert's alone.
    actor_only: a hybrid arm's actor alone; None where policy already is the
    actor's alone, or the actor cannot act alone (gain mode's actions are the
    expert's gains)."""

    policy: EpisodeRecord
    expert: EpisodeRecord
    actor_only: Optional[EpisodeRecord]


def actor_only(controller: Controller) -> Optional[Controller]:
    """controller with the expert taken off the executed action: no chooser
    hands it a step, no transform adds it. The observation features stay,
    since the actor's input has their columns; those reading the expert keep
    reading it. None where nothing comes off, or the actor's action means
    nothing without the expert (gain mode)."""
    if controller.actuates or not (controller.choosers or controller.transforms):
        return None
    return dataclasses.replace(controller, choosers=(), transforms=())


def final_expert_episodes(
    env: Any,
    env_params: Any,
    expert: Callable,
    task: str,
    seed_numbers: Sequence[int],
    cache: Optional[MutableMapping] = None,
    num_episodes: int = FINAL_EPISODES,
) -> EpisodeRecord:
    """The expert's record on the seed numbers' episode sets, each array
    (seeds, episodes). It runs only the sets cache lacks, keyed (task,
    seed number, num_episodes, env_params): its record is a function of the
    episode set and the params it ran under (a noise level, say), so the arms
    share one rollout. A cache holds one expert per params: pass an expert
    tuned otherwise a cache of its own. The expert speaks env units."""
    cache = {} if cache is None else cache
    entries = [(task, int(n), num_episodes, env_params) for n in seed_numbers]
    missing = [entry for entry in entries if entry not in cache]
    if missing:
        keys = jnp.stack([final_evaluation_key(e[0], e[1]) for e in missing])
        record = jax.vmap(
            lambda key: expert_episodes(env, expert, num_episodes, key, env_params)
        )(keys)
        rows = zip(
            np.asarray(record.cost_per_step), np.asarray(record.trips), strict=False
        )
        cache.update(
            {
                entry: EpisodeRecord(*row)
                for entry, row in zip(missing, rows, strict=False)
            }
        )
    return jax.tree.map(lambda *rows: np.stack(rows), *[cache[e] for e in entries])


def final_evaluation(
    agent: Any,
    agent_state: Any,
    task: str,
    seed_numbers: Sequence[int],
    expert: Callable,
    expert_cache: Optional[MutableMapping] = None,
    num_episodes: int = FINAL_EPISODES,
) -> FinalEvaluation:
    """The study's final evaluation, apart from the in-training one: the
    seeds of agent_state (train's state, or its (state, out); leading seed
    axis) on the episode sets of seed_numbers, one per seed in that order,
    with their expert's on the same keys (final_expert_episodes; shared among
    arms through expert_cache). The policy is the deterministic one the
    agent's evaluation runs (ajax.evaluate.evaluate), of agents without a
    command (UDRL)."""
    if hasattr(agent, "evaluation_command"):
        raise ValueError(
            "final_evaluation evaluates agents without a command, and"
            f" {type(agent).__name__}'s actor reads one: use agent.evaluate."
        )
    if isinstance(agent_state, tuple) and len(agent_state) == 2:
        agent_state = agent_state[0]
    env_args = agent.env_args
    run_controller = make_run_controller(
        env_args, None, agent.make_context(1)[0].extensions
    )
    keys = jnp.stack([final_evaluation_key(task, int(i)) for i in seed_numbers])

    def episodes_with(controller: Controller) -> EpisodeRecord:
        def one_seed(state: Any, key: jax.Array) -> EpisodeRecord:
            return policy_episodes(
                env_args.env,
                state.actor_state,
                num_episodes,
                key,
                env_args.env_params,
                recurrent=agent.network_args.memory is not None,
                norm_info=eval_norm_info(state, env_args.mode),
                expert_policy=agent.expert,
                agent_state=state,
                controller=controller,
            )

        return jax.tree.map(np.asarray, jax.vmap(one_seed)(agent_state, keys))

    alone = actor_only(run_controller)
    return FinalEvaluation(
        episodes_with(run_controller),
        final_expert_episodes(
            env_args.env,
            env_args.env_params,
            expert,
            task,
            seed_numbers,
            expert_cache,
            num_episodes,
        ),
        None if alone is None else episodes_with(alone),
    )


def maybe_eval_and_log(
    agent_state: Any,
    aux: Any,
    index: Any,
    due: Optional[jax.Array],
    *,
    metrics_fn: Callable[[Any, Any], dict],
    evaluate_fn: Callable[[Any, jax.Array], dict],
    extra_eval_metrics: Optional[Callable],
    log: bool,
    log_fn: Callable,
    evaluator: Optional["AsyncEvaluator"] = None,
) -> tuple[Any, Optional[dict]]:
    """Evaluate + log when due, the caller's gate (None: never).

    For agents with their own evaluation
    (ajax.agents.loop.TrainLoop.evaluate_every, whose
    ajax.agents.loop.Evaluation computes due from the scan
    index). due is unbatched even when the agent state is batched across
    seeds (resume, curriculum), so the lax.cond stays a real cond and
    the evaluation only runs on the iterations that log.

    On a logging iteration the metrics are metrics_fn(agent_state, aux)
    (the agent's training metrics, e.g. timestep and losses) updated
    with evaluate_fn(agent_state, eval_key) and, when given,
    extra_eval_metrics(agent_state, extra_key) (evaluation_keys:
    those of the timestep the metrics log); they are sent to log_fn
    through gated_log_callback (or handed with the policy's
    evaluation to evaluator: send_logs) and agent_state.n_logs
    is incremented. Otherwise the same structure is returned filled with NaN
    (-1 for integer leaves) and n_logs is unchanged; always so
    without due. Without logging (log false) the evaluation is not
    even traced (tracing alone rebuilds the evaluation env) and the metrics
    are None.

    Returns (agent_state, metrics).
    """
    if not log:
        return agent_state, None
    enabled = due is not None
    flag = jnp.logical_and(enabled, False if due is None else due)

    def run(agent_state, aux, index):
        metrics = dict(metrics_fn(agent_state, aux))
        eval_key, extra_key = evaluation_keys(agent_state, metrics["timestep"])
        metrics.update(
            scores_now_or_later(evaluate_fn, agent_state, eval_key, evaluator)
        )
        if extra_eval_metrics is not None:
            metrics.update(extra_eval_metrics(agent_state, extra_key))
        send_logs(
            log_fn, flag, metrics, index, evaluator, evaluate_fn, agent_state, eval_key
        )
        return metrics

    def skip(agent_state, aux, index):
        return unevaluated(jax.eval_shape(run, agent_state, aux, index))

    if not enabled:
        return agent_state, skip(agent_state, aux, index)
    metrics = jax.lax.cond(flag, run, skip, agent_state, aux, index)
    agent_state = agent_state.replace(
        n_logs=jax.lax.select(flag, agent_state.n_logs + 1, agent_state.n_logs)
    )
    return agent_state, metrics


@struct.dataclass
class MetricsAccumulator(Replaceable):
    """Sums of the training-step metrics since the last log, and their count.

    The reference logs the mean of each training metric over the updates
    since its previous log (embodied.Agg in the paper-era code's
    embodied/run/train.py:90, written at :114).
    """

    total: dict
    count: jax.Array

    @classmethod
    def zeros(cls, names: Sequence[str]) -> "MetricsAccumulator":
        return cls(
            total={name: jnp.zeros((), jnp.float32) for name in names},
            count=jnp.zeros((), jnp.int32),
        )

    def add(self, metrics: dict) -> "MetricsAccumulator":
        total = {
            name: value + jnp.asarray(metrics[name], jnp.float32)
            for name, value in self.total.items()
        }
        return self.replace(total=total, count=self.count + 1)

    def mean(self) -> dict:
        """The means (NaN before the first update since the last log)."""
        count = self.count.astype(jnp.float32)
        return {
            name: jnp.where(self.count > 0, value / jnp.maximum(count, 1.0), jnp.nan)
            for name, value in self.total.items()
        }

    def reset_where(self, flag: jax.Array) -> "MetricsAccumulator":
        """Zeroed where flag (a log was written), unchanged otherwise."""
        return jax.tree.map(lambda x: jnp.where(flag, jnp.zeros_like(x), x), self)


@struct.dataclass
class MetricsWindow(Replaceable):
    """The sums of an agent's training metrics over the updates since the
    last log, and how many values each sum holds: the window a run logging
    means reads (LoggingConfig.training_metrics). Unlike MetricsAccumulator
    it takes any metrics tree and counts each leaf's values apart, leaving
    out the NaN a tick without an update hands (TrainLoop.maybe_update)."""

    total: Any
    count: Any

    @classmethod
    def zeros(cls, shapes: Any) -> "MetricsWindow":
        """An empty window over metrics of the structure shapes (a
        jax.eval_shape result)."""
        return cls(
            total=jax.tree.map(lambda s: jnp.zeros(s.shape, jnp.float32), shapes),
            count=jax.tree.map(lambda s: jnp.zeros(s.shape, jnp.int32), shapes),
        )

    def add(self, metrics: Any) -> "MetricsWindow":
        def held(value: Any) -> jax.Array:
            # A skipped update's value (unevaluated): NaN, -1 in an integer.
            value = jnp.asarray(value)
            if jnp.issubdtype(value.dtype, jnp.integer):
                return value != -1
            return ~jnp.isnan(value)

        def summed(total: jax.Array, value: Any) -> jax.Array:
            return total + jnp.where(held(value), value, 0).astype(jnp.float32)

        def counted(count: jax.Array, value: Any) -> jax.Array:
            return count + held(value)

        return self.replace(
            total=jax.tree.map(summed, self.total, metrics),
            count=jax.tree.map(counted, self.count, metrics),
        )

    def mean(self) -> Any:
        """Each metric's mean (NaN where the window holds no value of it)."""
        return jax.tree.map(
            lambda total, count: jnp.where(
                count > 0, total / jnp.maximum(count, 1), jnp.nan
            ),
            self.total,
            self.count,
        )

    def reset_where(self, flag: jax.Array) -> "MetricsWindow":
        """Emptied where flag (a log was written), unchanged otherwise."""
        return jax.tree.map(lambda x: jnp.where(flag, jnp.zeros_like(x), x), self)


def eval_norm_info(agent_state: Any, mode: str) -> Optional[Any]:
    """The statistics the training env's normaliser holds now, None without
    one: its reward statistics alone, with which the evaluation reads its
    rewards in the agent's units. The agent normalises observations itself,
    in its collector or its networks, and the evaluation reads those
    statistics there, through the controller or the actor.

    The key is the one NormalizeVecObservation.update_state_* stores
    (ajax/wrappers.py). Looking for another one reads the evaluation's
    rewards in the env's units.
    """
    env_state = agent_state.collector_state.env_state
    if mode == "brax":
        return env_state.info.get("normalization_info")
    return getattr(env_state, "normalization_info", None)


def _metric_value(name: str, value: Any) -> Any:
    """A logged array is one value: shape (), the shape the no-op
    branch fills the skipped logging branch with. A wider array raises (at trace
    time under jit) instead of being cut to its first element."""
    if not isinstance(value, jax.Array):
        return value
    if value.size != 1:
        raise ValueError(
            f"Logged metric {name!r} must hold one value, got shape {value.shape}"
        )
    return value.reshape(())


def flatten_dict(d: Dict[str, Any]) -> Dict[str, Any]:
    """Name each metric key or, one level down, key/subkey."""
    flat = {}
    for key, val in d.items():
        if isinstance(val, dict):
            for subkey, subval in val.items():
                name = f"{key}/{subkey}"
                flat[name] = _metric_value(name, subval)
        else:
            flat[key] = _metric_value(key, val)
    return flat


def aux_metrics(aux: Any) -> Dict[str, Any]:
    """An update's logged metrics: GROUP/METRIC for each field of its
    aux's groups, and its extensions field, the extensions' training
    metrics, by their own names."""
    groups = dict(to_state_dict(aux))
    extensions = groups.pop("extensions", {})
    metrics = flatten_dict(groups)
    metrics.update(
        {name: _metric_value(name, value) for name, value in extensions.items()}
    )
    return metrics


def _make_no_op(logged_episodes, extra_eval_metrics=None, choosers=False):
    """logged_episodes: the episodes whose returns an evaluation logs (0: none)."""

    def no_op(agent_state, aux, *_args):
        fake_metrics_to_log = {
            "timestep": -1,  # must be int
            "Eval/episodic mean reward": jnp.nan,
            "Eval/episodic mean expert reward": jnp.nan,
            "Eval/expert bias": jnp.nan,
            "Eval/episodic entropy": jnp.nan,
            "Eval/mean average reward": jnp.nan,
            "Eval/mean episodic length": jnp.nan,
            "Eval/mean bias": jnp.nan,
            "Train/episodic mean reward": jnp.nan,
        }
        if choosers:
            fake_metrics_to_log["Eval/expert share"] = jnp.nan
        if logged_episodes:
            fake_metrics_to_log["Eval/episode returns"] = jnp.full(
                logged_episodes, jnp.nan
            )
        aux_keys = aux_metrics(aux).keys()
        fake_metrics_to_log.update(dict.fromkeys(aux_keys, jnp.nan))
        if extra_eval_metrics is not None:
            shape_tree = jax.eval_shape(
                extra_eval_metrics, agent_state, jax.random.PRNGKey(0)
            )
            # Not NaN in an integer metric (JSRL's stage): NaN has no
            # integer form, and casting it warns.
            fake_metrics_to_log.update(unevaluated(shape_tree))
        return fake_metrics_to_log

    return no_op


@partial(
    jax.jit,
    static_argnames=[
        "mode",
        "env_args",
        "num_episode_test",
        "recurrent",
        "log",
        "log_fn",
        "log_frequency",
        "total_timesteps",
        "avg_reward_mode",
        "expert_policy",
        "eval_expert_policy",
        "last_fifth_only",
        "extra_eval_metrics",
        "controller",
        "phase",
        "evaluator",
        "command",
        "episode_returns",
    ],
)
def evaluate_and_log(
    agent_state: BaseAgentState,
    aux: Any,
    index: int,
    mode: str,
    env_args: EnvironmentConfig,
    num_episode_test: int,
    recurrent: bool,
    log: bool,
    log_fn: Callable,
    log_frequency: int,
    total_timesteps: int,
    avg_reward_mode: bool = False,
    expert_policy: Optional[Callable] = None,
    eval_expert_policy: Optional[Callable] = None,
    last_fifth_only: bool = False,
    extra_eval_metrics: Optional[Callable] = None,
    controller: Optional[Controller] = None,
    value_estimate: Optional[ValueEstimate] = None,
    phase: str = "online",
    evaluator: Optional["AsyncEvaluator"] = None,
    command: Optional[Any] = None,
    episode_returns: bool = False,
) -> tuple[BaseAgentState, Optional[dict]]:
    """Evaluate and log every log_frequency collected steps (offline runs
    count updates instead, as phase says). With episode_returns, each
    evaluation also logs every test episode's return, Eval/episode returns,
    (num_episode_test,); every other evaluation metric is one number.

    Each evaluation draws its keys from its own timestep (evaluation_keys),
    and passes command on to a command-conditioned actor (see
    ajax.evaluate.evaluate). Returns the agent state and the logged
    metrics; between evaluations the metrics keep the same structure,
    filled with NaN (and -1 for the timestep).

    The counter n_logs counts the log_frequency marks passed, evaluated or
    not: with last_fifth_only, a mark before the last fifth of the run skips
    the evaluation but still advances n_logs, which keeps the cadence on the
    same marks. maybe_eval_and_log differs here, since its n_logs advances
    only on an evaluation.

    An evaluator scores the policy later, on a device of its own (see
    ajax.async_evaluation). Without logging (log false) the evaluation is
    not even traced, because tracing alone rebuilds the evaluation
    environment, and the metrics are None."""
    if not log:
        return agent_state, None
    timestep = agent_state.collector_state.timestep

    log_flag = timestep - (agent_state.n_logs * log_frequency) >= log_frequency
    not_finished_flag = timestep <= total_timesteps if log_frequency else False

    if last_fifth_only:
        close_to_end_flag = timestep >= 0.8 * total_timesteps
    else:
        close_to_end_flag = True

    flag = jnp.logical_and(log_flag, not_finished_flag)
    flag = jnp.logical_and(flag, close_to_end_flag)

    choosers = controller is not None and bool(controller.choosers)

    # The estimate is an argument, not read from the enclosing scope: its
    # numbers are traced here, and an asynchronous evaluator scores in a
    # program of its own.
    def scores(
        agent_state: BaseAgentState,
        eval_key: jax.Array,
        value_estimate: Optional[ValueEstimate],
    ) -> dict:
        evaluation = evaluate(
            env_args.env,
            actor_state=agent_state.actor_state,
            num_episodes=num_episode_test,
            rng=eval_key,
            env_params=env_args.env_params,
            recurrent=recurrent,
            norm_info=eval_norm_info(agent_state, mode),
            avg_reward_mode=avg_reward_mode,
            expert_policy=expert_policy,
            eval_expert_policy=eval_expert_policy,
            agent_state=agent_state,
            controller=controller,
            value_estimate=value_estimate,
            command=command,
            episode_returns=episode_returns,
        )
        outputs = evaluation[0] if episode_returns else evaluation
        scored = {
            "Eval/episodic mean reward": outputs.mean_return.mean(),
            "Eval/episodic mean expert reward": outputs.expert_return.mean(),
            "Eval/expert bias": (
                outputs.mean_return.mean() - outputs.expert_return.mean()
            ),
            "Eval/mean average reward": outputs.average_reward,
            "Eval/mean episodic length": outputs.episode_length,
            # The critic's estimate minus the realised return (evaluate()).
            "Eval/mean bias": outputs.value_bias,
            "Eval/episodic entropy": outputs.entropy,
        }
        if choosers:
            # The share of evaluated steps the choosers handed the expert.
            scored["Eval/expert share"] = outputs.expert_share
        if episode_returns:
            scored["Eval/episode returns"] = evaluation[1]
        return scored

    def run_and_log(agent_state: BaseAgentState, aux: Any, index: int):
        eval_key, extra_key = evaluation_keys(agent_state, timestep, phase)
        metrics_to_log: dict[str, Any] = {"timestep": timestep}
        metrics_to_log.update(
            scores_now_or_later(
                scores, agent_state, eval_key, evaluator, value_estimate
            )
        )
        metrics_to_log["Train/episodic mean reward"] = (
            agent_state.collector_state.episodic_mean_return
        )
        metrics_to_log.update(aux_metrics(aux))

        if extra_eval_metrics is not None:
            extras = extra_eval_metrics(agent_state, extra_key)
            metrics_to_log.update(extras)

        send_logs(
            log_fn,
            flag,
            metrics_to_log,
            index,
            evaluator,
            scores,
            agent_state,
            eval_key,
            value_estimate,
        )

        return metrics_to_log

    no_op_branch = _make_no_op(
        num_episode_test if episode_returns else 0, extra_eval_metrics, choosers
    )
    metrics_to_log = jax.lax.cond(
        flag, run_and_log, no_op_branch, agent_state, aux, index
    )

    agent_state = agent_state.replace(
        n_logs=jax.lax.select(log_flag, agent_state.n_logs + 1, agent_state.n_logs)
    )

    return agent_state, metrics_to_log
