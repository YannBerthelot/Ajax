"""The shared training loop (``ajax.agents.loop``): its steps on a stand-in
state (the update gate before ``learning_starts``, the extensions'
``post_update`` key, one gradient step, an agent's own update schedule and
evaluation), and on a tiny APO run the evaluations ``train`` returns with a
logging config. The agents' smoke and resume tests and the probes run the
loop end to end."""

import dataclasses
import functools
import logging
import warnings
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest import mock

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct
from flax.training.train_state import TrainState

from ajax.agents import loop as loop_module
from ajax.agents.APO.APO import APO
from ajax.agents.loop import TrainLoop
from ajax.agents.SAC.SAC import SAC
from ajax.agents.UDRL.UDRL import UDRL
from ajax.agents.update_steps import (
    REPLAY_ACTOR_KEYS,
    actor_step,
    adjust_value_targets,
    compute_extensions_critic_loss,
    compute_gradients,
    critic_step,
    gradient_step,
    policy_step,
    run_actor_if,
    run_if,
)
from ajax.buffers import dataset
from ajax.checkpoint import restore_into, save_checkpoint
from ajax.evaluate import evaluate
from ajax.extensions.base import Extension, ExtensionStack, merge_metrics
from ajax.log import evaluation_keys
from ajax.logging import LoggingConfig, TensorBoardBackend
from ajax.state import Transition
from ajax.types import Replaceable
from tests.agents.extension_stubs import CounterExt


@struct.dataclass
class AgentStateStub:
    """The agent state's fields the critic and policy steps read,
    replaceable as a real agent state is (each step returns it with its
    network stepped)."""

    collector_state: Any
    critic_state: Any
    actor_state: Any
    ext_state: tuple


@struct.dataclass
class Collector:
    timestep: jax.Array


@struct.dataclass
class State(Replaceable):
    rng: jax.Array
    collector_state: Collector
    value: jax.Array
    ext_state: tuple = ()
    last_update_metrics: Any = None


@struct.dataclass
class Metrics:
    loss: jax.Array


def _loop(*extensions: Extension) -> TrainLoop:
    return TrainLoop(
        env_args=None,  # type: ignore[arg-type]
        total_timesteps=100,
        num_episode_test=1,
        extensions=ExtensionStack(extensions),
        log=False,
        log_fn=print,
        log_frequency=None,
    )


def _state(timestep: int, ext_state: tuple = ()) -> State:
    return State(
        rng=jax.random.PRNGKey(0),
        collector_state=Collector(jnp.asarray(timestep)),
        value=jnp.asarray(1.0),
        ext_state=ext_state,
    )


def _update(state: State) -> tuple[State, Metrics]:
    return state.replace(value=state.value + 1.0), Metrics(loss=state.value)


def test_no_update_before_learning_starts() -> None:
    """Before ``learning_starts`` the state is untouched and every metric
    is a (1,) NaN; from it the update runs, its metrics reshaped to (1,).
    The steps collected count every env's, not the collector's iterations.
    A given timestep (the step's own, for an update without a replay)
    replaces the steps collected."""
    two_envs = SimpleNamespace(n_envs=2)
    loop = dataclasses.replace(_loop(), env_args=two_envs)  # type: ignore[arg-type]
    early, metrics = loop.maybe_update(_state(9), 10, _update)
    assert float(early.value) == 1.0 and metrics.loss.shape == (1,)
    assert np.isnan(metrics.loss).all()
    ready, metrics = loop.maybe_update(_state(10), 10, _update)
    assert float(ready.value) == 2.0
    np.testing.assert_array_equal(metrics.loss, [1.0])
    collected_at = jnp.asarray(8)
    early, _ = loop.maybe_update(_state(10), 10, _update, collected_at)
    assert float(early.value) == 1.0


@pytest.mark.parametrize(
    "uniform_steps, uniform", [(None, [True, True, False]), (0, [False] * 3)]
)
def test_the_collector_acts_uniformly_until_uniform_steps(uniform_steps, uniform):
    """Before ``learning_starts`` the collector acts uniformly, unless
    ``uniform_steps`` sets another warm-up (0: the policy acts from the
    first step, as TQC's authors' does)."""
    seen = []

    def collect(agent_state, _, uniform, **kwargs):
        seen.append(bool(uniform))
        tick = agent_state.collector_state.timestep + 1
        return agent_state.replace(collector_state=Collector(tick)), None

    loop = dataclasses.replace(
        _loop(), env_args=SimpleNamespace(mode="gymnax", n_envs=1)
    )
    built = {}

    def train(self, init, iteration, *args, **kwargs):
        built["iteration"] = iteration

    with (
        mock.patch.object(loop_module, "collect_experience", collect),
        mock.patch.object(TrainLoop, "train", train),
        mock.patch.object(
            TrainLoop, "evaluate_and_log", lambda self, s, *a, **k: (s, None)
        ),
    ):
        loop.off_policy(None, lambda s, _: _update(s), 2, uniform_steps=uniform_steps)
        state = _state(0)
        for tick in range(3):
            state, _ = built["iteration"](state, 0, tick)
    assert seen == uniform


@pytest.mark.parametrize(
    "n_envs, updated_at", [(1, [4, 8, 12]), (3, [6, 9, 12]), (6, [6, 12])]
)
def test_an_update_comes_when_the_steps_collected_reach_a_multiple(n_envs, updated_at):
    """With update_every 4 (a replay agent's train_frequency), a tick updates
    when the env steps it collects reach a multiple of 4, as log_frequency's
    gate opens: 3 envs reach 4 at 6, 8 at 9, 12 at 12; 6 envs reach one every
    tick. Counting ticks rather than steps, or missing a multiple passed
    inside a tick, updates elsewhere."""

    def collect(agent_state, _, uniform, **kwargs):
        steps = agent_state.collector_state.timestep + n_envs
        return agent_state.replace(collector_state=Collector(steps)), None

    loop = dataclasses.replace(
        _loop(), env_args=SimpleNamespace(mode="gymnax", n_envs=n_envs)
    )
    built = {}

    def train(self, init, iteration, *args, **kwargs):
        built["iteration"] = iteration

    with (
        mock.patch.object(loop_module, "collect_experience", collect),
        mock.patch.object(TrainLoop, "train", train),
    ):
        loop.off_policy(None, lambda s, _: _update(s), 0, update_every=4)
        state, seen = _state(0), []
        for tick in range(12 // n_envs):
            before = float(state.value)
            state, _ = built["iteration"](state, 0, tick)
            if float(state.value) > before:
                seen.append(int(state.collector_state.timestep))
    assert seen == updated_at


@pytest.mark.parametrize(
    "n_envs, starts, replay, updated_at",
    # update_every 4, as above: the steps after each tick reach a multiple of
    # 4 at 4, 8, 12 (one env), 6, 9, 12 (three), 6, 12 (six). A replay's gate
    # reads the steps after the tick, so learning_starts at an update's step
    # keeps it; an update learning from its own step reads those before it
    # (7, 3 and 0 at those steps), so the same learning_starts drops it.
    [
        (1, 8, True, [8, 12]),
        (3, 6, True, [6, 9, 12]),
        (6, 6, True, [6, 12]),
        (1, 8, False, [12]),
        (3, 6, False, [9, 12]),
        (6, 6, False, [12]),
    ],
)
@pytest.mark.parametrize("unroll", [False, True])
def test_planned_ticks_update_where_the_gate_would(
    n_envs: int, starts: int, replay: bool, updated_at: list[int], unroll: bool
) -> None:
    """The plan off_policy hands its train (planned_ticks), run on its
    layout of the call's ticks: the updates the gate's rule makes, with no
    gate traced. One env makes groups of 4 ticks, 3 and 6 envs runs of
    updating ticks. The bugs: an update a tick early or late, the plan
    counting a replay's steps before the tick's collection."""

    def collect(agent_state, _, uniform, **kwargs):
        steps = agent_state.collector_state.timestep + n_envs
        return agent_state.replace(collector_state=Collector(steps)), None

    gymnax_envs = SimpleNamespace(mode="gymnax", n_envs=n_envs)
    loop = dataclasses.replace(_loop(), env_args=gymnax_envs, unroll_ticks=unroll)  # type: ignore[arg-type]
    built = {}

    def train(self, init, iteration, num_ticks, *args, planned=None, **kwargs):
        built["planned"] = planned

    def updated(state: State) -> tuple[State, Metrics]:
        # Marks the steps collected when it updates.
        (marks,) = state.ext_state
        steps = state.collector_state.timestep
        state = state.replace(ext_state=(marks.at[steps].set(True),))
        return _update(state)

    with (
        mock.patch.object(loop_module, "collect_experience", collect),
        mock.patch.object(TrainLoop, "train", train),
    ):
        loop.off_policy(
            None,  # type: ignore[arg-type]
            lambda s, _: updated(s),
            starts,
            update_every=4,
            collect_kwargs={"buffer": object()} if replay else None,
        )
        planned = built["planned"]
        layout = planned.layout(0, 12 // n_envs)
        state, _ = jax.jit(
            lambda s: planned.run(s, 0, jnp.asarray(0), layout, keep_aux=False)
        )(_state(0, ext_state=(jnp.zeros(13, bool),)))
    np.testing.assert_array_equal(np.flatnonzero(state.ext_state[0]), updated_at)
    assert float(state.value) == 1.0 + len(updated_at)


def test_post_update_leaves_the_updates_key() -> None:
    """No extension: the state as it was. One: folded once, on a key derived
    from the state's, which stays as it was."""
    state = _state(0)
    assert _loop().post_update(state) is state
    counted = _loop(CounterExt()).post_update(_state(0, (jnp.asarray(0),)))
    assert int(counted.ext_state[0]) == 1
    np.testing.assert_array_equal(counted.rng, state.rng)


def test_a_resumed_call_trains_its_budget_toward_the_run_horizon() -> None:
    """A call from timestep 80 to the run's horizon 144 trains 64 steps,
    folds its extensions over the whole run, and has a row for each log
    point of the run past 80 (90 to 140)."""
    seen = []

    @dataclass(frozen=True)
    class Total(Extension):
        name: str = "total"

        def post_update(self, agent_state, ext_state, context):
            seen.append(context.total_steps)
            return agent_state, ext_state

    resumed = dataclasses.replace(
        _loop(Total()),
        total_timesteps=144,
        start_timestep=80,
        log=True,
        log_frequency=10,
    )
    assert (resumed.budget, resumed.n_evaluations) == (64, 6)
    resumed.post_update(_state(100, (jnp.asarray(0),)))
    assert seen == [144]


def test_a_call_told_a_later_horizon_trains_to_its_own_end() -> None:
    """A first call to 64 of a run to 100 trains 64 steps (2 whole rollouts
    of 32), folds its extensions over the whole run and has a row for each
    log point up to where it reaches, never past the horizon."""
    seen = []

    @dataclass(frozen=True)
    class Total(Extension):
        name: str = "total"

        def post_update(self, agent_state, ext_state, context):
            seen.append(context.total_steps)
            return agent_state, ext_state

    first = dataclasses.replace(
        _loop(Total()),
        env_args=SimpleNamespace(n_envs=4),  # type: ignore[arg-type]
        end_timestep=64,
        log=True,
        log_frequency=10,
    )
    assert (first.budget, first.n_evaluations, first.n_rollouts(8)) == (64, 6, 2)
    assert (first.evaluations_until(96), first.evaluations_until(160)) == (9, 10)
    first.post_update(_state(10, (jnp.asarray(0),)))
    assert seen == [100]


def test_the_post_update_runs_after_the_update() -> None:
    """Inside the gate, the extensions see the updated state."""

    @dataclass(frozen=True)
    class Record(Extension):
        name: str = "record"

        def post_update(self, agent_state, ext_state, context):
            return agent_state, agent_state.value  # the value it saw

    state = _state(5, (jnp.asarray(0.0),))
    out, _ = _loop(Record()).maybe_update(state, 0, _update)
    assert float(out.ext_state[0]) == 2.0


def test_on_policy_runs_the_whole_rollouts_of_its_budget_and_at_least_one() -> None:
    """As purejaxrl, ppo2, CleanRL and purejaxql: 100 steps hold 3 whole
    rollouts of 4 envs x 8 steps (96), and 5 of 4 x 5 (exactly); a budget
    under one rollout (4 x 32 = 128) trains one, as UDRL and APG do."""
    loop = dataclasses.replace(_loop(), env_args=SimpleNamespace(n_envs=4))  # type: ignore[arg-type]
    with pytest.warns(UserWarning, match="not a multiple"):
        assert loop.n_rollouts(8) == 3
    with pytest.warns(UserWarning, match="not a multiple"):
        assert loop.n_rollouts(32) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert loop.n_rollouts(5) == 5


def test_a_budget_off_whole_iterations_warns() -> None:
    """A budget that is not a whole number of iterations warns, naming the
    iteration: the run stops at a multiple of it, so an evaluation due at
    the horizon never happens. A whole number stays quiet."""
    loop = dataclasses.replace(_loop(), env_args=SimpleNamespace(n_envs=4))  # type: ignore[arg-type]
    with pytest.warns(
        UserWarning, match=r"not a multiple of the 32 env steps.*n_envs x n_steps"
    ):
        loop.n_rollouts(8)
    with pytest.warns(
        UserWarning, match=r"of the 3 env steps of one iteration \(n_envs\)"
    ):
        loop.warn_if_partial(3, "n_envs")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loop.n_rollouts(5)
        loop.warn_if_partial(4, "n_envs")


def test_a_split_call_warns_at_its_own_end_and_a_run_count_stays_quiet() -> None:
    """A call to 60 of a run to 100, not whole rollouts of 32, warns about
    timestep 60, its own end. Counting the whole run's rollouts (PPO's
    forced-reset cadence) does not warn: that count is not the call's
    budget."""
    first = dataclasses.replace(
        _loop(),
        env_args=SimpleNamespace(n_envs=4),  # type: ignore[arg-type]
        end_timestep=60,
    )
    with pytest.warns(UserWarning, match=r"evaluation due at timestep 60 "):
        assert first.n_rollouts(8) == 1  # 32 of its 60 steps
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert first.n_rollouts(8, 100) == 3  # 96 of the run's 100


def test_gradient_step_applies_the_loss_gradient() -> None:
    params = {"w": jnp.asarray(3.0)}
    train_state = TrainState.create(apply_fn=None, params=params, tx=optax.sgd(0.5))

    def loss_fn(p):
        return p["w"] ** 2, {"w": p["w"]}

    stepped, aux, grad_norm = gradient_step(train_state, loss_fn)
    assert float(stepped.params["w"]) == 3.0 - 0.5 * 6.0
    assert float(aux["w"]) == 3.0 and int(stepped.step) == 1
    assert float(grad_norm) == 6.0


def test_gradient_step_reports_the_norm_before_the_clip() -> None:
    """The norm is the raw gradients': an optimiser that clips them to 1
    steps by 1, and the reported norm stays 6."""
    params = {"w": jnp.asarray(3.0), "v": jnp.asarray(0.0)}
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.sgd(1.0))
    train_state = TrainState.create(apply_fn=None, params=params, tx=tx)

    def loss_fn(p):
        return p["w"] ** 2 + 0.0 * p["v"], None

    stepped, _, grad_norm = gradient_step(train_state, loss_fn)
    assert float(stepped.params["w"]) == 2.0 and float(grad_norm) == 6.0


def test_compute_gradients_returns_the_gradients_and_the_aux() -> None:
    """For one network's parameters, and for a tuple of two networks' (APO's
    summed loss), the gradients having the parameters' structure."""
    grads, aux = compute_gradients(
        lambda params: (params["w"] ** 2, {"w": params["w"]}), {"w": jnp.asarray(3.0)}
    )
    assert float(grads["w"]) == 6.0 and float(aux["w"]) == 3.0

    def summed_loss(params: tuple) -> tuple:
        actor_params, critic_params = params
        return actor_params["w"] ** 2 + 3.0 * critic_params["v"], critic_params["v"]

    both = ({"w": jnp.asarray(2.0)}, {"v": jnp.asarray(5.0)})
    (actor_grads, critic_grads), aux = compute_gradients(summed_loss, both)
    assert float(actor_grads["w"]) == 4.0 and float(critic_grads["v"]) == 3.0
    assert float(aux) == 5.0


# --- Where a replayed target stops bootstrapping ------------------------------
# Rows: running, truncated, terminated, both.
_ENDS = Transition(
    obs=jnp.zeros((4, 1)),
    action=jnp.zeros((4, 1)),
    reward=jnp.zeros((4, 1)),
    terminated=jnp.array([[0.0], [0.0], [1.0], [1.0]]),
    truncated=jnp.array([[0.0], [1.0], [0.0], [1.0]]),
    next_obs=jnp.zeros((4, 1)),
)


@dataclass(frozen=True)
class AddDones(Extension):
    name: str = "add_dones"

    def on_target(self, agent_state, ext_state, batch, target, context):
        return target + batch["dones"]


def test_the_extensions_see_the_cuts_the_target_used() -> None:
    """critic_step hands the extensions the agent's own cuts (here the
    terminations alone), not terminated OR truncated."""
    params = {"w": jnp.zeros(())}
    critic = TrainState.create(apply_fn=None, params=params, tx=optax.sgd(1.0))
    state = AgentStateStub(
        collector_state=Collector(jnp.asarray(0)),
        critic_state=critic,
        actor_state=None,
        ext_state=((),),
    )

    def value_loss(params, target_q):
        return jnp.mean((params["w"] - target_q) ** 2), target_q

    _, seen, grad_norm, _ = critic_step(
        state,
        _ENDS,
        jnp.zeros((4, 1)),
        value_loss,
        ExtensionStack((AddDones(),)),
        jax.random.PRNGKey(0),
        100,
        rewards=_ENDS.reward,
        dones=_ENDS.terminated,
        gamma=0.9,
        reward_scale=1.0,
    )
    np.testing.assert_array_equal(seen[:, 0], [0, 0, 1, 1])
    # d/dw mean((w - target)^2) at w = 0 on the target [0, 0, 1, 1]: -1.
    assert float(grad_norm) == 1.0


@dataclass(frozen=True)
class PullTerm(Extension):
    """Adds ``w * mean(targets)`` to the critic loss and logs the targets."""

    name: str = "pull"

    def critic_loss(self, agent_state, ext_state, batch, context):
        mean = batch["targets"].mean()
        return batch["critic_params"]["w"] * mean, {"targets": mean}


def test_the_critic_steps_halves_compose_to_the_step() -> None:
    """An agent whose target comes out of its own loss (CrossQ) folds the
    extensions with critic_step's two halves inside it: the same step, the
    same metrics as critic_step's."""
    critic = TrainState.create(
        apply_fn=None, params={"w": jnp.asarray(0.5)}, tx=optax.sgd(1.0)
    )
    state = AgentStateStub(
        collector_state=Collector(jnp.asarray(0)),
        critic_state=critic,
        actor_state=None,
        ext_state=((), ()),
    )
    stack = ExtensionStack((AddDones(), PullTerm()))
    key = jax.random.PRNGKey(0)
    target_args = {
        "rewards": _ENDS.reward,
        "dones": _ENDS.terminated,
        "gamma": 0.9,
        "reward_scale": 1.0,
    }

    def value_loss(params, target_q):
        return jnp.mean((params["w"] - target_q) ** 2), target_q

    stepped, _, _, metrics = critic_step(
        state, _ENDS, jnp.ones((4, 1)), value_loss, stack, key, 100, **target_args
    )

    def loss_fn(params):
        target_q, target_metrics, _ = adjust_value_targets(
            stack, state, _ENDS, jnp.ones((4, 1)), key, 100, **target_args
        )
        loss, _ = value_loss(params, target_q)
        extra, loss_metrics = compute_extensions_critic_loss(
            stack, state, _ENDS, params, target_q, key, 100
        )
        return loss + extra, merge_metrics(target_metrics, loss_metrics)

    composed, own_metrics, _ = gradient_step(critic, loss_fn)
    assert float(composed.params["w"]) == float(stepped.critic_state.params["w"])
    assert jax.tree.map(float, own_metrics) == jax.tree.map(float, metrics)


@dataclass(frozen=True)
class SquareTerm(Extension):
    """Adds ``w ** 2`` to the actor loss and logs the agent's loss."""

    name: str = "square"
    seen: dict = dataclasses.field(default_factory=dict, hash=False, compare=False)

    def actor_loss(self, agent_state, ext_state, batch, context):
        self.seen.update(dict.fromkeys(batch))
        return batch["actor_params"]["w"] ** 2, {"agent_loss": batch["agent_loss"]}


def _actor_step_arguments(term: Extension) -> tuple:
    """policy_step's arguments: an actor at w = 3 under SGD at 0.5, the loss
    2w with aux 1 and mean action w + 1, and term the one extension."""
    actor = TrainState.create(
        apply_fn=None, params={"w": jnp.asarray(3.0)}, tx=optax.sgd(0.5)
    )
    state = AgentStateStub(
        collector_state=Collector(jnp.asarray(0)),
        critic_state=None,
        actor_state=actor,
        ext_state=((),),
    )
    zeros = jnp.zeros((1, 1))

    def policy_loss(params):
        return 2.0 * params["w"], jnp.asarray(1.0), params["w"] + 1.0

    batch = Transition(zeros, zeros, zeros, zeros, zeros, zeros)
    return (
        state,
        policy_loss,
        ExtensionStack((term,)),
        jax.random.PRNGKey(0),
        100,
        batch,
    )


def test_policy_step_steps_down_the_loss_plus_the_extensions_terms() -> None:
    """The extensions see the rows' entries and the critics the agent passes
    with the differentiated parameters, the mean action and the agent's
    loss; the actor steps down the sum: d/dw (2w + w^2) at w = 3 is 8, and
    the agent state comes back holding it, as critic_step's does."""
    term = SquareTerm()

    stepped, aux, grad_norm, metrics = policy_step(*_actor_step_arguments(term))

    assert float(stepped.actor_state.params["w"]) == 3.0 - 0.5 * 8.0
    assert float(grad_norm) == 8.0
    assert float(aux) == 1.0 and float(jax.tree.leaves(metrics)[0]) == 6.0
    assert set(term.seen) == set(REPLAY_ACTOR_KEYS)


def test_actor_step_still_returns_the_actor_state_for_older_agents() -> None:
    """Agents written before policy_step (downstream ones) unpack the
    stepped actor state from actor_step: until it goes, it returns that,
    with a FutureWarning naming its replacement."""
    with pytest.warns(FutureWarning, match="policy_step"):
        stepped, _, _, _ = actor_step(*_actor_step_arguments(SquareTerm()))

    assert float(stepped.params["w"]) == 3.0 - 0.5 * 8.0


def test_run_if_runs_the_update_only_where_the_condition_holds() -> None:
    def double(x):
        return x * 2

    assert float(run_if(jnp.asarray(True), double, jnp.asarray(3.0))) == 6.0
    assert float(run_if(jnp.asarray(False), double, jnp.asarray(3.0))) == 3.0


def test_run_if_fills_a_skipped_updates_metrics() -> None:
    """Skipped, the metrics keep the update's structure: NaN, and -1 in integer
    leaves."""

    def step(x):
        return x + 1.0, {"loss": x * 2, "count": jnp.asarray(1)}

    x, metrics = run_if(jnp.asarray(True), step, jnp.asarray(3.0))
    assert float(x) == 4.0 and float(metrics["loss"]) == 6.0
    x, metrics = run_if(jnp.asarray(False), step, jnp.asarray(3.0))
    assert float(x) == 3.0 and np.isnan(metrics["loss"])
    assert int(metrics["count"]) == -1


@struct.dataclass
class ActorState(Replaceable):
    value: jax.Array
    last_actor_metrics: Any = None


def test_a_skipped_actor_step_logs_the_last_step_that_ran() -> None:
    """run_actor_if: NaN before the actor's first step, then each skipped
    update logs the last real step's metrics, which the state keeps; with
    no gate (the Python True) the step runs and nothing is kept."""
    state, logged = ActorState(value=jnp.asarray(1.0)), []
    for due in (False, True, False, True):
        state, metrics = run_actor_if(jnp.asarray(due), _update, state)
        logged.append(float(metrics.loss))
    assert np.isnan(logged[0]) and logged[1:] == [1.0, 1.0, 2.0]
    assert float(state.value) == 3.0 and float(state.last_actor_metrics.loss) == 2.0
    ungated, metrics = run_actor_if(True, _update, ActorState(value=jnp.asarray(1.0)))
    assert ungated.last_actor_metrics is None and float(metrics.loss) == 1.0


# --- Evaluations without a logging backend -----------------------------------
def _config(log_frequency: int = 10, backends: tuple = ()) -> LoggingConfig:
    return LoggingConfig(log_frequency=log_frequency, backends=backends)


def test_the_logging_worker_starts_only_for_a_backend() -> None:
    with mock.patch.object(loop_module, "start_async_logging") as start:
        TrainLoop.create(None, 64, 1)  # type: ignore[arg-type]
        TrainLoop.create(None, 64, 1, logging_config=_config())  # type: ignore[arg-type]
        start.assert_not_called()
        tensorboard = _config(backends=(TensorBoardBackend(),))
        TrainLoop.create(None, 64, 1, logging_config=tensorboard)  # type: ignore[arg-type]
        start.assert_called_once()


@dataclass(frozen=True)
class Counted(CounterExt):
    """``CounterExt`` reporting its (integer) count at every evaluation."""

    def eval_metrics(self, agent_state, ext_state, rng, context):
        return {"count": ext_state}


SEEDS = [0, 1]
# 16 steps an iteration, the 4 evaluations at 16, 32, 48 and 64 of 6 rows
# (64 // 10): the gate lags the 10-step frequency.
BUDGET, ROWS = 64, 6


def _apo() -> APO:
    net = ("8", "tanh")
    return APO(
        "Pendulum-v1",
        n_envs=2,
        n_steps=8,
        num_minibatches=1,
        n_epochs=1,
        actor_architecture=net,
        critic_architecture=net,
        extensions=(Counted(),),
    )


@functools.cache
def _logged_run() -> tuple[Any, dict, list]:
    """A logged run without a backend: its state, the evaluations ``train``
    returns and the (seed index, metrics) the logger receives."""
    events: list = []

    def capture(metrics: dict, index: Any, **_: Any) -> None:
        events.append((int(index), {k: np.asarray(v) for k, v in metrics.items()}))

    with mock.patch.object(loop_module, "vmap_log", capture):
        state, rows = _apo().train(
            seed=SEEDS, n_timesteps=BUDGET, num_episode_test=1, logging_config=_config()
        )
        jax.effects_barrier()
    return state, rows, events


def test_train_returns_the_evaluations_the_logger_receives() -> None:
    """Every key logged, one row per evaluation in order, then the -1 / NaN
    sentinel up to the most one call can make."""
    _, rows, events = _logged_run()
    assert set(rows) == set(events[0][1]) and "count" in rows
    assert all(np.shape(v) == (len(SEEDS), ROWS) for v in rows.values())
    for seed in range(len(SEEDS)):
        logged = [m for i, m in events if i == seed]
        assert [int(m["timestep"]) for m in logged] == [16, 32, 48, 64]
        for row, metrics in enumerate(logged):
            for key, value in metrics.items():
                np.testing.assert_array_equal(rows[key][seed, row], value, key)
        for key, value in rows.items():
            empty = -1 if np.issubdtype(value.dtype, np.integer) else np.nan
            np.testing.assert_array_equal(value[seed, len(logged) :], empty, key)


def test_an_uneven_log_frequency_evaluates_at_the_first_step_past_each_multiple() -> (
    None
):
    """16-step iterations evaluated every 24 steps evaluate at 32 (the
    first step at or past 24) and 48, in chunks of two ticks then one.
    Catches chunks of a fixed ceil(24 / 16) = 2 ticks, which miss the tick
    the gate opens on and evaluate at 32 and 64."""
    _, rows = _apo().train(
        seed=SEEDS,
        n_timesteps=BUDGET,
        num_episode_test=1,
        logging_config=_config(log_frequency=24),
    )
    np.testing.assert_array_equal(rows["timestep"], [[32, 48]] * len(SEEDS))


def test_a_logged_run_resumes_from_its_checkpoint(tmp_path: Any) -> None:
    """A checkpoint of ``train``'s whole result restores into an unlogged
    run's skeleton, and the resumed run returns its own evaluations."""
    state, rows, _ = _logged_run()
    path = str(tmp_path / "checkpoint.pkl")
    save_checkpoint((state, rows), path)
    agent = _apo()
    skeleton = agent.train(
        seed=SEEDS, n_timesteps=1, num_episode_test=1, logging_config=None
    )
    assert skeleton[1] is None
    # Logged, a call too short to evaluate returns no rows.
    _, no_rows = agent.train(seed=SEEDS, n_timesteps=1, logging_config=_config())
    assert no_rows["timestep"].shape == (len(SEEDS), 0)
    resumed, resumed_rows = agent.train(
        seed=SEEDS,
        n_timesteps=BUDGET,
        num_episode_test=1,
        logging_config=_config(),
        initial_state=restore_into(skeleton, path),
    )
    save_checkpoint((resumed, resumed_rows), path)
    # The run continues from 64 to its horizon 64 + 64, evaluating after
    # each 16-step rollout, in rows 128 // 10 - 64 // 10.
    np.testing.assert_array_equal(resumed.collector_state.timestep, 2 * 64)
    logged = [80, 96, 112, 128, -1, -1]
    np.testing.assert_array_equal(resumed_rows["timestep"], [logged] * len(SEEDS))


def test_a_run_split_in_whole_rollouts_ends_where_one_call_ends() -> None:
    """Calls passing the run's total_timesteps follow one call (train's
    contract): two calls of 32 steps end at 64 after 4 updates of 16 steps,
    as one call of 64 does."""
    agent = _apo()
    one, _ = agent.train(seed=SEEDS, n_timesteps=64, logging_config=None)
    first, _ = agent.train(
        seed=SEEDS, n_timesteps=32, total_timesteps=64, logging_config=None
    )
    split, _ = agent.train(
        seed=SEEDS,
        n_timesteps=32,
        initial_state=first,
        total_timesteps=64,
        logging_config=None,
    )
    for state in (one, split):
        np.testing.assert_array_equal(state.collector_state.timestep, 64)
        np.testing.assert_array_equal(state.n_updates, 4)


def test_a_budget_under_one_rollout_trains_one_and_evaluates_at_its_end() -> None:
    """Told the run ends at 144, a call of 8 steps trains one 16-step
    rollout and evaluates at its end, 16 (a 16-step frequency), as the
    run's one call would, and returns a row for it."""
    with pytest.warns(UserWarning, match="not a multiple"):
        _, rows = _apo().train(
            seed=SEEDS,
            n_timesteps=8,
            num_episode_test=1,
            logging_config=_config(log_frequency=16),
            total_timesteps=144,
        )
    np.testing.assert_array_equal(rows["timestep"], [[16]] * len(SEEDS))


class _HalfTorque:
    """A stateful expert (SAC's convention)."""

    def init_state(self, n_envs: int) -> jax.Array:
        return jnp.zeros((n_envs, 1))

    def __call__(self, state: jax.Array, obs: jax.Array) -> tuple:
        return jnp.clip(-0.5 * obs[..., :1], -1.0, 1.0), state


def _expert_rows(normalize_observations: bool) -> tuple[Any, Any, Any, Any]:
    agent = SAC(
        "Pendulum-v1",
        n_envs=2,
        actor_architecture=("8", "relu"),
        critic_architecture=("8", "relu"),
        learning_starts=16,
        batch_size=8,
        expert_policy=_HalfTorque(),
        normalize_observations=normalize_observations,
    )
    state, rows = agent.train(
        seed=SEEDS, n_timesteps=BUDGET, num_episode_test=2, logging_config=_config()
    )
    expert_returns = np.asarray(rows["Eval/episodic mean expert reward"])
    return agent, state, expert_returns, np.asarray(rows["timestep"])


@pytest.mark.parametrize("normalize", [False, True], ids=["raw", "normalised"])
def test_each_evaluation_reports_the_experts_return_on_its_episodes(
    normalize: bool,
) -> None:
    """Every evaluation reports the return the expert's rollout in
    ``evaluate`` earns on the agent's episodes (its key), an observation
    normaliser or not (the expert acts on the environment's own
    observations)."""
    agent, state, rows, timesteps = _expert_rows(normalize_observations=normalize)
    for seed in range(len(SEEDS)):
        seed_state = jax.tree.map(lambda x, s=seed: x[s], state)
        for n_logs in range(4):
            key = evaluation_keys(seed_state, timesteps[seed, n_logs])[0]
            expert_return = evaluate(
                agent.env_args.env,
                seed_state.actor_state,
                2,
                key,
                agent.env_args.env_params,
                expert_policy=agent.expert_policy,
            )[-1]
            np.testing.assert_allclose(
                rows[seed, n_logs], float(expert_return), rtol=1e-6
            )
    assert len(set(rows[0, :4])) == 4  # fresh episodes at each evaluation


# --- Agents acting, training and evaluating their own way --------------------
@struct.dataclass
class Logged(State):
    """A stand-in state that evaluates: an evaluation key and a log count."""

    eval_rng: jax.Array = struct.field(default_factory=lambda: jax.random.PRNGKey(1))
    n_logs: jax.Array = struct.field(default_factory=lambda: jnp.asarray(0))


def test_repeat_update_folds_post_update_after_each_update() -> None:
    """``n`` updates, each followed by ``post_update``; none for ``n = 0``."""
    state, loop = _state(5, (jnp.asarray(0),)), _loop(CounterExt())
    run = jax.jit(lambda s, n: loop.repeat_update(s, n, _update))
    out, same = run(state, 3), run(state, 0)
    assert float(out.value) == 4.0 and int(out.ext_state[0]) == 3
    assert float(same.value) == 1.0 and int(same.ext_state[0]) == 0


def test_a_planned_count_of_zero_traces_no_update() -> None:
    """A Python 0, a planned tick that only collects (planned_counts),
    returns the state without tracing the update: a loop of no updates
    traced DreamerV3's once more per such segment, about 2 s each call."""
    traced = []

    def update(state: State) -> tuple[State, Metrics]:
        traced.append(state)
        return _update(state)

    state = _state(5)
    out = _loop().repeat_update(state, 0, update)
    assert traced == [] and float(out.value) == float(state.value)


def test_a_per_seed_count_runs_each_seed_its_own_updates() -> None:
    """A count read from the per-seed state (batched under the seed ``vmap``)
    runs each seed exactly its own number of updates and ``post_update``s."""
    loop = _loop(CounterExt())
    run = jax.vmap(lambda s, n: loop.repeat_update(s, n, _update))
    states = jax.vmap(lambda v: _state(0, (jnp.asarray(0),)))(jnp.arange(3))
    out = run(states, jnp.array([0, 2, 5]))
    np.testing.assert_array_equal(out.value, [1.0, 3.0, 6.0])
    np.testing.assert_array_equal(out.ext_state[0], [0, 2, 5])


def test_a_tick_schedule_is_one_unbatched_while_under_the_seed_vmap() -> None:
    """A count from unbatched values (a train ratio of the tick) is one
    ``while`` whose predicate is not batched, though the states are per
    seed: no select-masked loop to the largest count."""
    loop = _loop()
    run = jax.vmap(lambda s, n: loop.repeat_update(s, n, _update), in_axes=(0, None))
    states = jax.vmap(lambda v: _state(0).replace(value=v))(jnp.arange(4.0))
    jaxpr = jax.make_jaxpr(run)(states, 3).jaxpr
    loops = [e for e in jaxpr.eqns if e.primitive.name == "while"]
    assert len(loops) == 1
    assert loops[0].params["cond_jaxpr"].jaxpr.outvars[0].aval.shape == ()
    np.testing.assert_array_equal(run(states, 3).value, np.arange(4.0) + 3)


def test_an_agents_own_evaluation_runs_every_few_ticks() -> None:
    """On the ticks ``t`` with ``(t + 1) % every == 0``: the agent's metrics,
    its evaluation and the extensions' metrics, one more log, ``after_log``
    told it logged; the -1 timestep sentinel and NaN on the others."""
    loop = dataclasses.replace(_loop(Counted()), log=True, log_fn=lambda *_: None)
    evaluation = loop_module.Evaluation(
        metrics=lambda s, aux: {"timestep": s.collector_state.timestep},
        every=2,
        evaluate=lambda s, key: {"Eval/value": s.value},
        after_log=lambda s, logged: s.replace(value=jnp.where(logged, 0.0, s.value)),
    )
    state = Logged(
        rng=jax.random.PRNGKey(0),
        collector_state=Collector(jnp.asarray(7)),
        value=jnp.asarray(3.0),
        ext_state=(jnp.asarray(5),),
    )
    step = jax.jit(lambda s, t: loop.evaluate_every(s, None, 0, t, evaluation))
    skipped, metrics = step(state, 0)
    assert int(metrics["timestep"]) == -1 and np.isnan(metrics["Eval/value"])
    assert int(skipped.n_logs) == 0 and float(skipped.value) == 3.0
    logged, metrics = step(state, 1)
    assert int(metrics["timestep"]) == 7 and float(metrics["Eval/value"]) == 3.0
    assert int(metrics.get("count", -1)) == 5 and int(logged.n_logs) == 1
    assert float(logged.value) == 0.0
    # Rows for every evaluation a call of 5 ticks can make; none without.
    assert evaluation.count(5) == 3
    assert dataclasses.replace(evaluation, every=None).count(5) == 0


# --- The ticks the host plans evaluations on, and the ticks the gate opens on
# A logged run's host plans its chunks of training to end on the ticks it
# expects an evaluation after (TrainLoop.logging_ticks, Evaluation.ticks), and
# runs the evaluation program there alone; the traced gate in that program
# (ajax.log.evaluate_and_log, Evaluation.due) still decides. An evaluation the
# gate would open on a tick the host did not plan is put off to the next
# planned tick, or lost at the end of the call.
NET = ("8", "relu")


def _sac(env_params: Any = None) -> SAC:
    return SAC(
        "Pendulum-v1",
        env_params=env_params,
        n_envs=2,
        actor_architecture=NET,
        critic_architecture=NET,
        learning_starts=8,
        batch_size=8,
        buffer_size=64,
        policy_update_start=0,
    )


def _udrl() -> UDRL:
    return UDRL(
        "CartPole-v1",
        n_envs=2,
        actor_architecture=NET,
        n_steps=8,
        batch_size=8,
        n_updates_per_iter=1,
        replay_size=8,
        n_warm_up_episodes=1,
        n_episodes_per_iter=1,
    )


def _offline_sac(log_frequency: int) -> Any:
    """SAC's offline training on 12 updates, as a call."""

    def still(obs: jax.Array) -> jax.Array:
        return jnp.zeros(obs.shape[:-1] + (1,))

    # Episodes of 8 steps: the recording keeps whole episodes alone.
    short = gymnax.make("Pendulum-v1")[1].replace(max_steps_in_episode=8)
    agent = _sac(short)
    rows = dataset.record(still, agent.env_args, jax.random.PRNGKey(0), 16)
    config = _config(log_frequency=log_frequency)
    return lambda: agent.train_offline(
        rows, n_updates=12, seed=0, num_episode_test=1, logging_config=config
    )


def _planned_and_opened(
    run: Any, steps_per_tick: int, start: int = 0
) -> tuple[list, list, dict, Any]:
    """The ticks of a call starting at timestep start that the host planned
    an evaluation after, those whose rows show an evaluation, the rows, and
    the final state. Its ticks count from the call's first, as these
    families' do."""
    plans: list = []
    chunked = loop_module.build_chunked_train

    def spy(**kwargs: Any) -> Any:
        plans.append((kwargs["due"], kwargs["num_updates"]))
        return chunked(**kwargs)

    with mock.patch.object(loop_module, "build_chunked_train", spy):
        state, rows = run()
    (due, n_ticks), *_ = plans
    ticks = np.arange(n_ticks)
    planned = ticks[np.asarray(due(ticks), dtype=bool)].tolist()
    timesteps = np.asarray(rows["timestep"])[0]
    opened = [(int(t) - start) // steps_per_tick - 1 for t in timesteps if t >= 0]
    return planned, opened, rows, state


def _train(agent: Any, steps: int, log_frequency: int, **kwargs: Any) -> Any:
    config = _config(log_frequency=log_frequency)
    return lambda: agent.train(
        seed=0, n_timesteps=steps, num_episode_test=1, logging_config=config, **kwargs
    )


# Each family's evaluations, worked out from log_frequency: the k-th comes
# on the first tick whose timestep reaches k * log_frequency.
@pytest.mark.parametrize(
    "run, steps_per_tick, timesteps",
    [
        # 2 env steps a tick, every 5 steps: 6 (past 5), 10, 16 (past 15), 20.
        pytest.param(lambda: _train(_sac(), 24, 5), 2, [6, 10, 16, 20], id="replay"),
        # 16 env steps an iteration, every 24 steps: 32 (past 24), 48.
        pytest.param(lambda: _train(_apo(), 64, 24), 16, [32, 48], id="on-policy"),
        # One update a tick, every 5 updates: 5, 10.
        pytest.param(lambda: _offline_sac(5), 1, [5, 10], id="offline"),
        # Its own iterations of 16 env steps, every 2 iterations: 32, 64.
        pytest.param(lambda: _train(_udrl(), 64, 32), 16, [32, 64], id="own-loop"),
    ],
)
def test_the_host_plans_the_ticks_the_gate_opens_on(
    run: Any, steps_per_tick: int, timesteps: list
) -> None:
    planned, opened, rows, _ = _planned_and_opened(run(), steps_per_tick)
    evaluated = np.asarray(rows["timestep"])[0]
    assert evaluated[evaluated >= 0].tolist() == timesteps
    assert opened == planned


def test_a_resumed_run_plans_the_ticks_its_gate_opens_on() -> None:
    """A run resumed at 24 steps, after its evaluations at 6, 10, 16 and 20,
    goes on at 26 (past 25), 30, 36, 40 and 46. The bug: a resumed call
    planning its ticks from timestep 0, which evaluated at 30, 34, 40 and 44
    and lost the evaluation at 46 (its row stayed empty)."""
    agent = _sac()
    _, _, _, first = _planned_and_opened(_train(agent, 24, 5), 2)
    resumed = _train(agent, 24, 5, initial_state=first)
    planned, opened, rows, _ = _planned_and_opened(resumed, 2, start=24)
    assert np.asarray(rows["timestep"])[0].tolist() == [26, 30, 36, 40, 46]
    assert opened == planned


def test_a_sweep_opens_its_gate_only_on_planned_ticks_of_its_last_fifth() -> None:
    """A sweep evaluates only from 80% of the run (19.2 of 24 steps): at 20.
    The host still plans the earlier ticks (6, 10 and 16), where the gate
    stays shut: their programs run for nothing until the host decides the
    sweep's ticks itself."""
    config = LoggingConfig(log_frequency=5, backends=(), sweep=True)
    agent = _sac()
    run = lambda: agent.train(  # noqa: E731
        seed=0, n_timesteps=24, num_episode_test=1, logging_config=config
    )
    planned, opened, rows, _ = _planned_and_opened(run, 2)
    evaluated = np.asarray(rows["timestep"])[0]
    assert evaluated[evaluated >= 0].tolist() == [20]
    assert opened == [9] and planned == [2, 4, 7, 9]


def _compiles(run: Any, caplog: pytest.LogCaptureFixture) -> int:
    """How many programs JAX hands XLA to compile while run() runs (a hit of
    the persistent compile cache counts too)."""
    caplog.clear()
    with jax.log_compiles(True), caplog.at_level(logging.WARNING):
        run()
    return sum("Compiling" in record.getMessage() for record in caplog.records)


def test_more_evaluations_compile_no_more_programs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A call with three evaluations compiles as many programs as a call with
    one: its chunk of ticks and its evaluation compile once each, however
    many times they run (build_chunked_train). Catches a start state laid
    out otherwise than the states a chunk returns, which made every call
    compile both programs twice: constants such as an optimiser's zeros, a
    replay's and the evaluation rows, one value under the seed vmap where a
    chunk returns one per seed (one seed trains under a vmap of one), and
    gymnax Pendulum's last torque, a Python float, weakly typed where a
    chunk returns it strongly typed. A first call of each length compiles
    what runs around the programs (the seed's key, the rows returned)."""
    agent = _sac()
    # Chunks of 8 ticks of 2 env steps, an evaluation after each.
    once, thrice = (_train(agent, steps, 16) for steps in (16, 48))
    once()
    thrice()
    assert _compiles(thrice, caplog) == _compiles(once, caplog)
