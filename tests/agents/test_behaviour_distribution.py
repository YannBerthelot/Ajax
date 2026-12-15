"""The behaviour fields a replay row keeps on request (BEHAVIOUR_FIELDS): the
tanh-squashed Gaussian the actor drew the row's stored action from, its
pre-tanh loc and log-scale and the log-density of the action; the uniform
density -d log 2 on a warm-up row; NaN where the row stores an action the
actor did not draw.

The run: SAC with its actor frozen (learning rate 0), so that the actor at
the end of the run is the one that drew every row; 2 action dimensions (a
log-density summed over them differs from a per-dimension one); 2 envs, an
extension replacing env 0's action at every step, env 1's left as drawn.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import SAC, TD3
from ajax.agents.recurrent import actor_dist
from ajax.buffers.dataset import TransitionDataset, fill_replay
from ajax.buffers.utils import BEHAVIOUR_FIELDS, get_buffer, init_buffer
from ajax.extensions.base import Extension
from ajax.extensions.capabilities import NotWired
from ajax.extensions.retained import RetainedDemonstrations
from ajax.networks.distributions import latent
from ajax.networks.memory import MemoryConfig
from ajax.state import EnvironmentConfig
from tests.probing.envs import Spec

FIELDS = sorted(BEHAVIOUR_FIELDS)  # loc, log_prob, log_scale
NET = ("8", "relu")
N_ENVS, STEPS, WARMUP = 2, 64, 16
ROWS, WARMUP_ROWS = STEPS // N_ENVS, WARMUP // N_ENVS
#: The uniform density on [-1, 1]^2, in float32: -2 log 2.
UNIFORM_LOG_PROB = np.float32(-2 * np.log(2.0))
#: The action the extension stores in env 0's rows.
REPLACED = 0.25


def count(state: Any, action: Any, key: Any) -> tuple[Any, float, bool]:
    return state.replace(s=state.s + 1), 0.0, False


#: The step in its 8-step episode as the observation, actions in [-1, 1]^2.
WALK = Spec("behaviour_walk", count, box=(-1.0, 1.0, 2), limit=8)


class Recorder(Extension):
    """Asks for the behaviour fields and records, from every on_target and
    critic_loss batch, the rows' actions and fields."""

    name = "behaviour_recorder"
    buffer_fields = BEHAVIOUR_FIELDS
    keys = frozenset({"actions", *BEHAVIOUR_FIELDS})
    batch_keys = {"on_target": keys, "critic_loss": keys}

    def __init__(self) -> None:
        self.seen: list[dict] = []

    def keep(self, batch: dict) -> None:
        rows = {k: batch[k] for k in self.keys}
        jax.debug.callback(
            lambda r: self.seen.append(jax.tree.map(np.asarray, r)), rows
        )

    def on_target(self, agent_state, ext_state, batch, target, context):
        self.keep(batch)
        return target

    def critic_loss(self, agent_state, ext_state, batch, context):
        self.keep(batch)
        return 0.0


class Unrecorded(Recorder):
    """The recorder asking for no field: the same stack otherwise."""

    name = "behaviour_recorder"
    buffer_fields = frozenset()
    keys = frozenset({"actions"})
    batch_keys = {"on_target": keys, "critic_loss": keys}


class ReplaceFirstEnv(Extension):
    """Executes, and so stores, REPLACED in env 0, at every step."""

    name = "replace_first_env"
    action_slot = "post_warmup"

    def action(self, agent_state, ext_state, obs, rng, context):
        return obs["env_action"].at[0].set(REPLACED)


def build(agent: type = SAC, extensions: tuple = (), **kwargs: Any) -> Any:
    env, params = WALK.make()
    options = {"learning_starts": WARMUP, "batch_size": 8, "actor_learning_rate": 0.0}
    return agent(
        env,
        env_params=params,
        n_envs=N_ENVS,
        actor_architecture=NET,
        critic_architecture=NET,
        extensions=extensions,
        **{**options, **kwargs},
    )


def train(agent: Any) -> Any:
    state, _ = agent.train(seed=0, n_timesteps=STEPS, num_episode_test=1)
    jax.effects_barrier()
    return state


def first_seed(tree: Any) -> Any:
    return jax.tree.map(lambda x: np.asarray(x)[0], tree)


def rows_of(ring: Any, fields: Any) -> dict:
    """Each env's written rows, (n_envs, ROWS, ...), of the only seed."""
    return {k: np.asarray(ring.experience[k])[0][:, :ROWS] for k in fields}


@pytest.fixture(scope="module", params=[False, True], ids=["device", "host"])
def run(request: pytest.FixtureRequest) -> tuple[Any, dict, Recorder]:
    recorder = Recorder()
    agent = build(
        extensions=(recorder, ReplaceFirstEnv()), replay_on_host=request.param
    )
    state = train(agent)
    rows = rows_of(state.collector_state.buffer_state, ["obs", "action", *FIELDS])
    return state, rows, recorder


def closed_form_log_prob(action: np.ndarray, loc: np.ndarray, log_scale: np.ndarray):
    """log N(arctanh a; loc, scale) - log(1 - a^2), summed over dimensions
    (the change of variables a = tanh(u)), in float64; and how far a's
    float32 error moves it: |d log p / d a| = |(u - loc) / scale^2 - 2a| /
    (1 - a^2) per dimension, times 4 ulps of a, 2^-22 |a| (float32 tanh is
    XLA's rational approximation, a few ulps off; near |a| = 1 with a small
    scale an ulp of a moves log p by 1e-4)."""
    a, loc, scale = (x.astype(np.float64) for x in (action, loc, np.exp(log_scale)))
    u = np.arctanh(a)
    gauss = -0.5 * ((u - loc) / scale) ** 2 - np.log(scale) - 0.5 * np.log(2 * np.pi)
    slope = np.abs((u - loc) / scale**2 - 2 * a) / (1 - a**2)
    rounding = np.sum(slope * 2.0**-22 * np.abs(a), axis=-1)
    return np.sum(gauss - np.log1p(-(a**2)), axis=-1), rounding


def test_an_actor_row_records_the_gaussian_that_drew_its_action(run) -> None:
    """Catches storing another step's distribution (the next observation's,
    a post-update actor's), the squashed mean for the pre-tanh one, the
    scale for its log, or a log-density without the tanh's Jacobian or not
    summed over the action's dimensions."""
    state, rows, _ = run
    env1 = {k: v[1, WARMUP_ROWS:] for k, v in rows.items()}
    actor = first_seed(state.actor_state)
    gaussian = latent(actor_dist(actor, actor.params, jnp.asarray(env1["obs"])))
    loc, log_scale = np.asarray(gaussian.loc), np.log(np.asarray(gaussian.scale))
    # float32 networks on another batch shape may round otherwise.
    np.testing.assert_allclose(env1["behaviour_loc"], loc, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        env1["behaviour_log_scale"], log_scale, rtol=1e-5, atol=1e-6
    )
    # Under the Gaussian just checked, with the actor's own float32 error.
    expected, rounding = closed_form_log_prob(
        env1["action"], env1["behaviour_loc"], env1["behaviour_log_scale"]
    )
    error = np.abs(env1["behaviour_log_prob"][:, 0] - expected)
    assert (error <= rounding + 1e-5).all(), error - rounding


def test_a_uniform_warmup_row_records_the_uniform_density(run) -> None:
    """Catches a warm-up row recording the actor it did not act with."""
    _, rows, _ = run
    warmup = {k: v[1, :WARMUP_ROWS] for k, v in rows.items()}
    np.testing.assert_array_equal(warmup["behaviour_log_prob"], UNIFORM_LOG_PROB)
    assert np.isnan(warmup["behaviour_loc"]).all()
    assert np.isnan(warmup["behaviour_log_scale"]).all()


def test_a_row_whose_action_an_extension_replaced_records_nothing(run) -> None:
    """Catches recording the actor's draw for an action it did not draw."""
    _, rows, _ = run
    assert (rows["action"][0] == REPLACED).all()
    for name in FIELDS:
        assert np.isnan(rows[name][0]).all(), name


def test_the_phase_batches_carry_each_sampled_rows_fields(run) -> None:
    """Every on_target and critic_loss row holds the fields of the replay
    row it was sampled from (matched by its action, unique per row): catches
    a batch passing another row's values or one field for another."""
    _, rows, recorder = run
    stored = {k: v.reshape(-1, v.shape[-1]) for k, v in rows.items()}
    actions = [tuple(a) for a in stored["action"]]
    batches = recorder.seen
    assert len(batches) >= 2 * (STEPS - WARMUP) // N_ENVS
    sampled = {k: np.concatenate([b[k] for b in batches]) for k in recorder.keys}
    for i, action in enumerate(sampled["actions"]):
        # Env 0's rows all store REPLACED: any of them has their NaN fields.
        row = actions.index(tuple(action))
        for name in FIELDS:
            np.testing.assert_array_equal(sampled[name][i], stored[name][row])


@pytest.mark.parametrize("retained_share", [0.5])
def test_retained_prefill_rows_record_nothing(retained_share: float) -> None:
    """An expert prefill's rows, in the retained ring (TwoBufferState) and
    in each batch's half drawn from it, hold NaN: catches a seeder's row
    filled with the actor's or the uniform density."""
    recorder = Recorder()
    expert = RetainedDemonstrations(
        n_steps=4,
        expert=lambda obs: jnp.full((*obs.shape[:-1], 2), 0.5),
        share=retained_share,
    )
    state = train(build(extensions=(recorder, expert)))
    retained = state.collector_state.buffer_state.retained
    for name in FIELDS:
        assert np.isnan(np.asarray(retained.experience[name])[0][:, :4]).all()
    batch = recorder.seen[-1]
    from_retained = (batch["actions"] == 0.5).all(axis=-1)
    assert from_retained.sum() == 4  # half of 8, exact in every batch
    assert np.isnan(batch["behaviour_log_prob"][from_retained]).all()
    assert np.isfinite(batch["behaviour_log_prob"][~from_retained]).all()


def test_dataset_rows_record_nothing() -> None:
    """A dataset's rows (PriorData's, RetainedDemonstrations') hold NaN: no
    policy of the agent's drew them."""
    env, params = WALK.make()
    env_args = EnvironmentConfig(env=env, env_params=params, n_envs=1, continuous=True)
    ring = init_buffer(
        get_buffer(8, 4, 1), env_args, include_behaviour=BEHAVIOUR_FIELDS
    )
    n = 4
    data = TransitionDataset(
        obs=np.zeros((n, 1)),
        action=np.full((n, 2), 0.5),
        reward=np.zeros(n),
        terminated=np.zeros(n, bool),
        truncated=np.ones(n, bool),
        next_obs=np.ones((n, 1)),
    )
    filled = fill_replay(ring, data)
    for name in FIELDS:
        assert np.isnan(np.asarray(filled.experience[name])[0, :n]).all()


def test_storing_the_fields_changes_no_draw_and_no_step() -> None:
    """The same run asking for the fields and not ends in the same agent,
    to the bit: catches recording that moves a draw or the stored action."""
    asked = train(build(extensions=(Recorder(),), actor_learning_rate=3e-4))
    unasked = train(build(extensions=(Unrecorded(),), actor_learning_rate=3e-4))
    for part in ("actor_state", "critic_state"):
        same = jax.tree.map(
            lambda a, b: np.array_equal(np.asarray(a), np.asarray(b)),
            getattr(asked, part).params,
            getattr(unasked, part).params,
        )
        assert all(jax.tree.leaves(same)), part


@pytest.mark.parametrize(
    ("agent", "options", "error", "match"),
    [
        (TD3, {}, NotWired, "stores no"),
        (SAC, {"n_step": 2}, ValueError, "n_step=2"),
        (
            SAC,
            {"memory": MemoryConfig(), "learning_starts": 1024},
            ValueError,
            "memory",
        ),
    ],
    ids=["deterministic-actor", "n-step-rows", "memory"],
)
def test_an_agent_that_cannot_store_the_fields_refuses_them(
    agent: type, options: dict, error: type, match: str
) -> None:
    """Catches an agent accepting the request and leaving the fields unset
    (a deterministic actor has no density; an n-step row or a replayed
    window holds no single draw)."""
    with pytest.raises(error, match=match):
        build(agent, extensions=(Recorder(),), **options)
