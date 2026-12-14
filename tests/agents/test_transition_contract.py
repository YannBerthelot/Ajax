"""The transitions every agent folding ``on_target`` hands its extensions,
on two envs of the identity task (tests/environments/identity_env.py),
whose observation [t, c] says which step of which episode a row is:

(i) a row that did not terminate continues its own episode: its s' is
[t + 1, c] for its s = [t, c], a time-limited row's the final observation
(t = LIMIT), not the next episode's first, nor another env's;
(ii) the flags are those the step raised: ``dones`` (where the target cuts
the bootstrap) the termination, or nowhere for a target going on through
terminations (``continuing_target``: RVI-SAC), ``terminated`` and
``truncated`` apart;
(iii) under reward normalisation, an agent learning from its rollout reads
the normalised channel the env produced, not the raw one it keeps in its
info; a replay agent reads each replayed row's own reward (on the identity
task, its executed action) divided by the normaliser's current statistics,
one divisor per batch, as SB3's replay buffer does (on the rows that did
not terminate: ASAC penalises a termination's reward).

An agent training on a dataset alone (TD-JEPA) trains on the identity task's
episodes as logged rows, and keeps (i) and (ii); it reads no reward.
"""

import inspect
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax
from ajax.buffers.dataset import TransitionDataset
from ajax.extensions.base import Extension
from ajax.wrappers import _OnlineNormalization
from tests.agents.TDJEPA.test_TDJEPA import SMALL as TDJEPA_SMALL
from tests.agents.test_agent_contract import CASES, DISCRETE
from tests.environments.identity_env import LIMIT, TERMINAL, IdentityEnv, ends
from tests.environments.paid_action import HIGH

FLAGS = ("dones", "terminated", "truncated")
KEYS = (
    "observations",
    "next_observations",
    "rewards",
    "actions",
    *FLAGS,
    "reward_scale",
)
#: Every agent Ajax ships (test_exports: ajax.__all__ names them all) that
#: folds on_target; one without a row in CASES fails.
FOLDING = sorted(
    n
    for n in ajax.__all__
    if "on_target" in getattr(getattr(ajax, n), "supported_extension_phases", ())
)
BATCHES: list[dict] = []
#: The agents training on a dataset alone: their options and updates.
OFFLINE = {"TDJEPA": (TDJEPA_SMALL, 8)}


def identity_episodes(n_episodes: int = 16) -> TransitionDataset:
    """The identity task's episodes as logged rows, in order: every other one
    terminates at TERMINAL (c > 0), the others are cut at LIMIT."""
    rng = np.random.default_rng(0)
    obs = np.array(
        [
            [t, c]
            for c in np.resize([0.5, -0.5], n_episodes)
            for t in range(TERMINAL if c > 0 else LIMIT)
        ],
        np.float32,
    )
    terminated, truncated = (np.asarray(flag) for flag in ends(jnp.asarray(obs)))
    action = rng.uniform(-HIGH, HIGH, (len(obs), 1)).astype(np.float32)
    next_obs = obs + np.array([1.0, 0.0], np.float32)
    return TransitionDataset(obs, action, action[:, 0], terminated, truncated, next_obs)


def _keep(names: tuple, *values: np.ndarray) -> None:
    BATCHES.append({k: np.asarray(v) for k, v in zip(names, values, strict=True)})


@dataclass(frozen=True)
class _RecordTargets(Extension):
    """Records the transition keys of every ``on_target`` batch."""

    name: str = "record-targets"

    def on_target(self, agent_state, ext_state, batch, target, context):
        names = tuple(k for k in KEYS if batch.get(k) is not None)
        jax.debug.callback(lambda *v: _keep(names, *v), *(batch[k] for k in names))
        return target


def _close_to_any(x: np.ndarray, pool: np.ndarray) -> np.ndarray:
    return np.isclose(x[:, None], pool[None, :], rtol=1e-5, atol=1e-6).any(axis=1)


def _column(key: str) -> np.ndarray:
    return np.concatenate([b[key].reshape(-1) for b in BATCHES])


@pytest.mark.parametrize("name", FOLDING)
def test_on_target_rows_are_their_episodes_transitions(name, monkeypatch):
    assert name in CASES or name in OFFLINE, (
        f"{name} folds on_target: give it a row in CASES (OFFLINE if it trains"
        " on a dataset alone)"
    )
    if name in OFFLINE:
        cls, (options, n_updates) = getattr(ajax, name), OFFLINE[name]
        normalising, discrete = False, False
    else:
        case = CASES[name]
        cls, options, n_updates = case.cls, case.kwargs, case.n_timesteps
        normalising = "normalize_rewards" in inspect.signature(cls).parameters
        discrete = case.envs == DISCRETE
    produced: list[tuple] = []  # the env's (raw, normalised) rewards
    normalize = _OnlineNormalization._normalize_reward

    def recording(self, reward, done, stats):
        normed, stats = normalize(self, reward, done, stats)
        jax.debug.callback(lambda *v: produced.append(v), reward, normed)
        return normed, stats

    monkeypatch.setattr(_OnlineNormalization, "_normalize_reward", recording)
    BATCHES.clear()
    env = IdentityEnv(discrete=discrete, keep_raw=True)
    agent = cls(
        env_id=env,
        env_params=env.default_params,
        n_envs=2,
        extensions=[_RecordTargets()],
        **({"normalize_rewards": True} if normalising else {}),
        **options,
    )
    offline = {"offline_data": identity_episodes()} if name in OFFLINE else {}
    agent.train(seed=0, n_timesteps=n_updates, logging_config=None, **offline)
    jax.effects_barrier()
    obs = np.concatenate([b["observations"].reshape(-1, 2) for b in BATCHES])
    nxt = np.concatenate([b["next_observations"].reshape(-1, 2) for b in BATCHES])
    terminated, truncated = ends(obs)
    assert terminated.any() and truncated.any(), "no episode end was learned from"
    # (i)
    np.testing.assert_array_equal(nxt[~terminated], obs[~terminated] + [1.0, 0.0])
    # (ii)
    flags = [k for k in FLAGS if k in BATCHES[0]]
    assert set(flags).difference({"truncated"}), (
        f"no termination flag in {sorted(BATCHES[0])}"
    )
    continuing = "continuing_target" in cls.capabilities
    for key in flags:
        expected = truncated if key == "truncated" else terminated
        if key == "dones" and continuing:
            expected = np.zeros_like(terminated)
        np.testing.assert_array_equal(_column(key) > 0, expected, err_msg=key)
    if not normalising:
        return
    # (iii)
    raw, normed = (np.concatenate([np.ravel(p[i]) for p in produced]) for i in (0, 1))
    assert np.abs(normed - raw).max() > 0.1, "the normalisation was the identity"
    scale = np.ravel(BATCHES[0].get("reward_scale", 1.0))[0]
    if not cls.replays_transitions:
        rewards = _column("rewards")[~terminated] / scale
        assert _close_to_any(rewards, normed).all()
        assert not _close_to_any(rewards, raw).all()
        return
    paid = 1.0 if discrete else HIGH
    divisors = []
    for batch in BATCHES:
        rows = batch["observations"].reshape(-1, 2)
        going = ~ends(rows)[0]
        own = paid * batch["actions"].reshape(len(rows), -1)[going, 0]
        rewards = batch["rewards"].reshape(-1)[going] / scale
        paying = own != 0  # DQN's action 0 pays 0
        np.testing.assert_allclose(rewards[~paying], 0.0, atol=1e-6)
        if paying.any():
            ratio = rewards[paying] / own[paying]
            np.testing.assert_allclose(ratio, ratio[0], rtol=1e-4)
            divisors.append(1.0 / ratio[0])
    assert divisors and min(divisors) > 0
    # Undivided rewards read exactly 1 in every batch; the statistic moves with
    # every step, so a divided batch is off 1 by more than the per-batch rtol.
    # (Its size is the data's: ASAC's reference init leaves it near 1.1.)
    assert np.abs(np.array(divisors) - 1.0).max() > 1e-3, "no statistic divided"
