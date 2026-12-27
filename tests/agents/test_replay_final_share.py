"""The share of its rows a replay keeps final observations for
(ReplayAgent.replay_final_share).

Contract (the option's docstring):
- "auto", the default, keeps what the time limit can need, 0.1 of the rows
  (with a warning) where none is declared, and stores next_obs whole (None)
  where no share is a bound or the limit is under 10 steps; a run is the one
  a replay storing next_obs trains;
- a run needing more stops at the end of the chunk, naming a share that is
  enough; its checkpoint_path file holds a sound state, which that share
  resumes;
- a run saved at another share, or storing next_obs, trains on as it was.
The reference is the replay storing next_obs whole (None).
"""

from __future__ import annotations

import re
import warnings
from types import SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest
from flax import struct

from ajax import FB, SAC
from ajax.buffers.utils import whole_rows
from ajax.checkpoint import restore_into
from ajax.environments.create import build_env_from_id
from ajax.environments.utils import shortest_time_limit
from ajax.extensions.pretrain import ExpertPrefill, PriorData
from ajax.logging import LoggingConfig


def _sac(limit: Any, share: Any = "auto", **options: Any) -> SAC:
    params: Any = build_env_from_id("Pendulum-v1")[1]
    net = ("4", "relu")
    settings: dict = {
        "env_params": params.replace(max_steps_in_episode=limit),
        "actor_architecture": net,
        "critic_architecture": net,
        "batch_size": 8,
        "replay_final_share": share,
    }
    return SAC("Pendulum-v1", **{**settings, **options})


def _assert_same_run(got: Any, want: Any) -> None:
    """The same parameters, and the same rows read back."""
    for part in ("actor_state", "critic_state"):
        jax.tree.map(
            np.testing.assert_array_equal,
            getattr(got, part).params,
            getattr(want, part).params,
        )
    rows = [whole_rows(s.collector_state.buffer_state) for s in (got, want)]
    jax.tree.map(np.testing.assert_array_equal, *rows)


def test_a_short_time_limit_trains_at_the_default() -> None:
    """Episodes of 20 steps, in a
    ring of 90,000 rows: 4,500 final observations, more than the 4,096 (one
    per row of a small ring, or 2% of this one) kept whatever the limit.
    Catches a share that does not follow the limit, which refuses the run."""
    steps = 90_000

    def run(share: Any) -> Any:
        agent = _sac(20, share, buffer_size=steps, learning_starts=steps - 50)
        return agent.train(seed=0, n_timesteps=steps, logging_config=None)[0]

    got = run("auto")
    assert "next_obs" not in got.collector_state.buffer_state.experience
    _assert_same_run(got, run(None))


def test_the_automatic_share_follows_the_time_limit() -> None:
    """One final observation per limit, and None where it is too short or
    bounds nothing. An explicit share wins. Catches a limit read
    off the first env alone, or in simulator steps, and a case nothing
    bounds given a share."""
    shares = {limit: _sac(limit).final_share() for limit in (1000, 50, 10, 9)}
    assert shares == {1000: 0.001, 50: 0.02, 10: 0.1, 9: None}
    assert _sac(1000).final_share(offline=True) is None
    assert _sac(1000, 0.3).final_share(offline=True) == 0.3
    assert FB("Pendulum-v1").final_share() is None  # keeps terminal states
    data: Any = SimpleNamespace(reward=np.zeros(4))
    assert _sac(1000, extensions=(PriorData(data),)).final_share() is None

    env: Any
    params: Any
    env, params = build_env_from_id("Pendulum-v1")
    per_env = params.replace(max_steps_in_episode=np.array([200, 60]))
    assert shortest_time_limit(env, per_env) == 60


def test_an_env_declaring_no_limit_gets_a_heuristic_and_a_warning() -> None:
    """Catches a silent guess, and a warning where the user chose."""
    params = build_env_from_id("Pendulum-v1")[1]
    fields = {k: v for k, v in vars(params).items() if k != "max_steps_in_episode"}
    annotations = {"__annotations__": dict.fromkeys(fields, float)}
    unlimited: Any = struct.dataclass(type("Unlimited", (), annotations))(**fields)
    with pytest.warns(UserWarning, match="1 / its time limit in agent steps"):
        agent = SAC("Pendulum-v1", env_params=unlimited)
    assert agent.final_share() == 0.1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SAC("Pendulum-v1", env_params=unlimited, replay_final_share=0.01)


def test_the_time_limits_share_holds_every_cut_episode(monkeypatch) -> None:
    """A ring wrapped twice, of episodes all cut at their 10 steps, after an
    expert's prefill whose last one is cut short: no more final observations
    than 1 / 10 of its rows and the seam's are ever needed. Catches a bound
    too short, and a prefill's seam not counted."""
    monkeypatch.setattr("ajax.buffers.successors.EVERY_ROW_UP_TO", 0)
    monkeypatch.setattr("ajax.buffers.successors.SEAM_ROOM", 2)
    prefill = ExpertPrefill(13, expert=lambda obs: -obs[..., 2:])
    run: dict = {"seed": [0, 1], "n_timesteps": 300, "logging_config": None}

    def train(share: Any) -> Any:
        options = {"buffer_size": 100, "learning_starts": 290}
        return _sac(10, share, extensions=(prefill,), **options).train(**run)[0]

    _assert_same_run(train("auto"), train(None))


@pytest.mark.parametrize("share", [0, 1.5, "most", True])
def test_a_share_that_is_none_is_refused(share: Any) -> None:
    """Catches a misspelt mode or an impossible share failing in training."""
    with pytest.raises(ValueError, match="replay_final_share"):
        _sac(200, share)


@pytest.fixture
def cut_short(monkeypatch) -> Any:
    """train(share, **options) of two seeds whose every fourth row is a time
    limit's: 100 final observations in a ring of 400 rows, which at 0.125
    keeps 50, full after 200; and the shares of the call reported done."""
    for floor in ("EVERY_ROW_UP_TO", "SEAM_ROOM"):
        monkeypatch.setattr(f"ajax.buffers.successors.{floor}", 0)
    reports: list = []

    def train(share: Any, **options: Any) -> Any:
        logging = LoggingConfig(
            log_frequency=40,
            backends=(),
            on_progress=lambda done, member: reports.append(done),
        )
        agent = _sac(4, share, buffer_size=400, learning_starts=360)
        run: dict[str, Any] = {
            "seed": [0, 1],
            "n_timesteps": 400,
            "num_episode_test": 1,
        }
        return agent.train(logging_config=logging, **run, **options)[0]

    return SimpleNamespace(train=train, reports=reports)


def test_an_overflow_stops_the_run_in_its_chunk(cut_short) -> None:
    """Catches a check left to the end of the call, which loses the compute
    of a run already refused, and one that misses a packed seed."""
    with pytest.raises(ValueError, match="replay_final_share"):
        cut_short.train(0.125)
    assert max(cut_short.reports) <= 0.6  # of 400 steps, in chunks of 40


def test_the_share_an_overflow_names_resumes_the_runs_save(cut_short, tmp_path) -> None:
    """The file holds the run as last saved before its replay ran out of
    room, and the share the error names takes it to the end as a run storing
    next_obs trains. Catches a save of a state already past its room, and
    advice that is not enough."""
    path = str(tmp_path / "run.pkl")
    with pytest.raises(ValueError, match="replay_final_share") as refused:
        cut_short.train(0.125, checkpoint_path=path, checkpoint_every=0.0)
    (named,) = re.findall(r"replay_final_share=([\d.]+)", str(refused.value))
    enough = float(named)
    assert 0.25 <= enough <= 0.5
    _assert_same_run(
        cut_short.train(enough, checkpoint_path=path), cut_short.train(None)
    )


@pytest.mark.parametrize("saved_at", [0.02, None], ids=["2%", "next-obs"])
@pytest.mark.parametrize("limit", [5, 30], ids=["stored-whole", "stored-once"])
def test_a_run_saved_at_another_share_trains_on_as_it_was(
    saved_at, limit, tmp_path
) -> None:
    """A run saved at the 2% default before "auto", or by 0.8.0 (next_obs
    stored), resumes at "auto", which stores next_obs whole on episodes of
    5 steps and once on 30. Catches a layout change that drops a final
    observation, the pending one, or puts one on another row."""
    options = {"buffer_size": 120, "learning_starts": 300, "n_envs": 2}
    run: dict[str, Any] = {
        "seed": [0, 1],
        "logging_config": None,
        "total_timesteps": 400,
    }
    path = str(tmp_path / "state.pkl")
    first = _sac(limit, saved_at, **options)
    first.save(first.train(n_timesteps=200, **run)[0], path)

    resumes = _sac(limit, **options)
    skeleton, _ = resumes.train(n_timesteps=0, **run)
    state = restore_into(skeleton, path)
    got, _ = resumes.train(n_timesteps=200, initial_state=state, **run)
    whole = _sac(limit, None, **options)
    half, _ = whole.train(n_timesteps=200, **run)
    want, _ = whole.train(n_timesteps=200, initial_state=half, **run)
    _assert_same_run(got, want)
