"""``train(runs_at_once=...)``: a run's members trained in groups.

Contract (docs/guide/performance.md, ``ActorCritic.train``):
  - the members train in consecutive groups of runs_at_once, one group after
    another, the last group smaller when runs_at_once does not divide them;
  - each member trains as it does with every member at once, but for
    rounding, and the results come back in the members' order; a fresh run
    and a resumed one both group;
  - the default printing gives one line per group and evaluation, labelled
    with the group, as each group evaluates, and its time left counts the
    groups still to come;
  - a count that is not a whole number of at least 1, devices and a
    Gymnasium environment are refused.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.agents.devices import cpu_devices_to_split, member_groups, train_in_groups
from ajax.agents.PPO.PPO import PPO
from ajax.buffers.host import HOST
from ajax.logging.progress import RETURN, ProgressPrinter
from tests.agents.test_devices import CPU, ROUNDING
from tests.probing import readouts


@pytest.mark.parametrize(
    "n_members, size, sizes",
    [(5, 2, [2, 2, 1]), (6, 3, [3, 3]), (4, 4, [4]), (3, 5, [3]), (1, 1, [1])],
)
def test_members_form_consecutive_groups_the_last_smaller(n_members, size, sizes):
    groups = member_groups(n_members, size)
    assert [g.stop - g.start for g in groups] == sizes
    covered = [row for g in groups for row in range(g.start, g.stop)]
    assert covered == list(range(n_members))


def test_groups_train_one_after_another_and_results_keep_the_members_order():
    """Five members two at a time: the calls receive rows 0-1, 2-3 and 4 of
    every batched argument, in that order, and the results are the
    members' in order."""
    seen = []

    def train(x, tree):
        seen.append(np.asarray(x).tolist())
        return {"double": 2 * x, "sum": x + tree["y"]}

    x = jnp.arange(5.0)
    out = train_in_groups(train, (x, {"y": 10 * x}), 2)
    assert seen == [[0.0, 1.0], [2.0, 3.0], [4.0]]
    np.testing.assert_array_equal(out["double"], [0.0, 2.0, 4.0, 6.0, 8.0])
    np.testing.assert_array_equal(out["sum"], [0.0, 11.0, 22.0, 33.0, 44.0])


def test_groups_never_hold_a_host_ring_twice():
    """Catches a run in groups keeping the whole of a replay in host memory
    beside its groups' rows, while they train or once they are joined: late
    in a run the replay is most of the host memory a job books."""

    def held() -> int:
        arrays = [x for x in jax.live_arrays() if x.shape[-2:] == (4096, 3)]
        return sum(x.nbytes for x in arrays)

    ring = jax.device_put(np.ones((3, 4096, 3), np.float32), HOST)
    whole, seen, results = ring.nbytes, [], []

    def train(ring):
        seen.append(held())
        results.append(ring)  # alive until the join frees them
        return ring

    out = train_in_groups(train, (ring,), 1)

    assert seen == [whole] * 3
    assert held() == whole == out.nbytes


def tiny_ppo() -> PPO:
    return PPO("Pendulum-v1", n_envs=2, n_steps=8, n_epochs=1)


def test_seeds_in_groups_train_as_all_at_once_and_resume():
    """Three seeds, all at once then two at a time (a group of 2, then 1);
    both resumed for a second leg, the grouped one in groups again."""
    whole, _ = tiny_ppo().train(
        seed=[0, 1, 2], n_timesteps=32, total_timesteps=64, logging_config=None
    )
    grouped, _ = tiny_ppo().train(
        seed=[0, 1, 2],
        n_timesteps=32,
        total_timesteps=64,
        runs_at_once=2,
        logging_config=None,
    )
    assert not readouts.differing_leaves(whole, grouped, **ROUNDING)

    whole, _ = tiny_ppo().train(
        seed=[0, 1, 2], n_timesteps=32, initial_state=whole, logging_config=None
    )
    grouped, _ = tiny_ppo().train(
        seed=[0, 1, 2],
        n_timesteps=32,
        initial_state=grouped,
        runs_at_once=2,
        logging_config=None,
    )
    np.testing.assert_array_equal(grouped.collector_state.timestep, 64)
    assert not readouts.differing_leaves(whole, grouped, **ROUNDING)


def test_a_run_in_groups_evaluates_every_seed_and_prints_each_group(capsys):
    """160 steps evaluated every 16: ten lines for seeds 0 and 1, then ten
    for seed 2, whose group trains after theirs."""
    agent = PPO("CartPole-v1", n_envs=2, n_steps=8, n_epochs=1)
    _, evaluations = agent.train(seed=[0, 1, 2], n_timesteps=160, runs_at_once=2)
    printed = capsys.readouterr().out.splitlines()
    assert evaluations.returns.shape == (3, 10)
    groups = [line.split("|")[2].strip() for line in printed[1:-1]]
    assert groups == ["seed 0 to seed 1"] * 10 + ["seed 2"] * 10


def printer_of_groups(labels, end_timestep):
    lines, now = [], [0.0]
    printer = ProgressPrinter(
        "PPO",
        labels,
        end_timestep,
        True,
        write=lines.append,
        clock=lambda: now[0],
        runs_at_once=2,
    )
    return printer, lines, now


def test_a_group_prints_its_evaluation_before_the_next_group_trains():
    printer, lines, _ = printer_of_groups(["seed 0", "seed 1", "seed 2"], 200)
    printer({"timestep": np.array(100), RETURN: np.array(10.0)}, 0)
    printer({"timestep": np.array(100), RETURN: np.array(30.0)}, 1)
    # Mean of 10 and 30 is 20; seed 2 has not come.
    assert lines == [
        "        100 / 200 steps | return 20.0 (min 10.0, max 30.0 over 2 seeds)"
        " | seed 0 to seed 1 | 0.0 s"
    ]
    printer({"timestep": np.array(100), RETURN: np.array(5.0)}, 2)
    assert lines[-1] == "        100 / 200 steps | return 5.0 | seed 2 | 0.0 s"


def test_a_groups_time_left_counts_the_groups_to_come():
    """Four seeds two at a time, 300 steps each, evaluated every 100: after
    the first group's second evaluation, its last 100 steps and the second
    group's 300, at 0.01 s a step."""
    printer, lines, now = printer_of_groups(
        ["seed 0", "seed 1", "seed 2", "seed 3"], 300
    )
    for step, elapsed in [(100, 1.0), (200, 2.0)]:
        now[0] = elapsed
        for member in (0, 1):
            printer({"timestep": np.array(step), RETURN: np.array(1.0)}, member)
    assert lines[-1].endswith("| seed 0 to seed 1 | 2.0 s, about 4 s left")


@pytest.mark.parametrize(
    "runs_at_once, words",
    [(0, "at least 1"), (1.5, "whole number"), (True, "whole number")],
)
def test_a_count_below_one_or_not_whole_is_refused(runs_at_once, words):
    with pytest.raises(ValueError, match=words):
        tiny_ppo().train(
            seed=[0, 1], n_timesteps=16, runs_at_once=runs_at_once, logging_config=None
        )


def test_a_cpu_run_in_groups_stays_on_one_device():
    """The bug: a CPU that JAX shows as two devices also splitting the
    groups over them, so the run config would record two devices for a run
    that trains on one."""
    two_cpus = [CPU, CPU]
    assert cpu_devices_to_split(3, False, None, "cpu", two_cpus) == two_cpus
    assert cpu_devices_to_split(3, False, None, "cpu", two_cpus, 2) is None


def test_devices_and_a_gymnasium_environment_are_refused():
    with pytest.raises(ValueError, match="takes no devices"):
        tiny_ppo().train(
            seed=[0, 1],
            n_timesteps=16,
            runs_at_once=1,
            devices=[CPU],
            logging_config=None,
        )
    in_python = PPO("gymnasium:CartPole-v1", n_envs=1, n_steps=8, n_epochs=1)
    with pytest.raises(ValueError, match="takes no runs_at_once"):
        in_python.train(seed=0, n_timesteps=16, runs_at_once=1, logging_config=None)
