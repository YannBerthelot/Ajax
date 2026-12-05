"""The warmup-cosine learning-rate schedule (``ajax.schedule``)."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from ajax.schedule import linear, progress, schedule_value_at, warmup_cosine_schedule
from ajax.state import CollectorState


def test_linear_ramps_then_stays():
    eps = linear(1.0, 0.1, 50)
    assert eps(jnp.asarray(0)) == 1.0
    assert jnp.allclose(eps(jnp.asarray(25)), 0.55)
    assert jnp.allclose(eps(jnp.asarray(50)), 0.1)
    assert jnp.allclose(eps(jnp.asarray(90)), 0.1)
    assert linear(0.0, 1.0, 0)(jnp.asarray(0)) == 0.0  # at least one step


def test_progress_is_the_share_of_the_run_done():
    """One definition of training progress, unclipped, for a horizon of at
    least one step; the collector's training fraction reads it too."""
    assert progress(jnp.asarray(0), 400) == 0.0
    assert progress(jnp.asarray(100), 400) == 0.25
    assert progress(jnp.asarray(600), 400) == 1.5
    assert progress(jnp.asarray(3), 0) == 3.0  # a zero horizon counts as one step
    collector = SimpleNamespace(timestep=jnp.asarray(100), max_timesteps=400)
    assert CollectorState.train_time_fraction.fget(collector) == 0.25


def test_schedule_value_at_reads_a_constant_or_a_function_of_the_timestep():
    assert schedule_value_at(0.3, jnp.asarray(7)) == 0.3
    assert schedule_value_at(lambda t: 2 * t, jnp.asarray(7)) == 14


def test_the_old_name_at_still_works_with_a_warning():
    """Catches the 0.9.0 rename breaking a caller of ajax.schedule.at
    before the release that announces its removal."""
    import ajax.schedule

    with pytest.warns(FutureWarning, match="schedule_value_at"):
        old = ajax.schedule.at
    assert old is schedule_value_at


def test_warmup_cosine_profile():
    sched = warmup_cosine_schedule(
        1.0, warmup_steps=10, total_steps=100, end_value_fraction=0.1
    )
    assert sched(0) == 0.0
    assert jnp.allclose(sched(10), 1.0)
    assert jnp.allclose(sched(100), 0.1)
    assert sched(5) < sched(10) and sched(50) < sched(10) and sched(50) > sched(100)


def test_warmup_cosine_fractions_are_of_the_peak():
    """The start and end values are fractions of the peak, not absolute
    rates: an end value left unscaled would hold a 3e-4 run at 0.1, 333
    times its peak. With peak 3e-4, start fraction 0.5 and end fraction
    0.1: 1.5e-4 at step 0, 3e-4 at the end of the warmup, 3e-5 at the end."""
    sched = warmup_cosine_schedule(
        3e-4,
        warmup_steps=10,
        total_steps=100,
        end_value_fraction=0.1,
        init_value_fraction=0.5,
    )
    # float32 rates: 1e-6 relative is a few last digits.
    np.testing.assert_allclose(sched(0), 1.5e-4, rtol=1e-6)
    np.testing.assert_allclose(sched(10), 3e-4, rtol=1e-6)
    np.testing.assert_allclose(sched(100), 3e-5, rtol=1e-6)


def test_warmup_cosine_validation():
    with pytest.raises(ValueError, match="total_steps"):
        warmup_cosine_schedule(1.0, 0, 0)
    with pytest.raises(ValueError, match="warmup_steps"):
        warmup_cosine_schedule(1.0, 20, 10)
    with pytest.raises(ValueError, match="warmup_steps"):
        warmup_cosine_schedule(1.0, 10, 10)  # no decay step left
