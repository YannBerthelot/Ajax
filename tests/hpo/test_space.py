"""Search spaces. Contract: a dimension maps its values onto [0, 1] and
back; a log range is uniform in the logarithm (its midpoint the geometric
mean); a draw lies in its range; split sends what the agent sweeps to one
program and every other choice to a program per value."""

import numpy as np
import pytest

from ajax.hpo import Choice, LogUniform, Uniform
from ajax.hpo.space import draw, from_unit, split, to_unit


def test_a_log_range_is_uniform_in_the_logarithm():
    """Catches a linear map, whose midpoint would be ~5e-4."""
    rate = LogUniform(1e-5, 1e-3)
    assert rate.value(0.5) == pytest.approx(1e-4)
    rng = np.random.default_rng(0)
    values = np.array([c["lr"] for c in draw({"lr": rate}, 4000, rng)])
    # Half below the geometric mean; 4000 draws give a standard error of 0.008.
    assert abs(np.mean(values < 1e-4) - 0.5) < 0.04


def test_values_round_trip_through_the_unit_interval():
    space = {"a": Uniform(-1.0, 3.0), "b": LogUniform(1e-4, 1.0), "c": Choice(8, 16)}
    configurations = draw(space, 20, np.random.default_rng(1))
    for configuration, row in zip(
        configurations, to_unit(space, configurations), strict=False
    ):
        assert np.all((0 <= row) & (row <= 1))
        back = from_unit(space, row)
        assert back["c"] == configuration["c"]
        assert back["a"] == pytest.approx(configuration["a"])
        assert back["b"] == pytest.approx(configuration["b"])


def test_split_keeps_swept_fields_in_one_program():
    """Catches a choice of shapes put in a sweep, which train would refuse
    only after the search started, or a float range given a program per
    value."""
    space = {
        "actor_learning_rate": LogUniform(1e-5, 1e-3),
        "gamma": Choice(0.99, 0.995),
        "batch_size": Choice(64, 256),
    }
    in_program, per_program = split(space, frozenset({"actor_learning_rate", "gamma"}))
    assert in_program == ["actor_learning_rate", "gamma"]
    assert per_program == ["batch_size"]


def test_a_range_over_a_field_no_program_varies_is_refused():
    with pytest.raises(ValueError, match="Choice"):
        split({"batch_size": Uniform(32, 512)}, frozenset())


@pytest.mark.parametrize(
    "build", [lambda: Uniform(1, 1), lambda: LogUniform(0, 1), lambda: Choice(1)]
)
def test_empty_ranges_are_refused(build):
    with pytest.raises(ValueError):
        build()
