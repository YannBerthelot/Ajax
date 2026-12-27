"""Evaluations as rows and as a file.

Contract (training guide, "Results as rows"):
- to_records gives one row per member and evaluation, members in the call's
  order (configuration by configuration, each over the seeds), evaluations
  in time order. A row holds the member's seed, its swept values, the
  evaluation's timestep and every other logged name, as plain Python numbers.
- Padding (a timestep of -1, for evaluations a call did not reach) makes
  no row.
- Evaluations without their call's members refuse, as by_configuration does.
- to_frame gives the same rows as a pandas DataFrame, or an ImportError that
  names pandas when it is missing.
- load(save(evaluations)) gives back every array, dtype and member.

Expected rows below are written out by hand from the arrays they come from.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

from ajax.logging.progress import RETURN, TIMESTEP, Evaluations


def labelled(arrays: dict, members: list) -> Evaluations:
    evaluations = Evaluations(arrays)
    evaluations.members = members
    return evaluations


def two_configurations_by_two_seeds() -> Evaluations:
    return labelled(
        {
            RETURN: np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]),
            TIMESTEP: np.array([[10, 20]] * 4, dtype=np.int32),
        },
        [
            {"seed": 1, "lr": 0.1},
            {"seed": 2, "lr": 0.1},
            {"seed": 1, "lr": 0.3},
            {"seed": 2, "lr": 0.3},
        ],
    )


def test_a_sweeps_rows_carry_each_members_seed_and_configuration():
    """Bug caught: rows labelled by position (member 2 taken for seed 2),
    or a configuration's values given to the other configuration's seeds."""
    records = two_configurations_by_two_seeds().to_records()
    assert records == [
        {"seed": 1, "lr": 0.1, TIMESTEP: 10, RETURN: 1.0},
        {"seed": 1, "lr": 0.1, TIMESTEP: 20, RETURN: 2.0},
        {"seed": 2, "lr": 0.1, TIMESTEP: 10, RETURN: 3.0},
        {"seed": 2, "lr": 0.1, TIMESTEP: 20, RETURN: 4.0},
        {"seed": 1, "lr": 0.3, TIMESTEP: 10, RETURN: 5.0},
        {"seed": 1, "lr": 0.3, TIMESTEP: 20, RETURN: 6.0},
        {"seed": 2, "lr": 0.3, TIMESTEP: 10, RETURN: 7.0},
        {"seed": 2, "lr": 0.3, TIMESTEP: 20, RETURN: 8.0},
    ]


def test_the_labels_come_first_and_the_numbers_are_plain_python():
    """Bug caught: NumPy scalars in the rows (json.dumps refuses them), or the
    metrics before the labels, which reads badly in a printed table."""
    first = two_configurations_by_two_seeds().to_records()[0]
    assert list(first) == ["seed", "lr", TIMESTEP, RETURN]
    assert [type(value) for value in first.values()] == [int, float, int, float]


def test_a_single_run_without_a_sweep_has_only_its_seed_as_label():
    """Bug caught: an empty configuration adding columns, or a single seed's
    row axis taken for the evaluations."""
    evaluations = labelled(
        {RETURN: np.array([[1.5, 2.5]]), TIMESTEP: np.array([[100, 200]])},
        [{"seed": 0}],
    )
    assert evaluations.to_records() == [
        {"seed": 0, TIMESTEP: 100, RETURN: 1.5},
        {"seed": 0, TIMESTEP: 200, RETURN: 2.5},
    ]


def test_every_logged_name_becomes_a_column():
    """Bug caught: only the returns exported, losing what an extension logs
    beside them (here JSRL's guide horizon)."""
    evaluations = labelled(
        {
            RETURN: np.array([[1.0]]),
            TIMESTEP: np.array([[8]]),
            "jsrl/horizon": np.array([[4.0]]),
        },
        [{"seed": 3}],
    )
    assert evaluations.to_records() == [
        {"seed": 3, TIMESTEP: 8, RETURN: 1.0, "jsrl/horizon": 4.0}
    ]


def test_padded_evaluations_make_no_row():
    """Bug caught: the -1 timestep and NaN return a call pads unreached
    evaluations with, plotted as a point at step -1."""
    evaluations = labelled(
        {
            RETURN: np.array([[1.0, np.nan]]),
            TIMESTEP: np.array([[50, -1]]),
        },
        [{"seed": 0}],
    )
    assert evaluations.to_records() == [{"seed": 0, TIMESTEP: 50, RETURN: 1.0}]


def test_evaluations_without_members_refuse_to_guess_labels():
    """Bug caught: seeds invented from row positions for evaluations that
    never recorded their call's members."""
    with pytest.raises(ValueError, match="members"):
        Evaluations({RETURN: np.zeros((1, 1)), TIMESTEP: np.ones((1, 1))}).to_records()


def test_the_frame_holds_the_same_rows():
    """Bug caught: a frame whose columns or row order differ from the
    records the guide describes."""
    pandas = pytest.importorskip("pandas")
    evaluations = two_configurations_by_two_seeds()
    frame = evaluations.to_frame()
    assert isinstance(frame, pandas.DataFrame)
    assert frame.to_dict("records") == evaluations.to_records()
    assert list(frame.columns) == ["seed", "lr", TIMESTEP, RETURN]


def test_without_pandas_the_frame_says_what_to_install(monkeypatch):
    """Bug caught: a bare ModuleNotFoundError from deep inside Ajax, which
    does not say that the records need no pandas."""
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match="pip install pandas"):
        two_configurations_by_two_seeds().to_frame()


@pytest.mark.parametrize(
    "evaluations",
    [
        two_configurations_by_two_seeds(),
        labelled(
            {
                RETURN: np.array([[1.0, np.nan]], dtype=np.float32),
                TIMESTEP: np.array([[50, -1]], dtype=np.int32),
                "Train/actor loss": np.array([[0.25, np.nan]], dtype=np.float32),
            },
            [{"seed": 7}],
        ),
    ],
    ids=["sweep", "padded-single-seed"],
)
def test_saved_evaluations_load_back_exactly(evaluations, tmp_path):
    """Bug caught: a file that loses the members (so the rows lose their
    labels), changes a dtype, or mangles a name holding a slash or a space."""
    path = tmp_path / "evaluations.npz"
    evaluations.save(path)
    loaded = Evaluations.load(path)
    assert isinstance(loaded, Evaluations)
    assert sorted(loaded) == sorted(evaluations)
    for name in evaluations:
        assert loaded[name].dtype == np.asarray(evaluations[name]).dtype
        np.testing.assert_array_equal(loaded[name], evaluations[name])
    assert loaded.members == evaluations.members
    assert repr(loaded.to_records()) == repr(evaluations.to_records())
