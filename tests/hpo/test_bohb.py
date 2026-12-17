"""BOHB's proposals (Falkner et al., ICML 2018, Algorithm 2).

Contract: with too few scores (under d + 3 on every budget) a proposal is
uniform; past that, model draws favour the region of the best scores, read
on the largest budget with enough of them. Seeded, so the checks are
deterministic; the bounds hold with a wide margin (uniform draws on [0, 1]
lie 0.26 from 0.8 at the median).
"""

import numpy as np

from ajax.hpo import BOHB, Choice, Uniform


def observed(space, budget, centre, n=30, seed=0):
    """BOHB having seen n uniform draws scored by closeness to centre."""
    model = BOHB(space, seed=seed, random_fraction=0.0)
    rng = np.random.default_rng(seed)
    for x in rng.random(n):
        model.observe(budget, {"x": x}, -((x - centre) ** 2))
    return model


def test_model_draws_gather_where_the_scores_are_best():
    """Catches a ratio turned over (g / l), or good and bad swapped."""
    model = observed({"x": Uniform(0.0, 1.0)}, 100, centre=0.8)
    proposals = np.array([c["x"] for c in model.propose(50)])
    assert np.median(np.abs(proposals - 0.8)) < 0.1


def test_the_model_reads_the_largest_budget_with_enough_scores():
    """Catches modelling the first rung, whose ranks are the least reliable."""
    model = observed({"x": Uniform(0.0, 1.0)}, 100, centre=0.8)
    for x in np.random.default_rng(1).random(30):
        model.observe(10, {"x": x}, -((x - 0.2) ** 2))
    proposals = np.array([c["x"] for c in model.propose(50)])
    assert np.median(np.abs(proposals - 0.8)) < 0.1


def test_too_few_scores_give_uniform_draws():
    """d + 3 = 4 scores are needed for a model in one dimension."""
    model = observed({"x": Uniform(0.0, 1.0)}, 100, centre=0.8, n=3)
    proposals = np.array([c["x"] for c in model.propose(400)])
    assert abs(np.mean(proposals < 0.5) - 0.5) < 0.08


def test_choices_favour_the_best_scoring_value():
    model = BOHB({"width": Choice(64, 128, 256)}, seed=0, random_fraction=0.0)
    for i in range(30):
        width = (64, 128, 256)[i % 3]
        model.observe(100, {"width": width}, float(width == 256))
    picks = [c["width"] for c in model.propose(60)]
    assert picks.count(256) > 40
