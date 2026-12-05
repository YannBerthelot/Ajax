"""REINFORCE's presets (REINFORCE.preset): a reference's settings for a
task, in Ajax's names. docs/algorithms/reinforce.md#presets says what each
one sets and why."""

from ajax.agents.presets import Preset

PRESETS = {
    # Spinning Up's plain reward-to-go policy gradient: one 32-unit tanh
    # layer, Adam at 1e-2, batches of 5000 steps, undiscounted reward-to-go
    # weights, no baseline and no normalisation.
    "rtg_pg": Preset(
        {
            "baseline": False,
            "normalize_advantage": False,
            "gamma": 1.0,
            "n_steps": 5000,
            "actor_architecture": ("32", "tanh"),
            "actor_learning_rate": 1e-2,
        },
        "openai/spinningup@038665d spinup/examples/pytorch/pg_math/2_rtg_pg.py:24-55",
    ),
}
