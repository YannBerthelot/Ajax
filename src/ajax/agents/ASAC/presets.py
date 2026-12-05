"""ASAC's presets (ASAC.preset): the authors' tuned settings for each
Gymnasium v5 task, in Ajax's names. docs/algorithms/asac.md#presets lists
them."""

from ajax.agents.presets import Preset

# The four settings the authors vary across tasks; their temperature is
# 1 / beta. Swimmer-v3's config is not here: Ajax runs v5, and v3's
# averaged critics have no field.
TUNED_TASKS = (
    # task, beta, tau_theta, learning_starts, buffer_size
    ("Ant", 5, 0.005, 10_000, 1_000_000),
    ("HalfCheetah", 5, 0.005, 10_000, 1_000_000),
    ("Hopper", 5, 0.001, 10_000, 1_000_000),
    ("Humanoid", 20, 0.001, 10_000, 1_000_000),
    ("InvertedDoublePendulum", 5, 0.001, 0, 1_000_000),
    ("InvertedPendulum", 5, 0.005, 0, 1_000_000),
    ("Pusher", 5, 0.005, 10_000, 1_000_000),
    ("Reacher", 5, 0.005, 10_000, 100_000),
    ("Swimmer", 20, 0.005, 10_000, 1_000_000),
    ("Walker2d", 5, 0.0005, 10_000, 1_000_000),
)
PRESETS = {
    task: Preset(
        {
            "alpha_init": 1 / beta,
            "tau_theta": tau_theta,
            "learning_starts": learning_starts,
            "buffer_size": buffer_size,
        },
        f"BobMak/asac@4b68862 hparams/{task}-v5/asac.yaml:3,5,9,12",
    )
    for task, beta, tau_theta, learning_starts, buffer_size in TUNED_TASKS
}
