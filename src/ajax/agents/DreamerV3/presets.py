"""DreamerV3's presets (DreamerV3.preset): a reference's settings for a task,
in Ajax's names. docs/algorithms/dreamerv3.md#presets says what each one sets
and why."""

from ajax.agents.presets import Preset

PRESETS = {
    # The reference's DeepMind Control config on proprioceptive observations,
    # with the env's action repeat of 2. Its other domains (Atari, Crafter,
    # DMLab, Procgen, ...) observe images, which Ajax's DreamerV3 does not
    # encode yet.
    "DMC": Preset(
        {"model_size": "12m", "train_ratio": 512, "n_envs": 16, "action_repeat": 2},
        "danijar/dreamerv3@29eb964 dreamerv3/configs.yaml:44,84,232-236",
    )
}
