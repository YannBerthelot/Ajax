"""TQC's presets (TQC.preset): the quantiles each critic drops in the
authors' runs of each task, the paper's Table 6. docs/algorithms/tqc.md#presets
lists them."""

from ajax.agents.presets import Preset

PRESETS = {
    task: Preset(
        {"top_quantiles_to_drop_per_net": dropped},
        "bayesgroup/tqc_pytorch@65114eb README.md:42-48",
    )
    for task, dropped in (
        ("Hopper", 5),
        ("HalfCheetah", 0),
        ("Walker2d", 2),
        ("Ant", 2),
        ("Humanoid", 2),
    )
}
