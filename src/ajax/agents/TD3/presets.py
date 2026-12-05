"""TD3's presets (TD3.preset): a reference's settings for a task, in Ajax's
names. docs/algorithms/td3.md#presets says what each one sets and why."""

from ajax.agents.presets import Preset
from ajax.extensions.expert import ImitationLoss

PRESETS = {
    # TD3+BC on the D4RL datasets, trained with train_offline: the actor's
    # loss is TD3+BC's at alpha 2.5, cloning the dataset's actions, on
    # observations normalised by the dataset's statistics. ImitationLoss
    # says how Ajax's term and normalisation match them.
    "D4RL": Preset(
        {
            "extensions": (ImitationLoss(None, target="replay", alpha=2.5),),
            "normalize_observations": True,
        },
        "sfujim/TD3_BC@8791ad7 TD3_BC.py:76, main.py:56-57,106-107",
    )
}
