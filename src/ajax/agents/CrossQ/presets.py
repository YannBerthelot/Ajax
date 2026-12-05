"""CrossQ's presets (CrossQ.preset): the one task the authors' runs set
apart. docs/algorithms/crossq.md#presets lists it."""

from ajax.agents.presets import Preset

# Swimmer discounts at 0.9999, every other task at 0.99.
PRESETS = {
    "Swimmer": Preset(
        {"gamma": 0.9999}, "adityab/CrossQ@a318a26 train.py:200 (Swimmer-v4)"
    )
}
