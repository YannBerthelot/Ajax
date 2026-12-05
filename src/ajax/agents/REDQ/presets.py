"""REDQ's presets (REDQ.preset): MBPO's target entropy for each of its five
tasks, in Ajax's names. docs/algorithms/redq.md#presets lists them."""

from ajax.agents.presets import Preset

#: MBPO's per-task target entropies (Janner et al., 2019), each the whole
#: action's: the default of REDQ's official code, here under the ids of
#: brax's versions of those gym MuJoCo tasks.
MBPO_TARGET_ENTROPY = {
    "hopper": -1.0,
    "halfcheetah": -3.0,
    "walker2d": -3.0,
    "ant": -4.0,
    "humanoid": -2.0,
}
# The same target entropies by task, for any of the task's env ids: the
# whole action's over the task's action dimensions (the same in gym, brax
# and gymnasium), as target_entropy_per_dim takes it.
PRESETS = {
    task: Preset(
        {"target_entropy_per_dim": MBPO_TARGET_ENTROPY[brax_id] / action_dimensions},
        "watchernyu/REDQ@7b5d1bf redq/algos/core.py:11-13,"
        " redq/algos/redq_sac.py:33,55-58",
    )
    for task, brax_id, action_dimensions in (
        ("Hopper", "hopper", 3),
        ("HalfCheetah", "halfcheetah", 6),
        ("Walker2d", "walker2d", 6),
        ("Ant", "ant", 8),
        ("Humanoid", "humanoid", 17),
    )
}
