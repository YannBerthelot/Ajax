"""TD-MPC2's presets (TDMPC2.preset): a reference's settings for a task, in
Ajax's names. docs/algorithms/tdmpc2.md#presets says what each one sets and
why."""

from ajax.agents.presets import Preset

PRESETS = {
    # The only per-task settings in the latest official code: its gym module
    # (Walker2d, HalfCheetah, BipedalWalker, LunarLander) caps the discount at
    # 0.99, to ease comparison with other codebases, and raises rho, since
    # termination always falls at the end of a sequence. Named after the
    # module, so it covers the gymnasium MuJoCo tasks the reference does not
    # list (Hopper among them).
    "MuJoCo": Preset(
        {"discount_max": 0.99, "rho": 0.7},
        "nicklashansen/tdmpc2@eece801 tdmpc2/envs/mujoco.py:57-58",
    )
}
