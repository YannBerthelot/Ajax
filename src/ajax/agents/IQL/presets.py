"""IQL's presets (IQL.preset): a reference's settings for a task, in Ajax's
names. docs/algorithms/iql.md#presets says what each one sets and why."""

from ajax.agents.presets import Preset

PRESETS = {
    # The reference's AntMaze config; its locomotion config is the defaults.
    # Its preprocessing of the datasets is not here: AntMaze's rewards minus
    # 1 have no field, and the locomotion rewards' scale, 1000 over the
    # dataset's range of returns, is reward_scale computed from each
    # dataset, not a constant of the task.
    "AntMaze": Preset(
        {"expectile": 0.9, "temperature": 10.0},
        "ikostrikov/implicit_q_learning@09d7002 configs/antmaze_config.py:15-16",
    )
}
