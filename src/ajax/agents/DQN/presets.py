"""DQN's presets (DQN.preset): a reference's settings for a task, in Ajax's
names. docs/algorithms/dqn.md#presets says what each one sets and why."""

from ajax.agents.presets import Preset

PRESETS = {
    # Mnih et al.'s Atari config: one update every 4 steps after 50,000, the
    # target refreshed every 10,000 steps, so every 2,500 updates. Its
    # epsilon stays at 1 for the 50,000 warm-up steps, then reaches 0.1 a
    # million steps later: here that million is a fraction of its 50M-step
    # run, so a shorter run decays faster. Atari's frame skip and stack,
    # no-op starts and reward clipping are the env's.
    "Atari": Preset(
        {
            "learning_rate": 2.5e-4,
            "gamma": 0.99,
            "buffer_size": 1_000_000,
            "batch_size": 32,
            "learning_starts": 50_000,
            "train_frequency": 4,
            "target_update_interval": 2_500,
            "epsilon_start": 1.0,
            "epsilon_end": 0.1,
            "epsilon_decay_start": 50_000,
            "epsilon_decay_frac": 1_000_000 / 50_000_000,
        },
        "google-deepmind/dqn@9d9b1d1 run_gpu:12-32, NeuralQLearner.lua:341-371",
    )
}
