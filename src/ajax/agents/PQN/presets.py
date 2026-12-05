"""PQN's presets (PQN.preset): a reference's settings for a task, in Ajax's
names. docs/algorithms/pqn.md#presets says what each one sets and why."""

from ajax.agents.presets import Preset

# The reference's CartPole and Atari configs; its MinAtar config is the
# defaults. Atari's env settings (frame skip 4, life loss, rewards clipped
# to [-1, 1]) are the env's, not the agent's.
PRESETS = {
    "CartPole": Preset(
        {
            "n_envs": 32,
            "n_steps": 64,
            "epsilon_end": 0.2,
            "epsilon_decay_frac": 0.2,
            "num_minibatches": 16,
            "n_epochs": 4,
            "architecture": ("256", "relu", "256", "relu"),
            "learning_rate": 1e-4,
            "learning_rate_decay": "linear",
            "reward_scale": 0.1,
            "q_lambda": 0.95,
        },
        "mttga/purejaxql@47af6d7 purejaxql/config/alg/pqn_cartpole.yaml:4-20",
    ),
    "Atari": Preset(
        {
            "n_envs": 128,
            "n_steps": 32,
            "epsilon_end": 0.001,
            "epsilon_decay_frac": 0.1,
            "num_minibatches": 32,
            "n_epochs": 2,
            "learning_rate": 2.5e-4,
            "learning_rate_decay": None,
            "reward_scale": 1.0,
            "q_lambda": 0.65,
        },
        "mttga/purejaxql@47af6d7 purejaxql/config/alg/pqn_atari.yaml:4-16",
    ),
}
