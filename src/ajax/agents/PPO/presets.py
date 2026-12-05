"""PPO's presets (PPO.preset): a reference's settings for a task, in Ajax's
names. docs/algorithms/ppo.md#presets says what each one sets and why."""

from ajax.agents.presets import Preset

PRESETS = {
    # ppo2's Atari config, its rate kept constant as the defaults keep
    # MuJoCo's, the networks shared as its value_network default leaves them.
    # The 8 envs are the PPO paper's actors (Table 5).
    "Atari": Preset(
        {
            "n_envs": 8,
            "n_steps": 128,
            "num_minibatches": 4,
            "n_epochs": 4,
            "actor_learning_rate": 2.5e-4,
            "critic_learning_rate": 2.5e-4,
            "clip_range": 0.1,
            "ent_coef": 0.01,
            "share_encoder": True,
        },
        "openai/baselines@ea25b9e ppo2/defaults.py:15-22",
    ),
    # Stable-Baselines3's PPO defaults, another library's conventions rather
    # than a task. Values equal to Ajax's defaults are written out so that a
    # default changing later leaves the preset as SB3. vf_coef 1.0 is SB3's
    # 0.5 on the whole squared error (Ajax weighs half of it).
    "SB3": Preset(
        {
            "n_steps": 2048,
            "batch_size": 64,
            "n_epochs": 10,
            "actor_learning_rate": 3e-4,
            "critic_learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "clip_value_loss": False,
            "normalize_advantage": True,
            "ent_coef": 0.0,
            "vf_coef": 1.0,
            "max_grad_norm": 0.5,
            "adam_eps": 1e-5,
            "normalize_observations": False,
            "normalize_rewards": False,
        },
        "DLR-RM/stable-baselines3 2.9.0 ppo/ppo.py:84-95, :234-244",
    ),
}
