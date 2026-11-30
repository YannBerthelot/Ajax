# vwxyzjn/cleanrl (vendored, unmodified subset)

The six scripts in `cleanrl/` and `cleanrl_utils/buffers.py` (with the empty
`cleanrl_utils/__init__.py`), which the off-policy scripts import, are copied
unchanged from [vwxyzjn/cleanrl](https://github.com/vwxyzjn/cleanrl) at commit
`fe8d8a0` (2026-04-20). MIT License, see `LICENSE`.

`benchmarks/speed` runs them as their docs do, `python cleanrl/<script>.py
--env-id ... --total-timesteps ...`, in the uv project
`benchmarks/speed/envs/cleanrl`, to time CleanRL's SAC, TD3 (its JAX version),
PPO, DQN (its JAX version) and PQN.

`dqn_jax_minatar.py`, `ppo_minatar.py` and `pqn_minatar.py` are the speed
comparison's copies of `dqn_jax.py`, `ppo.py` and `pqn.py` for
Breakout-MinAtar, changed only in their network: MinAtar's (Young and Tian,
2019), a 3x3 convolution of 16 channels and 128 units, one network for PPO's
actor and critic as in CleanRL's `ppo_atari.py`, with layer norm for PQN as in
purejaxql's `pqn_minatar.py`. Each says so in its first lines.
