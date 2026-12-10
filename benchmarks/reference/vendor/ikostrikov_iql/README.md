# ikostrikov/implicit_q_learning (vendored, unmodified subset)

IQL's learner and the modules it imports (`learner.py`, `common.py`,
`actor.py`, `critic.py`, `value_net.py`, `policy.py`), its training loop
(`train_offline.py`), its dataset (`dataset_utils.py`) and its locomotion
configuration (`configs/mujoco_config.py`) are copied unchanged from
[ikostrikov/implicit_q_learning](https://github.com/ikostrikov/implicit_q_learning)
at commit `09d700248117881a75cb21f0adb95c6c8a694cb2` (2022-01-23), the
authors' code for Kostrikov, Nair and Levine (ICLR 2022). MIT License, see
`LICENSE`.

`benchmarks/reference/conformance_iql.py` runs `learner.py`'s update for
IQL's conformance check (`tests/conformance/test_iql_original.py`), in
`benchmarks/reference/envs/jax_offline`. `train_offline.py` and
`dataset_utils.py` read D4RL's files and are not run; they show the loop
the recorder follows.
