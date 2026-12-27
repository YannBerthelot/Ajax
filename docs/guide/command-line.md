# The command line

`python -m ajax train` trains an agent without writing a script: one line
for a scheduler job, a quick check or a run someone will want to repeat.
Once Ajax is installed, `ajax` is the same command.

```bash
python -m ajax train PPO CartPole-v1 --steps 100000 --seeds 3 --out runs/ppo-cartpole
```

This trains PPO on CartPole-v1 with seeds 0, 1 and 2, all together, as
`PPO("CartPole-v1").train(seed=[0, 1, 2], n_timesteps=100_000)` does. When it
is done, it prints each seed's mean return at the last evaluation, and the
folder holds two files:

- `config.json`: the agent, the environment, the preset, the settings as you
  gave them, the seeds, the steps and the Ajax version.
- `evaluations.npz`: the run's evaluations, which `Evaluations.load`
  (from `ajax.logging.progress`) reads back.

## Settings and presets

Each `--set key=value` is one of the agent's arguments. Values are read as
Python literals, so `8` is a number, `True` a boolean and `(64, 64)` a
tuple. A value that is not a literal, as `tanh`, stays text. Nothing you
pass is run as code.

```bash
python -m ajax train SAC gymnasium:Hopper-v5 --set n_envs=4 --set gamma=0.98
python -m ajax train PPO CartPole-v1 --preset SB3 --set n_envs=8
```

`--preset` starts from the settings an agent's reference tunes for a task,
and `--set` overrides them. `python -m ajax list` names every agent with its
presets. A misspelt agent, environment, preset or setting stops the command
before training, with a message saying what Ajax has instead.

## From Python

The same command runs from Python, and `agent_from_config` rebuilds the
agent a `config.json` describes, to train it again or to compare runs:

```python
import json
import pathlib

from ajax.cli import agent_from_config, main
from ajax.logging.progress import Evaluations

main([
    "train", "PPO", "CartPole-v1",
    "--steps", "64", "--seeds", "2",
    "--set", "n_envs=2", "--set", "n_steps=16", "--set", "n_epochs=1",
    "--out", "tiny-run",
])
agent = agent_from_config(json.loads(pathlib.Path("tiny-run/config.json").read_text()))
evaluations = Evaluations.load("tiny-run/evaluations.npz")
print(agent.n_envs, evaluations.returns.shape)  # 2 (2, number of evaluations)
```

A tuple in `--set` comes back from `config.json` as a list, since JSON
has no tuples.
