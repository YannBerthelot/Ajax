# Train, evaluate, deploy

This page takes an agent from training to acting in a loop of your own:
score the trained policy, watch it play, act with it, and save it.

## Train and evaluate

`train` evaluates the policy every `log_frequency` steps on
`num_episode_test` episodes and returns the results, one row per seed:

```python
from ajax import SAC
from ajax.logging import LoggingConfig

agent = SAC("Pendulum-v1", learning_starts=1_000)
logging = LoggingConfig(log_frequency=1_000, backends=())
state, evaluations = agent.train(seed=[0, 1], n_timesteps=3_000, logging_config=logging)
print(evaluations["Eval/episodic mean reward"])  # seeds x evaluations
```

Afterwards, `agent.evaluate(state, episodes=10)` scores the trained policy
on fresh episodes: a row of returns per seed, so `.mean(axis=1)` is each
seed's score. [Training an agent](training.md) and [Logging](logging.md)
have the details.

### On another environment

A generalisation or robustness study scores the trained policy somewhere
it did not train. `env_params` changes the training environment's
parameters, and `env` takes another environment, by name as the agent's
constructor takes it or as an object:

```python
# Pendulum under 15 m/s² of gravity, in place of the 10 it trained under.
heavier = agent.env_args.env_params.replace(g=15.0)
print(agent.evaluate(state, episodes=10, env_params=heavier).mean(axis=1))

# An environment observing 2 numbers, where the policy reads 3: refused.
try:
    agent.evaluate(state, env="MountainCarContinuous-v0")
except ValueError as refusal:
    print(refusal)
```

The result has the same form as before: a row per seed, or per member of a
[sweep](training.md#hyperparameter-sweeps). Given the training environment
again, `evaluate` returns the numbers it returns without it. The policy
needs observations of the same shape and the same kind and number of
actions; an environment that differs is refused before anything runs. An
environment given by name is built at its own defaults, its episode length
included, with the training action repeat. The policy's actions map onto
that environment's action bounds, as they map onto the training
environment's during training. Brax and Playground tasks take no
`env_params`: pass `env` a task built with other settings.

## Watch the policy

`agent.render(state, path)` runs one fresh episode of a trained policy and
saves it as an animation:

```python
import os
import tempfile

from ajax import PQN

breakout = PQN("Breakout-MinAtar", cnn_image_shape=(10, 10, 4), n_envs=8, n_steps=16)
breakout_state, _ = breakout.train(seed=0, n_timesteps=1_024, logging_config=None)
animation = os.path.join(tempfile.mkdtemp(), "breakout.gif")
breakout.render(breakout_state, animation, max_steps=50)
```

To log the episode next to a run's evaluations, in TensorBoard or W&B, use
`agent.log_episode` ([Logging](logging.md#watching-the-policy)).

The policy acts as in `evaluate`. `seed_index` picks the seed whose policy
plays, `seed` draws the episode's start, and `max_steps` cuts a long
episode short. The file, and what drawing needs beyond Ajax, depend on the
environment:

| Environment | File | Needs |
| --- | --- | --- |
| gymnax: classic control (`CartPole-v1`, `Pendulum-v1`, `Acrobot-v1`, MountainCar) | `.gif`, gymnax's drawing | the `render` extra: `pip install "ajax-rl[render]"` |
| gymnax: MinAtar, `Catch-bsuite`, `Pong-misc`, `PointRobot-misc`, the mazes | `.gif`, gymnax's drawing | nothing more |
| Brax | `.html`, a page showing the episode in three dimensions | nothing; the page loads its viewer from the internet |
| MuJoCo Playground and `mujoco:` tasks | `.gif`, 320 by 240 pixels from the task's default camera | nothing more; without a display, set `MUJOCO_GL=egl` |
| Gymnasium (`gymnasium:` ids) | `.gif` of the environment's own pictures, at the speed it names | what Gymnasium needs to draw it (pygame for classic control: the `render` extra) |
| any other, with `draw=` | `.gif`, 30 pictures a second | nothing more |

Drawing takes time of its own: gymnax's classic-control drawings take about
a tenth of a second a frame on a CPU, so a 500-step CartPole episode takes
about a minute, which `max_steps` shortens.

Another gymnax task, or an environment of your own, has no drawing Ajax
knows, and `render` says so before running anything. Pass it a function
drawing one state:

```python
import jax.numpy as jnp

from ajax import PPO


def draw(env_state):
    """A white dot at the arm's tip, on a 64 by 64 black picture."""
    angles = jnp.cumsum(env_state.angles)
    tip = jnp.stack([jnp.cos(angles).sum(), jnp.sin(angles).sum()]) / env_state.angles.size
    column, row = jnp.round(31.5 + 28 * tip).astype(int)
    return jnp.zeros((64, 64, 3)).at[row, column].set(1.0)


reacher = PPO("Reacher-misc", n_envs=4, n_steps=32)
reacher_state, _ = reacher.train(seed=0, n_timesteps=1_024)
reacher.render(reacher_state, "reacher.gif", draw=draw, max_steps=50)
```

`draw` receives one environment's state, with the environment's own fields
and no leading axis, and returns a `(height, width, 3)` picture: integer
colours from 0 to 255, or floats between 0 and 1.

## Act with the trained policy

`agent.policy(state, seed_index)` returns the policy of one seed. It acts on
the environment's own observations and returns actions in the environment's
units, exactly as the evaluation acts: it normalises the observation as the
agent does, appends the observation features, applies a residual policy or
gain mode and maps the action onto the environment's bounds.

A policy keeps what it needs from one step to the next in a carry: the
memory of a recurrent actor or a world model, a stateful expert's state,
UDRL's command. `reset(n_envs)` starts one, and `act` returns the next:

```python
import gymnax
import jax
import jax.numpy as jnp

env, params = gymnax.make("Pendulum-v1")
n_envs = 4
reset = jax.vmap(env.reset, in_axes=(0, None))
step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))

policy = agent.policy(state, seed_index=0)
carry = policy.reset(n_envs)
key = jax.random.PRNGKey(0)
obs, env_state = reset(jax.random.split(key, n_envs), params)
done = reward = None
returns = jnp.zeros(n_envs)
for _ in range(200):  # one Pendulum episode
    action, carry = policy.act(obs, carry, done, reward)
    key, step_key = jax.random.split(key)
    keys = jax.random.split(step_key, n_envs)
    obs, env_state, reward, terminated, truncated, _ = step(keys, env_state, action, params)
    done = jnp.logical_or(terminated, truncated)
    returns = returns + reward
print(returns)  # one return per environment
```

`act(obs, carry, done, reward, key)` compiles the first time it runs, not
again, and takes:

| Argument | What it is |
| --- | --- |
| `obs` | a batch of observations, one row per environment |
| `done` | True where `obs` starts a new episode, the last action having ended one (gymnax resets the environment itself); the memory, the expert's state, the features and the command restart there. `None`: no episode ended |
| `reward` | what the last action earned. UDRL reads it to count its command down, and so does a policy that observes the previous reward (an off-policy agent with memory); such a policy refuses an `act` after a step without it |
| `key` | the key of the policy's own draws (a world model samples its action); without one, the policy draws its keys from its carry |

## One action at a time

For an agent without memory, `predict` returns one action, without a carry.
It acts as the policy acts at the start of an episode:

```python
action = agent.predict(state, obs[0])  # one observation; a batch works too
print(action)
```

It acts for the first seed; `seed_index` picks another. The action is a JAX
array: a Gymnasium environment's `step` wants `np.asarray(action)`. An
episode in one environment is then a plain loop, each step on a fresh key
split from the last, as JAX has no hidden random state:

```python
single_reset_key, single_key = jax.random.split(jax.random.PRNGKey(1))
single_obs, single_state = env.reset(single_reset_key, params)
episode_return, episode_over = 0.0, False
while not episode_over:
    single_action = agent.predict(state, single_obs)
    single_key, step_key = jax.random.split(single_key)
    single_obs, single_state, single_reward, terminated, truncated, _ = env.step(
        step_key, single_state, single_action, params
    )
    episode_return += float(single_reward)
    episode_over = bool(terminated or truncated)
print(episode_return)
```

An agent whose policy carries memory refuses `predict`, since one call
cannot carry it between steps: a recurrent actor, a world model (DreamerV3,
TD-MPC2), UDRL, an expert or a feature with a state. Use `policy` instead.
For one environment, it is the same loop with a carry and a batch of one:
`obs[None]` adds the batch axis and `actions[0]` removes it.

```python
from ajax import PPO
from ajax.networks.memory import MemoryConfig

memory_agent = PPO(
    "CartPole-v1",
    n_envs=4,
    n_steps=32,
    memory=MemoryConfig(kind="gru", hidden_size=16),
    bptt_length=16,
)
memory_state, _ = memory_agent.train(seed=0, n_timesteps=512, logging_config=None)

cartpole, cartpole_params = gymnax.make("CartPole-v1")
memory_policy = memory_agent.policy(memory_state)
memory_carry = memory_policy.reset(1)  # one environment
reset_key, loop_key = jax.random.split(jax.random.PRNGKey(2))
one_obs, one_state = cartpole.reset(reset_key, cartpole_params)
episode_return, episode_over = 0.0, False
while not episode_over:
    actions, memory_carry = memory_policy.act(one_obs[None], memory_carry)
    loop_key, step_key = jax.random.split(loop_key)
    one_obs, one_state, one_reward, terminated, truncated, _ = cartpole.step(
        step_key, one_state, actions[0], cartpole_params
    )
    episode_return += float(one_reward)
    episode_over = bool(terminated or truncated)
print(episode_return)
```

TDMPC2MultiTask has no policy yet: its planner acts for one task of its
set, and `agent.evaluate` runs it on every task.

## Save and load

`agent.save` writes the state with the agent's class and arguments, and
`ajax.load` builds both again, in this process or another:

```python
import os
import tempfile

import ajax

path = os.path.join(tempfile.mkdtemp(), "sac_pendulum.pkl")
agent.save(state, path)

# Later, in another process: the agent, then its policy.
agent, state = ajax.load(path)
policy = agent.policy(state)
```

The loaded state also resumes training, with `train(initial_state=state)`.
[Checkpoints and resuming](checkpoints.md) says what the file leaves out (a
prebuilt environment, extensions), and how a long run saves itself as it
goes.

## Run the policy without Ajax

`export_policy` turns a trained policy into a self-contained program, its
parameters included, with `jax.export`. Use it to act where Ajax is not
installed: a robot's computer, a service, a colleague's script. Exporting
needs the `export` extra (`pip install "ajax-rl[export]"`, for
`flatbuffers`); loading needs only JAX and `flatbuffers`:

```python
from jax import export

from ajax.export import export_policy

policy_path = os.path.join(tempfile.mkdtemp(), "sac_pendulum.jaxexport")
export_policy(agent, state, policy_path)

# Later, anywhere with JAX installed: no Ajax, no agent.
with open(policy_path, "rb") as file:
    program = export.deserialize(bytearray(file.read()))
observations = jnp.zeros((4, 3))  # a batch of Pendulum observations
actions = program.call(observations)  # as agent.predict(state, observations)
```

The program takes a batch of observations, one row per environment and any
number of rows, and returns the actions `agent.predict` gives, in the
environment's units. `seed_index` picks the seed of a run trained on several.
It runs where it was exported, a CPU here; pass
`platforms=("cpu", "cuda")` to run it on both. A policy that carries memory
from one step to the next (a recurrent actor, a stateful expert, a command,
a world model) is refused, as `agent.predict` refuses it: one call of the
program cannot hand that memory to the next.
