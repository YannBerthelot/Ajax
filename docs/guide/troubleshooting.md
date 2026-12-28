# Troubleshooting

This page collects the problems a first run most often meets, what causes
each one, and what to do. A short [glossary](#glossary) at the end defines
the words the other pages use for a run's settings.

## An extra is missing

Some environments and tools need a package that a plain `pip install ajax-rl`
does not bring ([Extras](../getting-started/installation.md#extras)). The
error then names the extra to install. For Gymnasium's MuJoCo tasks, for
example:

```text
ImportError: HalfCheetah-v5 needs Ajax's gymnasium extra: pip install 'ajax-rl[gymnasium]' (...)
```

A Brax or MuJoCo Playground id without its extra is not found, and the
message ends with the missing packages:

```text
Not installed: Brax (ajax-rl[brax]), MuJoCo Playground (ajax-rl[playground]).
```

Install the extra the message names, then run the script again. A Gymnasium
environment that needs another package (Box2D for LunarLander, for example)
is not covered by Ajax's gymnasium extra; the error says so and quotes
Gymnasium's own install hint.

## The first call takes a while

`train` compiles the whole run, environment included, before the first step.
Compiling takes seconds to tens of seconds, sometimes a few minutes for
the world models, so a short run can spend more time compiling than
training.

A new Python process does not compile again either: `import ajax` points
JAX's compile cache at `~/.cache/ajax/jax_compile_cache`, so a relaunch of
the same script loads its programs from disk. A change of settings, of the
budget or of the shapes is a new program, which compiles from scratch.
[The compile cache](performance.md#the-compile-cache) has the details,
including how to move the cache, turn it off or trim it.

## The GPU is not used

Ajax installs JAX for the CPU. Without the `cuda` extra, JAX runs on the CPU
even on a machine with an NVIDIA GPU. To see which devices JAX uses:

```python
import jax

print(jax.devices())  # a GPU shows as CudaDevice(id=0); CpuDevice(id=0) means the CPU
```

If the list shows only the CPU, install the extra (on Linux):

```bash
pip install "ajax-rl[cuda]"
```

`JAX_PLATFORMS=cpu` or an empty `CUDA_VISIBLE_DEVICES` in the environment
also hides the GPU. A GPU does not speed up every agent: in the timings on
[CPU or GPU](performance.md#cpu-or-gpu), PPO on CheetahRun ran faster on
four CPU cores than on the GPU.

## The agent refuses to build

An agent checks its arguments when it is built, before anything compiles.
The refusals a newcomer meets most often:

| What happened | The message starts with | What to do |
| --- | --- | --- |
| An environment id with a typo | `Environment CartPol-v1 not found in gymnax, brax or MuJoCo Playground. Did you mean 'CartPole-v1', 'Acrobot-v1'?` | Use one of the ids it names, or a prefix it lists: `gymnasium:` for a Gymnasium environment, `mujoco:` for Gymnasium's MuJoCo tasks in JAX, `octax:` for octax's games, `craftax:` and `navix:` for Craftax's and Navix's tasks. |
| An argument from another library | `PPO has no argument 'learning_rate'. Did you mean actor_learning_rate, critic_learning_rate?` | Use the name it suggests; `help(PPO)` lists every argument. |
| An agent for the other kind of actions | `SAC only supports continuous action spaces. This environment's actions are discrete; the agents acting in them: ...` | Pick an agent from the list the message gives. |

An extension that needs something the agent does not provide is refused
the same way, with a message that starts with the agent's name and
"cannot run". The [compatibility table](compatibility.md) shows which extensions each agent
takes.

## Glossary

| Word | What it means |
| --- | --- |
| `n_envs` | The copies of the environment that step together inside each seed. More copies collect more data per iteration ([Parallel environments](training.md#parallel-environments)). |
| `n_timesteps` | The budget of one `train` call, in environment steps summed over the `n_envs` copies ([The budget](training.md#the-budget)). |
| `learning_starts` | For an agent with a replay: the environment steps collected, acting at random, before the first update. A short test run must lower it, or the agent never trains. |
| `train_frequency` | For an agent with a replay: the environment steps between two updates; 1, the default, updates on every iteration. |
| `gradient_steps` | For an agent with a replay: the updates on each iteration that updates, each on its own sampled batch ([Gradient steps](training.md#gradient-steps)). |
| A seed | One independent run, started from its own random key. `train(seed=[0, 1, 2])` trains three seeds at once in one program ([Seeds](training.md#seeds)). |
| A sweep member | One configuration of a hyperparameter sweep with one seed. `train(sweep=...)` trains every member in one program, and `agent.members` lists them ([Hyperparameter sweeps](training.md#hyperparameter-sweeps)). |
| An evaluation | A test of the current policy on a separate copy of the environment, acting deterministically (the mean action, or the most likely one), on `num_episode_test` episodes. Without a `logging_config`, `train` evaluates about ten times ([Evaluation](training.md#evaluation)). |
