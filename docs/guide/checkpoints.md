# Checkpoints and resuming

A run can stop and continue:

| You want to | Use |
| --- | --- |
| train further in the same script | [`train(initial_state=state)`](#in-the-same-process) |
| keep a trained agent, to act or train with later | [`agent.save` and `ajax.load`](#save-and-load-an-agent) |
| have a long run survive Ctrl-C, a stopped job or a crash | [`train(checkpoint_path=path)`](#saving-as-it-goes-and-on-a-signal) |
| choose yourself when to save and what to run in between | [`save_checkpoint` and `restore_into`](#saving-by-hand) |

Each way, the continued run is the run that never stopped, up to rounding
([What the tests guarantee](#what-the-tests-guarantee)).

## In the same process

`train` returns the whole agent state. Passing it back as `initial_state`
continues the run from its timestep:
[Continuing a run](training.md#continuing-a-run) has an example, and says
how the schedules follow the whole run's horizon.

Pass the same seeds in every call. The state carries each run's random
streams, so a resumed run continues the same whatever seeds the call names:
they only name the runs in the logs and in `agent.members`, and `train`
cannot tell that they changed. A different number of seeds is refused. The
call may reuse the memory of the state you pass in, so read or save what
you need from it first.

## Save and load an agent

`agent.save` writes the state together with the agent's class and its
arguments, and `load` gives both back, so the loading script does not build
the agent again:

```python
import os
import tempfile

import ajax
from ajax import PPO

agent = PPO("CartPole-v1", n_envs=8, n_steps=128, gamma=0.98)
state, _ = agent.train(seed=[0, 1], n_timesteps=2_048)
path = os.path.join(tempfile.mkdtemp(), "ppo_cartpole.pkl")
agent.save(state, path)

# Later, in another process.
agent, state = ajax.load(path)  # or PPO.load(path), which refuses another class's file
print(agent.gamma)  # 0.98
state, _ = agent.train(seed=[0, 1], n_timesteps=2_048, initial_state=state)
```

- **What the file stores.** The state, which `load_checkpoint` and
  `restore_into` read too, and the arguments that are plain values: ids,
  numbers, strings, architectures, a memory configuration.
- **What you pass again.** An argument that is an object or a function (a
  prebuilt environment, extensions, an expert policy, a learning-rate
  schedule, a custom initialiser or loss) is not stored: `load` refuses,
  naming it, until you pass it again, as in
  `ajax.load(path, extensions=(...,))`. Any other argument given to `load`
  replaces the stored one.
- **Options of the original `train` call.** `train_options` goes to the
  0-step `train` call that rebuilds the state
  ([below](#saving-by-hand)).

!!! warning "Load only files you trust"
    A checkpoint is a pickle, and unpickling can run code.

## Saving as it goes, and on a signal

With `checkpoint_path`, a `train` call saves itself as it trains and
survives Ctrl-C (SIGINT) and SIGTERM, which a stopped job or a rebooting
machine sends:

```python
import os
import tempfile

from ajax import SAC

path = os.path.join(tempfile.mkdtemp(), "sac_pendulum.ckpt")
agent = SAC("Pendulum-v1", learning_starts=500)
state, out = agent.train(seed=[0, 1], n_timesteps=2_000, checkpoint_path=path)
print(os.path.exists(path))  # False: the call finished
```

- **Every `checkpoint_every` seconds** of training (15 minutes by default)
  the call saves the state and the evaluations so far at `path` and goes
  on. This is the floor: a kill that leaves no chance to save (SIGKILL, an
  out-of-memory kill, a GPU hang, a power loss) loses only the time since
  the last save. Each save replaces the one file atomically, so saves never
  pile up; while one is written the old file and the new one are both on
  disk for a moment.
- **On a signal** the call saves at once, at the next stop point, and
  raises `ajax.interrupt.TrainingInterrupted`, a `KeyboardInterrupt`, so the
  script stops there rather than taking a half run for its result. A second
  signal stops at once and saves nothing.
- **Run the same script again**: the call finds the file, resumes, returns
  what the call would have returned uninterrupted and removes the file.

The call can stop about once a second (`ajax.interrupt.PIECE_SECONDS`), even
in a run without evaluations: it trains in short pieces, whose length it
chooses from a first timing and stores with the state. The evaluations stay
on their steps.

The resumed run takes the same ticks, random keys and evaluation points as
the uninterrupted one, so it is the same run up to float32 rounding
([below](#what-the-tests-guarantee)).

The call must be made again with the same arguments; a file from another
call (other seeds, sweep or length), another agent's arguments or other
evaluations (`num_episode_test`, `log_frequency`,
`evaluate_last_fifth_only`) is refused, naming each
difference. Only `replay_final_share` and `replay_on_host`, which decide
where and how the replay keeps its rows, may change. Arguments that are
objects or functions (extensions, a
schedule, a prebuilt environment) cannot be stored, so they are not
compared: pass them again unchanged. `checkpoint_path` takes no
`runs_at_once`, `devices` or Gymnasium environment, whose members train
apart and would stop apart, and no APG, which trains in one program.
Under the default logging the evaluations stay where the uninterrupted call
puts them, under one printer. Logging backends file each part of the call
after a periodic save or a resume under new run ids; the evaluations `train`
returns are joined whole.

## Saving by hand

`ajax.checkpoint` has four functions:

| Function | What it does |
| --- | --- |
| `save_checkpoint(state, path)` | writes the state's arrays and counters to `path`, atomically: a crash mid-write leaves the previous file intact |
| `load_checkpoint(agent, path, **train_options)` | loads `path` into `agent`, an agent built with the same arguments: `restore_into` on a 0-step `train` call of as many seeds as the file holds, given `train_options` |
| `restore_into(skeleton, path)` | loads `path` into `skeleton`, a fresh state of the same agent |
| `checkpoint_exists(path)` | whether a file exists at `path` |

A checkpoint stores data only. The optimisers' update rules and the
networks' functions are code, not data: they come from the skeleton, the
state an identically configured agent builds with a 0-step `train` call.
That call takes the run's `train` options, since an update rule may depend
on them, as APG's learning-rate schedule does ([below](#things-to-know)).
`load_checkpoint` passes on the options you give it; without any, it serves
a run trained with `train`'s defaults, and a policy to act with
([Train, evaluate, deploy](deploy.md)). The agent may be a new instance in a
new process.

A run that saves a checkpoint after each chunk of training, and picks up
from the last one when restarted:

```python
import os
import tempfile

from ajax import SAC
from ajax.checkpoint import checkpoint_exists, restore_into, save_checkpoint

path = os.path.join(tempfile.mkdtemp(), "sac_pendulum.pkl")
seeds, chunk, total = [0, 1], 1_000, 2_000

agent = SAC("Pendulum-v1", learning_starts=500)
# The skeleton: init only, with the run's options.
state, _ = agent.train(seed=seeds, n_timesteps=0, total_timesteps=total)
if checkpoint_exists(path):
    state = restore_into(state, path)

done = int(state.collector_state.timestep[0])
while done < total:
    state, _ = agent.train(
        seed=seeds,
        n_timesteps=min(chunk, total - done),
        initial_state=state,
        total_timesteps=total,  # the schedules run over the whole run
    )
    save_checkpoint(state, path)
    done = int(state.collector_state.timestep[0])
print(state.collector_state.timestep)  # [2000 2000]
```

Arrays of 16 MiB or more, such as a large replay, are stored after the
pickle stream, and a restore copies each one once, from the file to where
the state keeps it: a resume holds no second copy of the replay.

## What a resume keeps

Everything in the state: the network parameters, the optimisers' moments
and step counts, the replay buffer, each environment copy where it stood
(in the middle of an episode, if it was), the observation and reward
statistics, the memory carries, a stateful expert's state, the random keys,
the extensions' states and the counters. Because the counters come back,
the evaluations keep their cadence, each from the key of its own count: a
run split in two logs and evaluates at the same steps, on the same
episodes, as the run left whole.

Schedules continue rather than restart, and run to the horizon
`total_timesteps`: pass the whole run's to every call, as the loop above
does.

## Things to know

- **The seeds must stand at the same timestep.** A state whose seeds
  disagree on the timestep cannot be resumed and raises an error.
- **On-policy agents train whole rollouts.** PPO, APO, REINFORCE and PQN
  train the whole rollouts (`n_envs x n_steps` steps) a call's
  `n_timesteps` holds, at least one. A run split into calls of whole
  rollouts ends where one call does; otherwise it may end elsewhere
  ([The budget](training.md#the-budget)).
- **A resumed call logs as new runs.** Each `train` call opens a run per
  seed with a new run id, so a run made of two calls leaves two TensorBoard
  folders (or W&B runs) per seed; their steps continue, and each run's
  `config.json` records its seed.
- **APG restarts its optimiser on a resume** by default, which its staged
  curriculum relies on: its learning-rate schedule then spans each call.
  Pass `reset_optimizer_on_resume=False` to `train` to keep it. The kept
  optimiser runs the schedule it was built with, by the run's first call or
  the skeleton: give that call `reset_optimizer_on_resume=False` and the
  run's `total_timesteps` too, and the schedule spans the run.
- **Checkpoints follow the code.** A checkpoint restores into the state
  layout of the Ajax version that loads it. When a layout changes, Ajax
  converts older checkpoints for a while, then drops the conversion; a file
  it cannot convert raises, naming what differs.

## What the tests guarantee

The resume tests train a run in one call and again in two. Between the two
calls they save the state, restore it into a new agent's skeleton, and
continue from it on that new agent; then they compare the two end states:

| Agents | Check |
| --- | --- |
| DAgger, SAC, ASAC, RVI-SAC, REDQ, TD3, TQC, CrossQ, IQL, AVG, APO, PPO, REINFORCE, DQN, PQN, UDRL | every array of the final state equal, to a relative 1e-5 (CrossQ to an absolute 1e-4), with every normalisation the agent takes switched on and every call told the run's horizon; once more with a GRU memory for the agents that take one |
| APG | the same, with and without memory; with memory, the optimiser kept and a warm-up cosine learning rate |
| DreamerV3, TDMPC2, TDMPC2MultiTask | the same, in their own test files |
| TD-JEPA, FB | the same arrays, the state passed back in the same process |

For SAC, DQN, PPO and PQN they also check that the two halves log and
evaluate at exactly the steps the whole run does.

The tolerance is there because two programs compiled apart may round
differently, and on physics tasks that rounding can grow. Until 0.9.0 a
resumed call was such a program: PPO on HumanoidWalk, paused once on a CPU,
ended with different weights from the unbroken run, and so did PPO on
CheetahRun on a GPU, each a valid run, but not the same run. Since 0.9.0 a
resumed call runs the fresh run's program, and SAC's split runs on Hopper
match bit for bit; those two PPO runs have not been repeated. On a GPU,
`XLA_FLAGS=--xla_gpu_deterministic_ops=true` removed the gap on both.

??? note "The older checkpoints that restore today"
    - A replay saved by 0.8.0, whose rows each stored `next_obs`, or whose
      0/1 images took a byte a cell: it moves to the layout the agent keeps
      now, its rows reading back the same.
    - A replay buffer saved before it stored each row's next observation
      (`next_obs`, or the environment's own `raw_next_obs`): the field is
      rebuilt from the following row, which is what that replay read then.
    - A replay buffer saved with the raw observations and expert flags in a
      run without an expert, from before the buffer kept them only for an
      expert: it keeps them, and the resumed run keeps writing them.
    - A state saved before a field that the new layout leaves empty existed:
      the field is restored empty. A missing field that holds data is a
      mismatch and still raises.
    - A state saved before its class gained a field it lists in
      `added_fields`: the field comes back as NaN, or -1 in an integer
      field, since the run that saved the state never computed it.
    - An APG state saved before its transformer memory cached keys and
      values: its actor carry holds only the zero carry that rollouts start
      from, so the agent's own carry replaces it.
    - A replay saved with another observation rounding than the agent's
      (`replay_obs_decimals`, `replay_obs_float16`, `replay_obs_clip`) is
      refused; `restore_into(skeleton, path, replay_rounding_change=True)`
      converts its observations to the agent's rounding.
    - A transformer or mamba memory saved before the memory cores ended
      with a final LayerNorm (`ln_f`) is refused; it restores into an agent
      built with `memory=MemoryConfig(..., final_norm=False)`. An APG
      Controller's parameters also map onto the new network with
      `ajax.agents.APG.networks.controller_params_with_final_norm`, which
      maps the parameters only, so the optimiser restarts.
    - A PPO state whose actor computes its log-std from the observation (a
      Dense head), PPO's default before it learned one log-std per action
      dimension, is refused; it restores into an agent built with
      `log_std_state_independent=False` and `log_std_init=-1.0`.
    - An on-policy agent's state saved while its observation statistics
      lived in the environment's normaliser: they move to the collector (a
      gymnax run's statistics, one set per copy, merged into one), and a
      Brax state gets its raw observation back.
    - A saved field that the new layout lacks and does not list as removed
      is a mismatch and still raises: a UDRL state saved before 0.8.0, whose
      replay held segments, is one.
    - A PPO's or an APO's optimiser state saved when each network's
      optimiser clipped its own gradient (`max_grad_norm`), before they took
      their reference codes' one clip over both networks: the clip holds no
      data, so the moments and step counts are kept. Another agent's is
      refused.
    - An optimiser state saved with one Adam moment array per parameter
      array, from before the optimisers held each moment as one vector over
      every parameter: the arrays are joined into that vector, every moment
      and step count kept. A state missing a parameter's moment is refused.
    - A state saved before collection drew on its own stream of keys
      (checkpoint format 2): its collector's key restarts from one derived
      from the updates' key, since the one it held was an ancestor of the
      updates' key and would hand out keys they had already drawn.
    - A state saved before environment resets were keyed by episode
      (checkpoint format 3) holds no episode counters and is refused for an
      agent whose environments key their resets: it restores into one built
      with episode keys off (`build_env_from_id(env_id, ...,
      episode_keys=False)`, or
      `ajax.environments.create.with_episode_keys(env, on=False)` for an
      environment you built).
