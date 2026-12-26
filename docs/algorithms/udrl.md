# UDRL

Upside-Down RL turns reinforcement learning into supervised learning. The
policy takes a *command* next to the observation: a return to obtain and a
number of steps to obtain it in. It learns, from its own past experience,
which action led to which outcome, then is asked for outcomes like the best
it has seen.

**Papers:** Srivastava, Shyam, Mutz, Jaśkowski and Schmidhuber, *Training
Agents using Upside-Down Reinforcement Learning*, 2019
([arXiv:1912.02877](https://arxiv.org/abs/1912.02877)), whose algorithm
Ajax runs, as the authors' LunarLander notebook (which the paper links)
implements it; Schmidhuber, *Reinforcement Learning Upside Down: Don't
Predict Rewards -- Just Map Them to Actions*, 2019
([arXiv:1912.02875](https://arxiv.org/abs/1912.02875)), which proposes it.

## When to use it

UDRL has no critic, no value estimate and no discount: it learns only by
supervised steps on the best episodes it has run. Its commands are a return
and a horizon, so it suits episodic tasks, and research on
command-conditioned policies.

| Feature | UDRL |
| --- | --- |
| Discrete actions | yes |
| Continuous actions | yes, a Normal per action, its mean through `tanh`, its samples clipped to the bounds |
| Memory (`memory=`) | no |
| Environments | gymnax, Brax, MuJoCo Playground, Gymnasium |
| Image observations | yes, a CNN encoder (`cnn_image_shape`) |
| Several seeds in one call | yes, `train(seed=[...])` |
| Extension phases | `pretrain`, `optimizer_settings`, `post_update`, `eval_metrics`, `observe`, `actor_loss`, `action`, `transform_action`, `actuate`, `choose_replay_action` ([which extensions run](../guide/compatibility.md)) |
| Resume and checkpoints | yes; a run split by a checkpoint equals the run left whole |

## Example

```python
from ajax import UDRL
from ajax.logging import LoggingConfig

agent = UDRL("CartPole-v1", n_envs=4)
logging = LoggingConfig(log_frequency=51_200, backends=())
state, evaluations = agent.train(seed=[1, 2], n_timesteps=102_400, logging_config=logging)
print(evaluations["Eval/episodic mean reward"])   # the policy, commanded as below
print(evaluations["Train/episodic mean reward"])  # returns of the episodes collected
print(state.command_target_return)                # the return the agent now asks for
```

With a `logging_config`, UDRL evaluates its policy every `log_frequency`
steps on `num_episode_test` episodes. `train` returns the evaluation
(`Eval/episodic mean reward`, `Eval/episodic entropy`,
`Eval/mean episodic length`, and `Eval/commanded return` and
`Eval/commanded horizon`, the command each episode starts from) and the
training metrics of those iterations (`Train/episodic mean reward`,
`Train/actor_loss`, the last training phase's mean loss, `Train/mean_rtg`,
`Train/mean_horizon`, `Train/n_completed_episodes`).

## Key hyperparameters

The defaults are the paper's LunarLander-v2 values (Table 4), as the
authors' notebook sets them.

| Argument | Default | What it does |
| --- | --- | --- |
| `n_envs` | `1` | environments stepped in parallel |
| `n_warm_up_episodes` | `50` | episodes of random actions before the first training phase |
| `n_episodes_per_iter` | `20` | episodes between two training phases |
| `n_updates_per_iter` | `150` | gradient steps per training phase |
| `batch_size` | `768` | samples per gradient step |
| `replay_size` | `600` | the best episodes the replay keeps, by return |
| `command_topk` | `100` | best episodes the commands are read from (the paper's `last_few`) |
| `command_scale_r`, `command_scale_h` | `0.015`, `0.03` | scaling of the command before the network |
| `command_return_max` | `None` | the most return the actor is commanded; the notebook's 300 on LunarLander |
| `command_layer` | `"bilinear"` | how the actor reads the command: `"bilinear"` or `"gated"` fast weights, or `"concat"` |
| `actor_architecture` | `("64", "relu", "128", "relu", "128", "relu")` | hidden layers, the first of them the command's |
| `actor_learning_rate` | `8.7096e-4` | Adam step size (eps `1e-8`) |
| `n_steps` | `16` | steps each env takes between two checks for a training phase |
| `max_grad_norm` | `None` | gradient clipping by global norm |
| `gamma` | `1.0` | discount of the returns-to-go logged as `Train/mean_rtg`, a diagnostic only: commands, statistics and training targets sum rewards undiscounted, as in the paper |
| `normalize_observations`, `normalize_rewards`, `reward_normalization_gamma` | `False`, `False`, `None` | running normalisation; the rewards' divisor is the spread of the return discounted by `reward_normalization_gamma`, `gamma` if None |
| `cnn_image_shape`, `cnn_extra_obs_dim`, `cnn_spec` | `"auto"`, `0`, `None` | convolutional encoder for flat image observations, the features after the image, and the encoder's layers; `"auto"` reads the image an environment declares |
| `episode_length`, `action_repeat` | `None`, `1` | simulator steps per episode and per agent step, on Brax and Playground |
| `expert_policy` | `None` | an expert the rollout runs alongside: a residual policy (`ResidualPolicy`) or gain mode (`ExpertGains`) acts through it and the observation features read it |
| `eval_expert_policy` | `None` | an expert whose return each evaluation logs, which takes no other part in the run |
| `extensions` | `()` | research features (see [Extensions](../guide/extensions.md)) |

## How it works

1. The first `n_warm_up_episodes` episodes act at random, and the replay
   keeps them.
2. Once they have ended (at least one episode, with no warm-up) and after
   every `n_episodes_per_iter` more, a training phase takes
   `n_updates_per_iter` supervised steps. Each sample is an episode drawn
   from the replay, a step drawn in it, the action taken there, and as
   command what actually followed: the reward from that step to the
   episode's end and the steps it took. The loss is the action's negative
   log-likelihood.
3. After each phase, the commands come from the `command_topk` best
   episodes: their mean return M, its spread S and the floor of their mean
   length H. Each episode then starts from a return drawn between M and
   M + S and the horizon H, and its command counts down as reward arrives
   and steps pass.
4. The replay keeps the `replay_size` best episodes by return: a new
   episode tied with the worst kept replaces it.

The actor reads the command through a fast-weight layer (the paper's
Sec. 3 and App. C): `"bilinear"` sets the layer's weights from the command,
`"gated"` multiplies its outputs by a gate of the command. On a vector
observation it is the first hidden layer; after a CNN it is the output
layer, which reads the image's features. Before scaling, the command's
return is capped at `command_return_max` and its horizon kept at least 1,
wherever the actor reads it.

## Defaults and their sources

Where each default comes from. "The paper" is Srivastava et al., 2019;
"the notebook" is the authors' LunarLander notebook (`UpsideDownAgent`).

| Choice | Source |
| --- | --- |
| Learning rate `8.7096e-4`, batches of 768, 150 updates per phase, 50 warm-up episodes, 20 episodes per phase, a replay of 600, the top 100 episodes, command scales 0.015 and 0.03 | the paper's Table 4 (LunarLander-v2), as the notebook's `Config` sets them |
| 64 units in the command's layer, then 128 and 128 | the notebook's `Config` |
| `command_layer` `"bilinear"` | the paper's `fast_net_option` (Table 3), LunarLander's and TakeCover's |
| The warm-up's command `(0, 100)` | the notebook's `warmup_desired_return` and `warmup_step_limit` (its `Config`) |
| The return cap, 300 on LunarLander | the notebook's `ScaledIntent` and `Config.env_max_return`; Sec. 2.2.2 |
| Hidden layers after the command's orthogonal with gain `sqrt(2)`, the command's layer gain 1, biases 0, the output layer at torch's default | the notebook's `ProductNetwork.init_params` |
| torch's Adam at its defaults but the learning rate | the paper's App. E |
| A continuous policy: a Normal per action, its mean through tanh, its log standard deviation through a sigmoid onto `[-6, 2]`, samples clipped to `[-1, 1]` | the paper's App. C.1 |
| The warm-up's random actions | Algorithm 1, line 1; the notebook's `random_sample` |
| Exploratory commands from the top episodes | Sec. 2.2.4; the notebook's `train_step` |
| Evaluation samples discrete actions, takes a continuous action's mean | Algorithm 2, Sec. 2.2.6; the notebook's `_eval` |

## Differences from the reference

From the paper and the authors' notebook:

- **Training phases wait for the end of a tick.** Ajax's loop steps each
  env `n_steps` at a time, and a phase that falls due starts after them.
  With one env and `n_steps=1` the phases fall where the notebook's do;
  otherwise up to `n_steps - 1` steps per env act with the earlier weights
  and command, and with several envs the episodes running at a phase go on
  through it. Every example is relabelled in hindsight, so the data stays
  exact.
- **Continuous actions** are the paper's (App. C.1), which the notebook,
  being discrete, does not implement: their warm-up is uniform in the
  bounds (the paper's "Std. dev. for warmup" is not explained), and their
  output layers start at torch's default, as the notebook's discrete one.
- **Where the paper and its code differ, Ajax follows the code:** the
  return cap and horizon floor apply everywhere, not in evaluation only
  (Sec. 2.2.2); the output layer starts at torch's default, not orthogonal
  (App. E); a sample's horizon counts the drawn step itself (Eq. 4 counts
  the steps after it).

## Notes

- **The replay's memory.** It holds `replay_size + n_envs` episodes, each
  as long as the environment's time limit, whatever their length: on
  MinAtar's images (time limit 1,000) about 1 GB per seed. Lower
  `replay_size` for many seeds on images.
- **Evaluation.** Each evaluated episode starts from M and H, without the
  spread S, and the command counts down as in collection. Discrete actions
  are sampled, as the paper evaluates (Algorithm 2) and the notebook does;
  continuous ones take the mean.
- **Command scaling.** The command enters the network multiplied by
  `command_scale_r` and `command_scale_h`; the replay keeps it unscaled.
- **The notebook** is checked against Ajax's network, command scaling,
  loss and optimiser step by `tests/conformance/test_udrl_notebook.py`.

## Results

The update is the notebook's: from the same weights and batches, the
action probabilities, each update's loss and every parameter after an
update agree with it to float32 rounding
(`tests/conformance/test_udrl_notebook.py`).

The paper's 200 on LunarLander is not reached on average. On Gymnasium's
LunarLander-v3 (whose steps, rewards and episode ends are the paper's
v2's), 20 seeds of 10M steps at the defaults with `command_return_max=300`,
each evaluated on 100 episodes every 50k steps as the paper does:

| Final evaluation over 20 seeds | Return |
| --- | --- |
| Mean (95% bootstrap interval) | 178.1 (145 to 206) |
| Median | 198.5 |
| Seeds above 200 | 10 of 20 |

Two seeds never learned (final returns −1 and −6). Their evaluation
commands about the return of the best episodes in the replay, about 300,
which their policy cannot reach, and their episodes crash early.

The probes (`tests/probing`) train UDRL briefly on tiny environments with
known answers: that it learns from the commands that actually followed,
and that it scales its command alike when training and when evaluating.
[Performance](../guide/performance.md) compares its speed with the other
agents'.

## API

::: ajax.agents.UDRL.UDRL.UDRL
