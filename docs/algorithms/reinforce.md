# REINFORCE

REINFORCE is the plain policy gradient. It runs the policy, then makes every
action it took more likely in proportion to how well things went after it.
Each rollout gives one gradient step and is discarded. By default it
subtracts a learned value from the returns (a baseline), which lowers the
variance of its gradient without biasing it.

**Paper:** Williams, *Simple statistical gradient-following algorithms for
connectionist reinforcement learning*, Machine Learning 8, 1992. Ajax
follows Spinning Up's Vanilla Policy Gradient (`openai/spinningup` at
`038665d`, `spinup/algos/pytorch/vpg/vpg.py`), which adds GAE to Williams's
learned baseline, and its reward-to-go example (`2_rtg_pg.py`) for the
version without a baseline.

## When to use it

REINFORCE is the simplest on-policy method, and the one the others build
on: a baseline to compare against, or a starting point for teaching.
[PPO](ppo.md), which takes several steps on each rollout, learns faster.

| Feature | REINFORCE |
| --- | --- |
| Discrete actions | yes |
| Continuous actions | yes, a Gaussian, clipped and mapped onto the environment's bounds |
| Memory (`memory=`) | no |
| Environments | gymnax, Brax, MuJoCo Playground, Gymnasium (`"gymnasium:"`) |
| Image observations | no |
| Several seeds in one call | yes, `train(seed=[...])` |
| Extension phases | `pretrain`, `optimizer_settings`, `network_settings`, `action_noise_key`, `post_update`, `eval_metrics`, `observe`, `action`, `eval_action`, `track_memory` ([which extensions run](../guide/compatibility.md)) |
| Resume and checkpoints | yes; a run split by a checkpoint equals the run left whole |

## Example

```python
from ajax import REINFORCE
from ajax.logging import LoggingConfig

agent = REINFORCE("CartPole-v1")
logging = LoggingConfig(log_frequency=8_000, backends=())
state, evaluations = agent.train(seed=[1, 2], n_timesteps=16_000, logging_config=logging)
print(evaluations["Eval/episodic mean reward"])

# Spinning Up's plain version: reward-to-go weights, no baseline
# (Presets, in Training).
plain = REINFORCE.preset("rtg_pg", "CartPole-v1")
```

This budget shows the calls; CartPole takes longer to learn.

## Key hyperparameters

The defaults are those of Spinning Up's `vpg()`.

| Argument | Default | What it does |
| --- | --- | --- |
| `n_envs` | `1` | environments stepped in parallel |
| `n_steps` | `4000` | steps per environment in each rollout |
| `baseline` | `True` | subtract a learned value V(s) (GAE); False weights each step by its reward-to-go alone |
| `gamma` | `0.99` | discount |
| `gae_lambda` | `0.97` | GAE's lambda, with a baseline |
| `actor_learning_rate` | `3e-4` | the policy's Adam step size |
| `critic_learning_rate` | `1e-3` | the critic's Adam step size |
| `value_steps` | `80` | full-batch Adam steps of the critic per rollout |
| `normalize_advantage` | `True` | standardise the advantages over the rollout |
| `actor_architecture`, `critic_architecture` | `("64", "tanh", "64", "tanh")` | hidden layers |
| `max_grad_norm` | `None` | clips each network's gradient to this global norm |
| `action_units` | `"unit"` | `"env"` clips a continuous sample to the box in the environment's units, `"unit"` to `[-1, 1]` mapped onto it ([Actions](../guide/environments.md#actions)) |
| `normalize_observations`, `normalize_rewards` | `False` | running normalisation |
| `episode_length`, `action_repeat` | `None`, `1` | simulator steps per episode and per agent step, on Brax and Playground; `None` is 1,000 steps, or a `mujoco:` task's own time limit ([Environments](../guide/environments.md#brax-and-playground)) |
| `extensions` | `()` | research features (see [Extensions](../guide/extensions.md)) |

There is no `n_epochs` or `num_minibatches` argument: a second pass over a
rollout would no longer follow the policy that collected it.

## Presets

`REINFORCE.preset("rtg_pg", env_id)` is Spinning Up's reward-to-go policy
gradient (`spinup/examples/pytorch/pg_math/2_rtg_pg.py:24-55`;
[Presets](../guide/training.md#presets)): no baseline and no normalisation,
undiscounted returns (`gamma=1`), rollouts of 5,000 steps, one hidden layer
of 32 `tanh` units, and Adam at `1e-2`.

## How it works

Each update:

1. **Returns.** For every step, the discounted sum of the rewards from that
   step to the end of its episode (the reward-to-go). Where the episode was
   cut rather than ended (the rollout's last step, a time limit), the
   critic's value of the next state stands in for the rewards that are
   missing.
2. **Advantages.** With a baseline, GAE with `gae_lambda` on the critic's
   values; without, the reward-to-go itself. They are standardised over the
   rollout.
3. **Policy step.** One Adam step down `-mean(log pi(a_t | s_t) A_t)`.
4. **Critic steps.** With a baseline, `value_steps` Adam steps down the
   squared error between V(s_t) and the returns, all on the whole rollout.

Both steps read the advantages and returns computed before either moves.

## Defaults and their sources

Where each default comes from. Paths are in openai/spinningup at
`038665d`, under `spinup/`; `vpg.py` and `core.py` are in
`algos/pytorch/vpg/`.

| Choice | Source |
| --- | --- |
| 4,000 steps per update from one environment, `gamma` 0.99, `lambda` 0.97, `max_ep_len` 1,000 | `vpg.py:88-90` (`vpg()`'s defaults) |
| Separate 64-64 tanh networks, torch's `nn.Linear` initialisation | `core.py:111-124` |
| The Gaussian's log-std, one learned parameter per action dimension starting at -0.5 | `core.py:84` |
| Advantages normalised over the rollout | `vpg.py:80-81` |
| Returns bootstrapped where an episode is cut (`finish_path`) | `vpg.py:42-68` |
| The policy loss `-mean log pi A` | `vpg.py:211-216` |
| The value loss, the squared error with no 1/2 | `vpg.py:226-228` |
| Adam at `3e-4` (policy) and `1e-3` (critic), torch's epsilon `1e-8`, no clipping | `vpg.py:88-90, :231-232` |
| One full-batch policy step, then 80 of the critic (`train_v_iters`), both on the returns computed before either moves | `vpg.py:237-259` |
| Without a baseline, the reward-to-go stopped at every episode end | `examples/pytorch/pg_math/2_rtg_pg.py:17-22` |
| The `rtg_pg` preset: one 32-unit tanh layer, Adam at `1e-2`, batches of 5,000 steps | `examples/pytorch/pg_math/2_rtg_pg.py:24-25, :38, :55` |

## Differences from the reference

- **Episodes cut by the rollout, without a baseline.** Spinning Up's
  reward-to-go example collects whole episodes only. Ajax's rollout has a
  fixed length, so the last episode of each environment is usually cut,
  and without a critic its steps get no gradient. Make `n_steps` several
  episode lengths long, or a large share of each rollout is skipped
  (`policy/weighted_fraction` logs the share used).
- **Advantages.** They are divided by their standard deviation plus
  `1e-8`, so a rollout of equal advantages stays finite; the reference
  divides by the bare deviation.
- **Logs.** The logged `policy/approx_kl` is the one policy step's; the
  reference logs it before the step, where it is 0.
- **Processes.** The reference's command line runs 4 processes of 1,000
  steps; `n_envs=4, n_steps=1000` reproduces it.

## Notes

- **Time limits.** With a baseline, a time limit bootstraps from the critic
  as Spinning Up's VPG does at its `max_ep_len`. Without one, it ends the
  return, as in Spinning Up's example.
- **Initialisation.** Every layer starts as torch's `nn.Linear`, kernel and
  bias uniform in `±1/sqrt(fan_in)`, and the continuous policy's log
  standard deviation, one learned value per action dimension, starts at
  -0.5, as in the reference.
- **Optimiser.** Two Adams with torch's epsilon `1e-8`, and no gradient
  clipping, as in the reference.

## Results

The [reproduction results](../reproduction/results.md) set REINFORCE beside
Spinning Up's VPG. On CartPole, over 200,000 steps and 96 seeds, Ajax's
final returns are similar to the reference's (within ±25). On Pendulum
neither learns at that budget, and the comparison is inconclusive. A
conformance check (`tests/conformance/test_reinforce_spinup.py`) compares
`vpg()`'s first two updates with Ajax's from the same state and rollout, to
within float32 rounding.

## API

::: ajax.agents.REINFORCE.REINFORCE.REINFORCE
