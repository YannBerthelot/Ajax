# DAgger

DAgger learns to imitate an expert, with no reward and no critic. The
agent lets the expert act at first, then acts itself. Whoever acts, every
state it reaches is labelled with the action the expert would take there,
and the policy is fitted to all the labels gathered so far.

**Paper:** Ross, Gordon and Bagnell, *A Reduction of Imitation Learning and
Structured Prediction to No-Regret Online Learning*, AISTATS 2011
([arXiv:1011.0686](https://arxiv.org/abs/1011.0686)), Algorithm 3.1. The
authors released no code. The defaults follow the paper and
HumanCompatibleAI/imitation at `e5ef188`
(`src/imitation/algorithms/dagger.py` and `bc.py`).

## When to use it

Use DAgger when you can query an expert, such as a controller, and want a
policy that acts like it. Copying only the expert's own
trajectories (behaviour cloning) never shows the policy the states its own
mistakes lead to; DAgger collects exactly those. To improve on the expert
with a reward, see [below](#dagger-and-imitationloss).

| Feature | DAgger |
| --- | --- |
| Discrete actions | yes; the expert returns its action index as an integer `(n, 1)` column |
| Continuous actions | yes; the policy's actions are clipped to `[-1, 1]` and mapped onto the environment's bounds |
| Stateful experts | yes; their state is tracked along each trajectory |
| Memory (`memory=`) | no |
| Environments | gymnax, Brax, MuJoCo Playground, Gymnasium (`"gymnasium:"`) |
| Several seeds in one call | yes, `train(seed=[...])` |
| Offline training | yes, `train_offline` ([Training](../guide/training.md#training-offline)) |
| Extension phases | `pretrain`, `optimizer_settings`, `post_update`, `eval_metrics`, `observe`, `actor_loss`, `action`, `eval_action`, `track_memory` ([which extensions run](../guide/compatibility.md)) |
| Resume and checkpoints | yes; a run split by a checkpoint equals the run left whole |

## Example

```python
import jax.numpy as jnp

from ajax import DAgger
from ajax.logging import LoggingConfig


def pd_expert(obs):
    """A PD controller on Pendulum's raw observation [cos θ, sin θ, θ̇]."""
    theta = jnp.arctan2(obs[..., 1], obs[..., 0])
    return jnp.clip(-(2.0 * theta + 0.5 * obs[..., 2]), -2.0, 2.0)[..., None]


agent = DAgger("Pendulum-v1", expert_policy=pd_expert, n_envs=2)
logging = LoggingConfig(log_frequency=1_000, backends=())
state, evaluations = agent.train(seed=[1, 2], n_timesteps=2_000, logging_config=logging)
print(evaluations["Eval/episodic mean reward"])         # the policy's return
print(evaluations["Eval/episodic mean expert reward"])  # the expert's, same episodes
```

Evaluations log the policy's return, the expert's on the same episodes
(`Eval/episodic mean expert reward`), their difference (`Eval/expert bias`),
the fitting loss (`policy/imitation_loss`), the iteration's mixing
probability (`dagger/beta`) and the share of environments the expert drove
at the last step (`dagger/expert_frac`).

## Key hyperparameters

| Argument | Default | What it does |
| --- | --- | --- |
| `expert_policy` | required | the expert to imitate, as in [Expert guidance](../guide/expert-guidance.md#the-expert) |
| `eval_expert_policy` | `None` | another expert whose return each evaluation logs in place of `expert_policy`'s |
| `beta_schedule` | `LinearBetaSchedule(15)` | the expert's probability of acting in iteration `i`, falling linearly from 1 to 0 over 15 iterations; `ExponentialBetaSchedule(decay)` gives `beta_i = decay ** (i - 1)` |
| `iteration_steps` | `500` | timesteps (over all environments) per iteration |
| `fit` | `IterationFit(epochs=4, entropy_weight=1e-3)` | how the policy fits the labels: 4 epochs over the whole replay at each iteration's end; `OnlineFit()`, one gradient step per environment step (see below) |
| `n_envs` | `1` | environments stepped in parallel |
| `buffer_size` | `1_000_000` | labelled states kept |
| `batch_size` | `32` | labelled states per gradient step (a minibatch of an epoch, for `IterationFit`) |
| `actor_learning_rate` | `1e-3` | Adam step size (eps 1e-8, torch's) |
| `actor_architecture` | `("32", "tanh", "32", "tanh")` | hidden layers |
| `max_grad_norm` | `None` | gradient clipping by global norm |
| `normalize_observations` | `False` | running observation normalisation |
| `episode_length`, `action_repeat` | `None`, `1` | simulator steps per episode and per agent step, on Brax and Playground; `None` is 1,000 steps, or a `mujoco:` task's own time limit ([Environments](../guide/environments.md#brax-and-playground)) |
| `extensions` | `()` | research features (see [Extensions](../guide/extensions.md)) |

## How it works

At each step, each environment executes the expert's action with
probability `beta_i`, and the policy's action otherwise: per environment
and per step, as the reference's collector mixes them. The replay keeps
every visited state with the expert's action there, whoever acted. It is
the paper's aggregated dataset D.

The policy fits D as the reference code does (`fit=IterationFit()`, the
default). At the end of each iteration, it makes 4 passes (epochs) over
every state the replay holds. Each pass shuffles the states and takes one
gradient step per minibatch of `batch_size`, dropping a short last one. The
policy is a Gaussian, whose mean comes from the network and whose standard
deviation is one learned parameter per action dimension, starting at 1. A
categorical policy takes discrete actions. The loss is the negative
log-likelihood of the expert's action minus 0.001 times the policy's entropy
(`entropy_weight`). The policy acts by sampling; evaluations use its mean,
or its most likely action. Adam keeps its state from one fit to the next.
The network starts as the reference's (SB3's `ActorCriticPolicy`): hidden
layers orthogonal with gain √2, the output layer with gain 0.01.

`fit=OnlineFit()` is an online learner instead. Once the replay holds a
batch, each collection step (one step of all `n_envs` environments) makes
one gradient step on a replay batch. The policy is deterministic,
tanh-bounded for continuous actions, and acts with that action. The loss is
the squared error between the policy's action and the expert's (both in
`[-1, 1]`), or the cross-entropy of the expert's action for discrete actions.
The paper's analysis holds for any no-regret online learner (Sec. 4), and an
online fit costs one gradient step per collection step of all environments,
where each `IterationFit` fit costs more as the replay grows.

The default `beta` schedule is the reference code's. The paper prefers its
parameter-free `beta_i = I(i = 1)`, which it reports "often performs best
in practice" (Sec. 3): `ExponentialBetaSchedule(0.0)`. Any decay in (0, 1]
gives its exponential schedule. The guarantee needs only that the mean of
the `beta_i` goes to 0.

## Defaults and their sources

Where each default comes from. Unless noted, paths are in
`HumanCompatibleAI/imitation` at `e5ef188`, under `src/imitation/algorithms/`.

| Choice | Source |
| --- | --- |
| The expert and the policy mixed per environment and per step | `dagger.py` (`InteractiveTrajectoryCollector`) |
| `LinearBetaSchedule(15)` | `dagger.py:45-67, :355` |
| `ExponentialBetaSchedule`, there with a decay in (0, 1] | `dagger.py:70-91`; decay 0 is the paper's `beta_i = I(i = 1)` (Sec. 3) |
| 500-step iterations | `dagger.py` (`rollout_round_min_timesteps`) |
| At each iteration's end, behaviour cloning over the whole replay | `dagger.py:455-497` (`DAggerTrainer.extend_and_update`) |
| 4 epochs | `dagger.py:326` (`DEFAULT_N_EPOCHS`) |
| Each epoch shuffled, a short last minibatch dropped | `dagger.py:445-451` (the `DataLoader`'s `shuffle` and `drop_last`) |
| The policy: SB3's `ActorCriticPolicy` | `bc.py:347` |
| Its hidden layers orthogonal with gain `sqrt(2)`, the action head 0.01, the log-std starting at 0 | Stable-Baselines3 2.5.0, `common/policies.py` (`ortho_init`) |
| Negative log-likelihood minus `1e-3` times the entropy, no L2 term | `bc.py:130-146` (`BehaviorCloningLossCalculator`), `:286` (`ent_weight`), `:287` (`l2_weight` 0) |
| The policy acts by sampling | `dagger.py:511` (`policy.predict`'s default) |
| Batches of 32, 32-32 tanh layers, Adam at `1e-3` with epsilon `1e-8` (torch's) | the reference's behaviour cloning defaults |
| A round also waits for 3 episodes and keeps finished episodes only (not in Ajax) | `dagger.py:619, :664-667` (`rollout_round_min_episodes`), `:277-285` |

## Differences from the reference

- **Iterations.** An iteration is `iteration_steps` steps, and every step
  joins the replay. The reference's round also lasts until 3 episodes have
  ended (`rollout_round_min_episodes`), and keeps only the episodes that
  ended, so on tasks with long episodes its rounds are longer than 500
  steps.
- **Action units.** The policy is fitted to the expert's actions in
  `[-1, 1]`, the units every Ajax actor acts in. The reference fits them in
  the environment's own units, so its starting standard deviation of 1 is a
  different spread where the bounds are not `[-1, 1]`.
- **The last policy.** The paper returns the best policy of the iterations,
  chosen on validation. Ajax returns the last one; the evaluations show each.
- **Bounded memory.** The replay drops its oldest rows past `buffer_size`;
  the paper's D keeps them all.

## Notes

- **Rewards are not used.** They are recorded, and the evaluations measure
  them, but the policy learns from the expert's actions alone. The critic
  built beside the actor is unused.
- **The expert's next action.** The replay stores the expert's action at
  each state only; at the next state (`next_a_expert`, which only critic
  modules read) it stays zero.

## DAgger and `ImitationLoss`

A replay agent (SAC, TD3, REDQ, CrossQ, TQC, ASAC, RVI-SAC) given an
`expert_policy` and `ImitationLoss` with the same expert stores the
expert's action at every state it visits and pulls its actor towards those
actions on replay batches.
That is DAgger's aggregation with `beta_i = I(i = 1)`, plus the agent's
reinforcement-learning loss, its critic and its exploration noise. Use
DAgger to imitate without a reward, or as the imitation baseline. Use
`ImitationLoss` to improve on the expert. On PPO, APO and AVG the term reads
only the latest rollout or step, so there is no aggregated dataset.

## Results

No learning curves are published for DAgger yet. A conformance check
(`tests/conformance/test_dagger_imitation.py`) compares `imitation`'s
behaviour cloner with `IterationFit` on two rounds of rows, from the same
policy, to within float32 rounding. The probes
(`tests/probing/test_imitation.py`) train it on a four-state chain where
one state is reached only by the learner's mistakes. The policy must take
the expert's action there, which cloning the expert's own states never
teaches. One cell runs the defaults; two run the online fit, on
continuous and discrete actions.

## API

::: ajax.agents.DAgger.DAgger.DAgger
