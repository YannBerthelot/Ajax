# TD-JEPA

TD-JEPA learns, from transitions with no reward, a policy for every task in
a family, so that a new task needs no training: only its task vector. A
state encoder φ and a task encoder ψ map observations to latents. For each
task vector `z`, a predictor `T_φ(φ(s), a, z)` learns, by temporal
difference, the discounted sum of the future ψ-latents that the policy
`π(φ(s), z)` reaches: the successor features of ψ. `T_φ(φ(s), a, z)ᵀ z` is
then that policy's value for the reward `ψ(s)ᵀ z`, which the policy
maximises. Given a new reward, a least-squares fit of the reward on ψ gives
its `z` (zero-shot reinforcement learning).

**Paper:** Bagatella, Pirotta, Touati, Lazaric and Tirinzoni, *TD-JEPA:
Latent-predictive Representations for Zero-Shot Reinforcement Learning*,
2025 ([arXiv:2510.00739](https://arxiv.org/abs/2510.00739)). The defaults
and the update order are the authors' code's,
`facebookresearch/td_jepa` at `840a745`, which is CC BY-NC 4.0: Ajax
reimplements the paper and copies none of that code.

## When to use it

TD-JEPA suits a reward-free dataset of a domain, such as exploration data,
on which several tasks will be asked later. A dataset with one task's
rewards is better served by an offline agent of that task ([IQL](iql.md),
[TD3+BC](td3.md#td3bc-offline)).

| Feature | TD-JEPA |
| --- | --- |
| Discrete actions | no |
| Continuous actions | yes, a deterministic `tanh` policy acting with clipped Gaussian noise in training |
| Memory (`memory=`) | no |
| Environments | gymnax, Brax, MuJoCo Playground, Gymnasium (`"gymnasium:"`), for evaluation only |
| Image observations | no |
| Several seeds in one call | yes, `train_offline(seed=[...])` |
| Offline training | only: `train_offline` ([Training](../guide/training.md#training-offline)); `train` refuses it |
| Extension phases | `pretrain`, `post_update`, `eval_metrics`, `observe`, `on_target` and `critic_objective` (its predictors'), `optimizer_settings`, `actor_loss`, `action`, `eval_action`, `track_memory` ([what the predictors hand an extension](../developer/extension-phases.md#td-jepas-predictors)) |

## Example

```python
import jax
import jax.numpy as jnp

from ajax import TDJEPA
from ajax.buffers.dataset import record
from ajax.logging import LoggingConfig


def pd_expert(obs):
    theta = jnp.arctan2(obs[..., 1], obs[..., 0])
    return jnp.clip(-(2.0 * theta + 0.5 * obs[..., 2]), -2.0, 2.0)[..., None]


# Training ignores the rows' rewards; each evaluation infers the task's z
# from them and acts with the policy at that z.
agent = TDJEPA("Pendulum-v1", batch_size=256, buffer_size=10_000)
data = record(pd_expert, agent.env_args, jax.random.PRNGKey(0), n_steps=2_000)
logging = LoggingConfig(log_frequency=500, backends=())
state, out = agent.train_offline(data, n_updates=1_000, seed=[0], logging_config=logging)
print(out["Eval/episodic mean reward"])
```

The paper trains on ExORL's exploration data, which
`ajax.datasets.exorl.load` reads, with the evaluation's task's rewards
relabelled into it. Training ignores those rewards; evaluations infer the
task vector from them:

```python
# doc: skip (needs ExORL's walker data and the gymnasium extra)
from ajax import TDJEPA
from ajax.datasets import exorl

folder = "exorl/walker/rnd/buffer"
rewards = exorl.relabel(folder, "walker", "run", n_episodes=5_000)
data = exorl.load(folder, n_episodes=5_000, rewards=rewards)
agent = TDJEPA("gymnasium:dmc/walker-run-v0", buffer_size=5_000_000)
state, out = agent.train_offline(data, n_updates=3_000_000, seed=[0])
```

Evaluations log the predictors' losses (`representation/phi_loss`,
`representation/psi_loss`), the orthonormality terms, the mean latent and
task-vector norms, and the actor's loss and value (`policy/actor_loss`,
`policy/value`).

## Reading a trained model

A trained state's networks can be read on any batch, apart from training,
for example to act on a reward the agent was never evaluated on.
`train_offline` returns the seeds' states on a leading axis; take one with
`jax.tree.map(lambda x: x[i], state)`, or map a reader over them with
`jax.vmap`.

| Method | Returns |
| --- | --- |
| `agent.task_features(state, obs)` | `ψ(s)`, `[N, d]`, on the sphere of radius `sqrt(d)` |
| `agent.infer_task(state, obs, rewards)` | the least-squares weights of the rewards on `ψ(obs)`, on the sphere of radius `sqrt(d)`, `[d]`: the task vector the reward's policy reads |
| `agent.task_actions(state, obs, z)` | `π(φ(s), z)`, `[N, action_dim]`, with no noise, in `[-1, 1]` |
| `agent.successor_features(state, obs, actions, z)` | `T_φ(φ(s), a, z)` of each predictor, `[n_predictors, N, d]`: the policy `π_z`'s successor features of `ψ`, counted from the next state on |

The rewards are a reward's values at the observations, which should be
states drawn from the training data, as the replay's next observations are.
For a reward that is linear in `ψ`, with weights `w`, `T_φ(φ(s), a, z)ᵀ w`
is the policy `π_z`'s value for it. For a reward computed at the data's
states (here, how upright the pendulum is):

```python
one = jax.tree.map(lambda x: x[0], state)
data_obs = data.next_obs                                 # states from the data
upright = data_obs[:, 0]                                 # cos θ: 1 when upright
z = agent.infer_task(one, data_obs, upright)             # the task: be upright
obs = data_obs[:8]
actions = agent.task_actions(one, obs, jnp.broadcast_to(z, (8, z.shape[0])))
```

`ajax.zero_shot.infer_task_from_rewards` is the same inference without an
agent.

## Key hyperparameters

The defaults are the authors' DeepMind Control configuration from
proprioception. The [API](#api) section lists every argument.

| Argument | Default | What it does |
| --- | --- | --- |
| `phi_architecture` | `("256", "sphere")` | the state encoder φ: a linear map onto the `sqrt(256)` sphere |
| `psi_architecture` | two 256-unit layers to 50, then `"sphere"` | the task encoder ψ; its width is the task vectors'. `None`: φ is both (the paper's symmetric variant) |
| `embedding_architecture` | `("1024", "layernorm(1e-5, two_pass=True)", "tanh", "512", "relu")` | each predictor's and the policy's two input embeddings |
| `predictor_architecture`, `actor_architecture` | `("1024", "relu")` | the layers after the embeddings |
| `n_predictors` | `2` | predictors per encoder, averaged |
| `phi_learning_rate`, `psi_learning_rate`, `predictor_learning_rate`, `actor_learning_rate` | `1e-4` | Adam step sizes (epsilon `1e-8`, torch's) |
| `phi_orthonormality`, `psi_orthonormality` | `0.1` | weight of each encoder's orthonormality term |
| `gamma` | `0.98` | discount |
| `encoder_tau`, `predictor_tau` | `0.001` | EMA rates of the target encoders and predictors |
| `goal_ratio` | `0.5` | share of training task vectors taken from the data's next states, the rest uniform on the sphere |
| `whiten_goals` | `False` | whiten those goals by ψ's running covariance (the authors' OGBench setting) |
| `action_noise`, `action_noise_clip` | `0.2`, `0.3` | the policy's training noise and its clip |
| `predictor_pessimism`, `actor_pessimism` | `0.0` | how far the ensemble mean used by the bootstrap (predictor) and by the actor's value falls below the members' mean, per unit of their spread |
| `inference_samples` | `10_000` | replay rows an evaluation infers its task vector from |
| `batch_size` | `1024` | rows per update |
| `buffer_size` | `10_000_000` | replay capacity, which must hold the dataset |

## How it works

Each update samples one replay batch and runs, in the authors' order:

1. **Task vectors.** One `z` per row, uniform on the sphere of radius
   `sqrt(d)`, or with probability `goal_ratio` the ψ-latent of another
   row's next state.
2. **Predictors.** `T_φ(φ(s), a, z)` regresses on `ψ⁻(s') + γ T_φ⁻(φ⁻(s'),
   a', z)`, and `T_ψ(ψ(s), a, z)` on `φ⁻(s') + γ T_ψ⁻(ψ⁻(s'), a', z)`, with
   `a'` the policy's noisy action at `φ⁻(s')` and `⁻` the EMA targets
   (`ajax.latent.latent_td_loss`). Each encoder also takes an orthonormality
   term (`ajax.latent.orthonormality_loss`), which keeps its latents from
   collapsing; φ and T_φ, ψ and T_ψ step on their own losses. After a
   termination the target is the latent of the observation the step
   reached: TD-JEPA's replay keeps it as the next observation
   (`keeps_terminal_obs`), where other agents' replays keep the reset one.
3. **Actor.** It maximises `T_φ(φ(s), a, z)ᵀ z` at its noisy action `a`,
   with φ and T_φ just updated and held constant.
4. **Targets.** The target encoders and predictors move by EMA.

Each evaluation infers its task vector by least squares from
`inference_samples` replay rows and their rewards
(`ajax.zero_shot.ReplayRewardTask`), then acts with the policy's mean.

## Defaults and their sources

Where each default comes from. Paths are in `facebookresearch/td_jepa`
at `840a745`.

| Choice | Source |
| --- | --- |
| The DeepMind Control configuration from proprioception: Adam at `1e-4`, `gamma` 0.98, batch 1024, both orthonormality weights 0.1, EMA 0.001, half the task vectors goals, no gradient clipping | `scripts/train/proprio/launch_td_jepa_dmc.py:14-59`, `agents/td_jepa/agent.py:22-40` |
| φ a linear map to 256 units on the `sqrt(256)` sphere; ψ two 256-unit layers to 50 on the `sqrt(50)` sphere | `nn_models.py`, with the launch script above |
| Each predictor two embeddings of 1024 then 512 units, a 1024-unit layer and a linear output, two of them averaged; layers orthogonal at gain `sqrt(2)` | `nn_models.py:60-76` |
| The policy alike on φ(s), its mean `tanh`, other layers orthogonal at gain 1, biases 0 | `nn_models.py:253-277` |
| torch's LayerNorm (epsilon `1e-5`, two-pass variance) | the reference's `torch.nn.LayerNorm` |
| Adam epsilon `1e-8`, one optimiser per encoder and per predictor | torch's default; `agents/td_jepa/agent.py:22-40` |
| The update's order | `agents/td_jepa/agent.py:191-256`; paper Alg. 1 |
| Task vectors: uniform on the sphere or another row's ψ-latent, optionally whitened (`scale_train_goals`) | `agents/td_jepa/agent.py:156-171` |
| The bootstrap: the policy's noisy action at φ⁻(s'), the target predictors' ensemble mean | `agents/td_jepa/agent.py:300-316` |
| The latent TD and orthonormality losses | `agents/td_jepa/agent.py:318-334` |
| The actor's loss | `agents/td_jepa/agent.py:426-454` |
| The ensemble's mean, with an optional pessimism penalty | `agents/td_jepa/agent.py:456-471` |
| The EMA targets, encoders and predictors at their own rates | `agents/td_jepa/agent.py:245-254` |
| A 1024-unit actor and 3 million updates, where the paper's Table 4 has 256 units and 2 million | the launch script above |

## Differences from the reference

The update follows the authors' equations and order
([How it works](#how-it-works)). Where the paper and their code differ (3
million updates and a 1024-unit actor in the code, against 2 million and
256 units in the paper's Table 4), Ajax follows the code. Not here yet:
learning from pixels, the OGBench configuration with its flow-matching
actor, and the paper's fine-tuning experiments.

## Results

The repository records no learning results for TD-JEPA yet: the
reproduction of the paper's DeepMind Control results is still to come. A
conformance test (`tests/conformance/test_td_jepa_original.py`) makes one
update from states recorded with the authors' code at `840a745`, for the
asymmetric agent, the symmetric one and goals whitened by ψ's covariance:
every network, EMA target and Adam moment moves as theirs does, to float32
rounding. A probe
(`tests/probing/test_zero_shot.py`) trains it once on reward-free rows of a
one-step task whose next state is the action: the policies at the task
vectors of the rewards `s'` and `-s'` must act on opposite sides.

## API

::: ajax.agents.TDJEPA.TDJEPA.TDJEPA
