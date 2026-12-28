# FB

The forward-backward agent (FB) learns, from transitions with no reward, a
policy for every task in a family, so that a new task needs no training:
only its task vector. For each task vector `z`, the product `F(s, a, z)ᵀ
B(s')` models the successor measure of the policy `π(s, z)`: how often,
discounted, that policy visits `s'` after taking `a` in `s`, relative to
the data's state distribution ρ. For any reward `r`, its task vector `z_r =
E_ρ[r(s) B(s)]` then gives the values `F(s, a, z)ᵀ z_r` of every policy,
and `π(s, z)` is trained to maximise `F(s, a, z)ᵀ z`, so the policy at the
direction of `z_r` is the reward's (zero-shot reinforcement learning).

**Papers:** Touati and Ollivier, *Learning One Representation to Optimize
All Rewards*, NeurIPS 2021
([arXiv:2103.07945](https://arxiv.org/abs/2103.07945)), which defines the
representation and proves `Q = Fᵀ z_r` (Theorem 2); Touati, Rapin and
Ollivier, *Does Zero-Shot Reinforcement Learning Exist?*, ICLR 2023
([arXiv:2209.14935](https://arxiv.org/abs/2209.14935)), whose loss (Eq. 8, sampled as Eq. 41),
networks and training this agent follows. Meta Motivo (Tirinzoni et al.,
*Zero-Shot Whole-Body Humanoid Control via Behavioral Foundation Models*,
ICLR 2025) trains the same model at a larger scale, online and regularised
towards demonstrations; that part is not here. The defaults are the ICLR
2023 paper's code, `facebookresearch/controllable_agent` at `5a9950b`
(MIT).

## When to use it

FB suits a reward-free dataset of a domain, such as exploration data, on
which several tasks will be asked later. A dataset with one task's rewards
is better served by an offline agent of that task ([IQL](iql.md),
[TD3+BC](td3.md#td3bc-offline)). [TD-JEPA](tdjepa.md) is the same kind of
agent, with latent predictors in place of the measure loss.

| Feature | FB |
| --- | --- |
| Discrete actions | no |
| Continuous actions | yes, a deterministic `tanh` policy acting with clipped Gaussian noise in training |
| Memory (`memory=`) | no |
| Environments | gymnax, Brax, MuJoCo Playground, Gymnasium (`"gymnasium:"`), for evaluation only |
| Image observations | no |
| Several seeds in one call | yes, `train_offline(seed=[...])` |
| Offline training | only: `train_offline` ([Training](../guide/training.md#training-offline)); `train` refuses it |
| Extension phases | `pretrain`, `optimizer_settings`, `post_update`, `eval_metrics`, `observe`, `actor_loss`, `action`, `eval_action`, `track_memory` ([which extensions run](../guide/compatibility.md)) |

## Example

```python
import jax
import jax.numpy as jnp

from ajax import FB
from ajax.buffers.dataset import record
from ajax.logging import LoggingConfig


def pd_expert(obs):
    theta = jnp.arctan2(obs[..., 1], obs[..., 0])
    return jnp.clip(-(2.0 * theta + 0.5 * obs[..., 2]), -2.0, 2.0)[..., None]


# Training ignores the rows' rewards; each evaluation infers the task's z
# from them and acts with the policy at that z.
agent = FB("Pendulum-v1", batch_size=256, buffer_size=10_000)
data = record(pd_expert, agent.env_args, jax.random.PRNGKey(0), n_steps=2_000)
logging = LoggingConfig(log_frequency=500, backends=())
state, out = agent.train_offline(data, n_updates=1_000, seed=[0], logging_config=logging)
print(out["Eval/episodic mean reward"])
```

The paper trains on ExORL's exploration data, which
`ajax.datasets.exorl.load` reads. The evaluation's task's rewards are
relabelled into it, for evaluations to infer the task vector from:

```python
# doc: skip (needs ExORL's walker data and the gymnasium extra)
from ajax import FB
from ajax.datasets import exorl

folder = "exorl/walker/rnd/buffer"
rewards = exorl.relabel(folder, "walker", "run", n_episodes=5_000)
data = exorl.load(folder, n_episodes=5_000, rewards=rewards)
agent = FB("gymnasium:dmc/walker-run-v0")
state, out = agent.train_offline(data, n_updates=1_000_000, seed=[0])
```

## Reading a trained model

A trained state's networks can be read on any batch, apart from training.
`train_offline` returns the seeds' states on a leading axis; take one with
`jax.tree.map(lambda x: x[i], state)`, or map a reader over them with
`jax.vmap`.

| Method | Returns |
| --- | --- |
| `agent.backward(state, obs)` | `B(s)`, `[N, d]` |
| `agent.forward(state, obs, actions, z)` | `F(s, a, z)` of each member, `[n_forward, N, d]`, its prior included ([ensemble options](#ensemble-options)); actions in the policy's `[-1, 1]` |
| `agent.task_actions(state, obs, z)` | `π(s, z)`, `[N, action_dim]`, with no noise |
| `agent.reward_vector(state, obs, rewards)` | `z_r = mean_i rewards_i B(obs_i)`, `[d]`, the reward's task vector, unprojected |
| `agent.infer_task(state, obs, rewards)` | `z_r` on the sphere of radius `sqrt(d)`: the task vector the reward's policy reads |

The rewards are a state reward's values at the observations, which should
be states drawn from the training data (ρ): a reward of reaching them, as
the replay's next observations are. `F(s, a, z)ᵀ z_r` is then the policy
`π_z`'s value for that reward, in the reward's units and counted from the
next state on; the agent's own estimate takes the members' minimum (their
mean under `ensemble_target` `"mean"` or `"own"`). For a
reward `c` computed at the data's states (here, how upright the pendulum
is), a task `z` and a batch of queries:

```python
one = jax.tree.map(lambda x: x[0], state)
data_obs = data.next_obs                                 # states from ρ
c_values = data_obs[:, 0]                                # cos θ: 1 when upright
z = agent.infer_task(one, data_obs, c_values)            # the task: be upright
obs, actions = data_obs[:8], jnp.zeros((8, 1))
z_c = agent.reward_vector(one, data_obs, c_values)       # [d]
values = agent.forward(one, obs, actions, z) @ z_c       # [n_forward, N]
```

The same functions without an agent are in `ajax.zero_shot`
(`reward_task_vector`, `infer_task_from_measure`).

## Key hyperparameters

The defaults are the ICLR 2023 paper's (its Table 1 and Appendix G.2) and
its code's on DeepMind Control (`controllable_agent@5a9950b`,
`url_benchmark/agent/fb_ddpg.py:38-82`, `fb_modules.py`, the offline loop
`train_offline.py:38-59`). The [API](#api) section lists every argument.

| Argument | Default | What it does | Source |
| --- | --- | --- | --- |
| `backward_architecture` | two 256-unit layers (the first with LayerNorm and `tanh`) to 50, then `"sphere"` | B; its width `d` is the task vectors' | `fb_modules.py:220`; widths and `d = 50`: Table 1, G.2 |
| `embedding_architecture` | `("1024", "layernorm(1e-5, two_pass=True)", "tanh", "512", "relu")` | F's and the policy's two input embeddings | G.2; `fb_modules.py:166-167` |
| `forward_architecture`, `actor_architecture` | `("1024", "relu")` | the layers after the embeddings | G.2; `fb_modules.py:180-182, 105` |
| `n_forward` | `2` | members of F, sharing its embeddings; the target and the policy take their minimum | Eqs. 41, 43; `fb_modules.py:180-182` |
| `share_forward_embeddings` | `True` | whether F's members share its two embeddings; `False` makes each member a whole network of its own ([ensemble options](#ensemble-options)) | Ajax's option |
| `ensemble_target` | `"min"` | what each member regresses on: the target members' minimum, their mean (`"mean"`), or its own target network's measure (`"own"`); the policy maximises the mean unless `"min"` | Ajax's option |
| `forward_prior_scale` | `0.0` | scale of each member's fixed random prior network; 0 is none | Ajax's option |
| `actor_members` | `0` | how many members, the first ones, the policy maximises; 0 is every member | Ajax's option |
| `conservative_budget` | `None` | VC-FB's budget `τ` for its penalty on values off the data ([conservative FB](#conservative-fb)); `None` is no penalty | Jeen, Bewley and Cullen, NeurIPS 2024 |
| `forward_learning_rate`, `backward_learning_rate`, `actor_learning_rate` | `1e-4` | Adam step sizes (epsilon `1e-8`, torch's) | Table 1; `fb_ddpg.py:47, 146-151` |
| `orthonormality` | `1.0` | weight of B's orthonormality term | Table 1; `fb_ddpg.py:69` |
| `gamma` | `0.98` | discount | Table 1 |
| `tau` | `0.01` | EMA rate of the target F and B | Table 1 (momentum 0.99); `fb_ddpg.py:49` |
| `goal_ratio` | `0.5` | share of training task vectors taken from B at the batch's states, the rest uniform on the sphere | Table 1, G.3; `fb_ddpg.py:460-485` |
| `action_noise`, `action_noise_clip` | `0.2`, `0.3` | the policy's training noise and its clip | Table 1; `fb_ddpg.py:60-61` |
| `inference_samples` | `10_000` | replay rows an evaluation infers its task vector from | Table 1 |
| `batch_size` | `1024` | rows per update | Table 1; `fb_ddpg.py:65` |
| `buffer_size` | `5_000_000` | replay capacity, which must hold the dataset | Table 1 |

Every layer starts orthogonal at gain 1, its bias 0 (`utils.py:81-93`).
The paper's 10⁶ gradient steps are `train_offline`'s `n_updates`.

## How it works

Each update samples one replay batch and runs, in the reference's order:

1. **Task vectors.** One `z` per row, uniform on the sphere of radius
   `sqrt(d)`, or with probability `goal_ratio` B at another row's state.
2. **Measure.** With `a'` the policy's noisy action at the next state `s'`
   and `⁻` the EMA targets, the target `M⁻_ij = min_k F⁻_k(s'_i, a'_i,
   z_i)ᵀ B⁻(s'_j)` counts row `i`'s visits to row `j`'s next state. Each
   member of F, and B with it, steps on the paper's Eq. 41 over the batch's
   next states:

       ½ mean_{i≠j} (F_k(s_i, a_i, z_i)ᵀ B(s'_j) − γ_i M⁻_ij)² − mean_i F_k(s_i, a_i, z_i)ᵀ B(s'_i)

   summed over members (`γ_i` zero at a termination): off the diagonal the
   other rows' states stand for `s' ∼ ρ`, and the diagonal raises the visit
   each step made. B also takes `orthonormality` times `mean_{i≠j}
   (B(s'_i)ᵀ B(s'_j))² − 2 mean_i |B(s'_i)|²`, the sample form of `|E_ρ[B
   Bᵀ] − I|²` up to a constant. After a termination `B(s')` reads the
   state the step reached: FB's replay keeps it as the next observation
   (`keeps_terminal_obs`).
3. **Actor.** It maximises `min_k F_k(s, a, z)ᵀ z` at its noisy action
   `a`, with F just updated and held constant.
4. **Targets.** The target F and B move by EMA.

Each evaluation infers its task vector, `E[r B]` on the sphere, from
`inference_samples` replay rows and their rewards
(`ajax.zero_shot.ReplayRewardTask`), then acts with the policy's mean.

## Ensemble options

By default F's members share its embeddings and regress on one target,
their minimum, so they stay close to one another. Three options, off by
default, train them apart, so that their disagreement can be read as a
doubt about F; a fourth leaves members out of the policy's objective. The
default run is unchanged.

- **Separate networks** (`share_forward_embeddings=False`). Each member is
  a whole network of F's architecture, its embeddings included, initialised
  apart from the others.
- **The target** (`ensemble_target`). `"min"` is the paper's: every member
  regresses on `min_k F⁻_k(s', a', z)ᵀ B⁻(s'_j)`. `"mean"` puts the members'
  mean in place of the minimum, one target for every member. With `"own"`,
  member `k` regresses on its own target network's measure, `F⁻_k(s', a',
  z)ᵀ B⁻(s'_j)`, all at the same `a'`. Under `"mean"` and `"own"` the
  policy maximises the members' mean `F_k(s, a, z)ᵀ z` instead of their
  minimum, as SAC's `ensemble_target` does.
- **Randomized priors** (`forward_prior_scale`; Osband, Aslanides and
  Cassirer, NeurIPS 2018). Each member gets a fixed network of F's
  architecture, initialised apart from F and from the other members'
  priors. Each output of the member, online, in the target and in
  `agent.forward`, is its trained network's plus `forward_prior_scale`
  times its prior's. The prior is never trained: no gradient, no optimiser
  state and no EMA.
- **Members held out of the policy** (`actor_members`). The policy
  maximises the minimum or mean of the first `actor_members` members only;
  the others train on the same data and targets but never enter the
  policy's loss. A held-out member then values actions chosen on the other
  members' errors, not on its own: the double estimator's decoupling (van
  Hasselt, *Double Q-learning*, NeurIPS 2010), applied to the policy. `0`,
  the default, keeps every member in the policy's loss.

B stays one network shared by every member. FB is identified only up to a
rotation of its task vectors, so members read against backward maps of
their own would disagree in different bases. An ensemble of forward maps
with one backward map is also the design of Armengol Urpí, Vlastelica,
Martius and Coros (RLJ, RLC 2025), who use the members' disagreement to
explore. Conservative FB makes the values pessimistic with a penalty
instead ([conservative FB](#conservative-fb)).

```python
from ajax import FB

agent = FB(
    "Pendulum-v1",
    n_forward=5,
    share_forward_embeddings=False,
    ensemble_target="own",
    forward_prior_scale=1.0,
)
```

## Conservative FB

`conservative_budget=τ` adds VC-FB's penalty (Jeen, Bewley and Cullen,
*Zero-Shot Reinforcement Learning from Low Quality Data*, NeurIPS 2024,
Eq. 11) to the measure loss, as the authors' code computes it
(`enjeeneer/zero-shot-rl`, `agents/cfb/agent.py`):

    P = Σ_k mean_i [ logsumexp_j F_k(s_i, a_j, z_i)ᵀ z_i − F_k(s_i, a_i, z_i)ᵀ z_i ]

over each row's own task vector, with the `a_j` 6 uniform actions in
`[−1, 1]`, 2 of the policy at `s` and 2 at `s'` with its training noise,
and 2 copies of the data's `a_i`. F and B minimise `L_FB + α P`: the values
go down at actions away from the data and up at the data's, for every task
vector. `α`, from 1, is a Lagrange multiplier: Adam at
`forward_learning_rate` steps `log α` on `−α (P − τ) / 2`, so `α` rises
while the penalty exceeds the budget and falls below it, capped at 10⁶.
The paper's budget on ExORL is 50 (its Table 4). The logs read
`measure/conservative_penalty` and `measure/conservative_alpha`.

Two differences from the authors' code. Their `α` steps before F's step, on
the same penalty; here F's step reads `α` from before the step, one update
behind, a change of about `10⁻⁴` in `log α`. And the authors' code trains
with batch 512, an actor rate of `3·10⁻⁵` and gradients clamped to
`[−1, 1]`; this option changes the penalty only, so set those apart if
wanted. The paper's Eq. 16-17 weighs 3 draws of each kind by their
densities; the code, followed here, has no weights. MC-FB, the paper's
measure form, is not here.

```python
from ajax import FB

agent = FB("Pendulum-v1", conservative_budget=50.0)
```

## Differences from the reference

The update follows the paper's Eqs. 41 and 43 and its code's order.
Where the paper and its code differ:

- **B's depth and width.** The paper's G.2 gives B "three hidden layers,
  each with 256 units"; its code has two, 526 wide by default
  (`fb_ddpg.py:57`, apparently a typo of 256). Ajax builds the code's two
  layers at the paper's 256, as the authors' later code does
  (`facebookresearch/td_jepa@840a745`, `nn_models.py:167-171`).
- **Discount and inference rows.** Table 1's 0.98 and 10,000, where the
  code's default configuration has 0.99 (`pretrain.py:68`) and 5,120
  (`fb_ddpg.py:55`).

Ajax's own options, off by default, train F's members apart ([ensemble
options](#ensemble-options)); `conservative_budget`, off by default, adds
VC-FB's penalty ([conservative FB](#conservative-fb)).

Not here: learning from pixels, goal spaces, the variants of the paper's
ablations (the auxiliary F loss of Eq. 42, random goal mixtures, a
Gaussian actor), and Meta Motivo's online training and discriminator. The
authors' later code (`td_jepa@840a745`, `agents/fb/`) differs from the
ICLR 2023 code in places: F's members share no layers, their mean (not
minimum) is used, the orthonormality term is half as large, goals read B
at the next states, and its DeepMind Control setting adds a linear encoder
before F with `tau` 0.001. Ajax follows the published paper.

## Results

The repository records no learning results for FB yet. A conformance test
(`tests/conformance/test_fb_original.py`) makes one update, and five in a
row, from a state recorded with the reference's code at `5a9950b`: F, B,
their EMA targets, the actor and every Adam moment move as theirs do, to
float32 rounding. Five updates also hold Adam's state and the targets' EMA
across steps. A test on a four-state MDP whose transitions ignore the action
(`tests/agents/FB/test_FB_measure.py`) checks the learned measure against
its exact value: `F(s, a, z)ᵀ B(s') ρ(s')` must reach `P (I - γP)⁻¹`, the
discounted visits counted from the next state on, within half the distance
to the nearest wrong convention. Unit tests (`tests/agents/FB/test_FB.py`)
hold the measure loss to Eq. 41 and the target to the members' minimum, by
hand-computed values. A probe (`tests/probing/test_zero_shot.py`) trains it
once on reward-free rows of a one-step task whose next state is the action:
the policies at the task vectors of the rewards `s'` and `-s'` must act on
opposite sides, and `F(0, 0.5, z)ᵀ z_r` must read the reward of the state
reached. These checks find no difference on the paths they cover. That
means no difference was detected there, not that FB is the reference
everywhere.

## API

::: ajax.agents.FB.FB.FB
