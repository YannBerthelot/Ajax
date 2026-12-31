# Extension phases

The points of the training loop where an extension acts, what each hands
it, and what an extension declares. The [user guide](../guide/extensions.md)
shows how to use extensions, and [Writing an extension](writing-an-extension.md)
how to add one.

## The phases

An extension overrides one or more *phases*, the points of the training loop
where it may act. Every other phase keeps a default that changes nothing.

```python
def init_state(self, agent_state, rng): ...
def pretrain(self, agent_state, ext_state, context): ...
def reward(self, agent_state, ext_state, batch, rewards, context): ...
def on_target(self, agent_state, ext_state, batch, target, context): ...
def critic_loss(self, agent_state, ext_state, batch, context): ...
def critic_objective(self, predictions, targets, ext_state, context): ...
def critic_head(self): ...
def importance_weights(self, agent_state, ext_state, batch, context): ...
def replay_priority(self, agent_state, ext_state, batch, context): ...
def actor_loss(self, agent_state, ext_state, batch, context): ...
def action(self, agent_state, ext_state, obs, rng, context): ...
def eval_action(self, agent_state, ext_state, obs, rng, context): ...
def transform_action(self, actions, inputs): ...
def actuate(self, actions, inputs): ...
def choose_warmup_action(self, uniform_actions, inputs): ...
def choose_replay_action(self, executed_actions, policy_actions): ...
def track_memory(self, expert, memory, obs, command, applied): ...
def after_collect(self, agent_state, ext_state, transition, context): ...
def post_update(self, agent_state, ext_state, context): ...
def eval_metrics(self, agent_state, ext_state, rng, context): ...
def observe(self, inputs, state): ...
def network_settings(self): ...
def action_noise_key(self, ext_state, key, context): ...
def optimizer_settings(self): ...
```

| Phase | When it runs, and on which agents | What it returns or may do | Across a stack |
| --- | --- | --- | --- |
| `init_state` | once, on a fresh run; every agent | the extension's state (`()`: none) | one state per extension |
| `pretrain` | once, before training, on a fresh run; every agent | `(agent_state, ext_state)`: clone the actor, pre-train a critic | in list order, the replay's seeders (`ExpertPrefill`, `PriorData`, `RetainedDemonstrations`, `RLPD`) first |
| `reward` | after each rollout, before the agent's targets; PPO | `(rewards, ext_state, metrics)`: the rollout's new rewards | in list order, each sees the previous result |
| `on_target` | at each critic update; SAC, TD3, TQC, REDQ, ASAC, RVISAC, CrossQ, IQL, AVG, DQN, PQN, PPO, APO; on TD-JEPA at each predictor's (T_phi's, then T_psi's) | the new TD or value target, or `(target, metrics)`, or `(target, metrics, ext_state)` to update its own state | in list order, each sees the previous result |
| `critic_loss` | at each critic update; the agents of `on_target` but TD-JEPA | a term added to the critic loss, or `(term, metrics)` | summed |
| `critic_objective` | once per update, before the critic's step; SAC, TD3, CrossQ, RVISAC, DQN, PPO and TD-JEPA (both predictors) | the critics' regression loss in place of their mean squared error (`EVarEst`): `predictions` with the ensemble axis first (one member for a single critic), `targets` broadcast against one member's, no gradient through them. `ext_state` is as the previous update left it (this update's `on_target` comes after), `context.step` the collector's. The agent keeps its own factors around it. PPO takes one only with `clip_value_loss=False` | one per stack |
| `critic_head` | when the agent is built and when a train call binds its stack; SAC, TD3 and REDQ | the Q-critics' output head (`HLGaussCritic`'s `ajax.distributional.HLGauss`), a pytree held on the critic's train state: the critics emit its `outputs` raw values (HL-Gauss's `num_bins` logits), every reader of Q (the actor's loss, the target, the evaluation, the extensions) reads their `decode`, and the critics train on its `loss(raw, targets)` in place of their mean squared error, the agent keeping its own factors around it. A head's leaves are state its methods read, which `post_update` may replace with `critic_state.replace(critic_head=...)`, as PopArt's statistics would be. Refused beside a `critic_objective`, and on SAC beside `critic_prior_scale` | one per stack, counted with `critic_objective` |
| `importance_weights` | once per update, after the replay's draw; SAC and TD3 | each drawn row's weight in the critics' loss, `[batch, 1]`, from `batch["replay_probabilities"]`, the probability each row was drawn with, and `batch["replay_slots"]`. The agent's mean squared error weighs each row's squared error by it, a `critic_objective` gets it as `context.importance_weights`, and the `critic_loss` batch carries it as `importance_weights` (`PrioritisedReplay`'s weights, `(N P(i))^-beta` over the batch's largest) | one per stack |
| `replay_priority` | after each critic step, with a prioritised replay; SAC and TD3 | each drawn row's error, `[batch]`, from which the replay sets the row's priority, in place of the critics' largest absolute TD error: a critic predicting otherwise (a separate level head) gives its own. `batch` is the `critic_loss` phase's at the critics' parameters before the step, with `td_errors`, prediction minus target, `[members, batch, 1]` | one per stack, beside `PrioritisedReplay` only |
| `actor_loss` | at each actor update; SAC, TD3, TQC, REDQ, ASAC, RVISAC, CrossQ, IQL, AVG, PPO, APO, APG, UDRL, DAgger, TD-JEPA, FB | a term added to the actor loss, or `(term, metrics)` | summed |
| `action` | at each collection step, in the action stage (`action_slot`, below), with an `expert_policy`; every agent but APG and the world models. An extension acting here needs an off-policy update, which PPO, APO and REINFORCE lack | an action, or `None` to defer. After the warm-up's choice it may also write `replay_action`, the action the replay stores (`CHEQ`'s RL action) | the last non-`None` wins |
| `eval_action` | at each evaluation step; the agents on the shared evaluation (all but APG, UDRL, DreamerV3, TD-MPC2) | an action, or `None`. `obs` is the evaluation's dict (`executed_action`, `expert_action`, `observations`, `raw_obs`); `expert_mask` written into it counts towards `Eval/expert share` | the last non-`None` wins |
| `transform_action` | at each collection step, before the action is chosen, in the losses and at evaluation; SAC, TD3, REDQ, TQC, CrossQ, ASAC, RVISAC, AVG, PPO, APO, IQL, APG and UDRL, with an expert policy | the executed action from the policy's and the expert's (`ajax.controller.TransformInputs`); the replay stores the executed one, which the critics score | one per agent |
| `actuate` | at each collection step, after the action is chosen, and at evaluation; the agents of `transform_action`, in gain mode | `(env_actions, expert_state)`: the chosen action executed through the expert; the replay stores the chosen one. `policy_action_dim(env_args, expert)` gives its width where it is not the env's | one per agent |
| `choose_warmup_action` | at each warm-up step (before `learning_starts`); the agents whose uniform warm-up takes one (<!-- agents: warmup-action -->SAC, ASAC, RVI-SAC, REDQ, CrossQ, TD3, IQL, DQN, AVG<!-- /agents -->) | `(actions, expert_took)`: the warm-up's actions instead of the uniform ones, and whether the expert took them (`ajax.controller.WarmupInputs`; the replay flags those rows) | one per agent |
| `choose_replay_action` | at each collection step, as the replay stores the step; the [replay agents](../algorithms/index.md#agent-families) but DAgger, TD-JEPA and FB, and UDRL (<!-- agents: replay-action -->SAC, ASAC, RVI-SAC, REDQ, CrossQ, TQC, TD3, IQL, DQN, UDRL<!-- /agents -->) | the action the replay row stores instead of the executed one | one per agent |
| `track_memory` | at each collection step, after the environment steps; the agents on the shared collector (all but APG, UDRL and the world models) | the expert's memory after the step, from `command`, the action sent, and `applied`, what the actuator made of it (both in agent units; `BumplessTracking`). By default the expert's own step | the first one's |
| `after_collect` | after each collection step, before the step's updates; SAC, TD3, REDQ, ASAC, RVISAC, CrossQ, TQC and IQL | the extension's new state, from the step's `transition` (its `executed_action`, `terminated` and `truncated`, each `(n_envs, ...)`) and the agent's state after the step (`collector_state.episodic_return_state.last_return`: the return of an episode the step ended); `context.step` is the collector's timestep | in list order |
| `post_update` | after each update; on a replay agent, after each iteration's last (`gradient_steps`); every agent | `(agent_state, ext_state)`: schedules, refreshes | in list order |
| `eval_metrics` | at each evaluation; every agent | a dict of metrics for the log | merged; a name two extensions log raises |
| `observe` | whenever an observation arrives, in collection and evaluation | `(columns, state)`: the `(n_envs, observation_width(env_args))` columns appended to the observation (`ajax.controller.ObserveInputs`), stored with it | in column order: the normalised ones (`observes_normalised`), then the raw ones |
| `network_settings` | when the agent is built and when a train call binds its stack; PPO, APO and REINFORCE | `NetworkConfig` fields it sets (`GSDE`'s `state_dependent_noise`) | merged; two setting one field differently raise |
| `action_noise_key` | at each collection step; PPO, APO and REINFORCE | the key the policy sample draws its noise with, from the collector's `key` (`GSDE`: one per exploration period) | the keys pass through each extension in stack order |
| `optimizer_settings` | when the agent is built and when a train call binds its extensions; every agent but DreamerV3 and TD-MPC2 (their optimisers are their own) | `{"actor": {...}, "critic": {...}}`: `OptimizerConfig` fields of one network's optimiser, over the agent's reference: `{"critic": {"eps": 1e-3}}`, or the critic's `rate_scales` (`CRITIC_OUTPUT_BIAS` at 0 freezes its output bias; on TD-JEPA, whose "critic" is its predictors, `PREDICTOR_OUTPUT_BIAS`). A network the agent lacks is refused | merged; two setting one field differently raise |

The agent hands its stack (an `ExtensionStack`) to its training step, which
makes one call per phase: `apply_init` (every initial state, then every
`pretrain`), `apply_reward`, `adjust_value_targets`,
`compute_extensions_critic_loss`, `compute_extensions_actor_loss`,
`apply_post_update`, `apply_after_collect`, `apply_eval_metrics` and
`apply_action_noise_key`, and
`bind_critic_objective` once per update, before the critic's step, and on
SAC and TD3 `apply_importance_weights` once per update and
`apply_replay_priority` after each critic step. Each call
gets a random key of its own, on which the agent draws nothing else
(`init_state` and `eval_metrics` split it, one sub-key per extension). On an
empty stack a call returns its input untouched and draws nothing. The
`action`, `transform_action`, `actuate`, `choose_warmup_action` and
`choose_replay_action` phases are the exceptions: the agent's controller (its
action pipeline, the shared collector and evaluation) calls them directly
([which agent runs which
phase](../guide/extensions.md#which-agent-runs-which-phase)). An agent lists
the phases it folds in `supported_extension_phases`; an extension implementing
another one is rejected when the agent is built. The world models (DreamerV3,
TD-MPC2) fold only `pretrain`, `post_update`, `eval_metrics` and `observe`.

## What a phase hands an extension

`on_target`, `critic_loss` and `actor_loss` hand the extension a `batch`
dictionary of the quantities at that point of the update. Every agent folding
a phase passes the keys of the first column (`COMMON_BATCH_KEYS`, in
`extensions/base.py`); each agent lists the rest in its `phase_batch_keys`
(`ajax.SAC.phase_batch_keys`, for instance), and
`tests/extensions/test_phase_contract.py` checks every agent's batches against
its declaration. The agents on the shared replay steps (`critic_step`,
`policy_step`) pass the sets `ajax.agents.update_steps` lists (`TARGET_KEYS`,
`CRITIC_LOSS_KEYS`, `REPLAY_ACTOR_KEYS`):

| Phase | Every agent folding it | The shared replay steps add |
| --- | --- | --- |
| `on_target` | `observations`, `next_observations`, `rewards`, `gamma` | `actions`, `dones`, `terminated`, `reward_scale`, `raw_next_observations`, `next_a_expert`, `next_action`, `next_actions`, `next_values`, `critic_subset`, `predictions`, `target_value_at`, the `behaviour_*` fields |
| `critic_loss` | `observations`, `targets` | `actions`, `next_observations`, `critic_params`, `critic_state`, `actor_state`, `return_to_go`, `replay_slots`, the `behaviour_*` fields |
| `actor_loss` | `actor_params` | `actor_state`, `pi_mean`, `agent_loss`, and the rows the agent passes: `observations`, `raw_observations`, `actions`, `a_expert`, `critic_state` |

The other agents build their own batches: PPO's and APO's `on_target` carry
`terminated`, `truncated`, `gae` and `values`; DQN's and PQN's `on_target`
`actions`, `dones`, `reward_scale` and `terminated`, and their `critic_loss`
`actions` and `q_state`; APG's `actor_loss` its `rollout` and `returns`;
PPO's `reward` the rollout's `observations`, `raw_observations` and `actions`.
TD-JEPA's `on_target` is its predictors' (next section).

### TD-JEPA's predictors

TD-JEPA's predictors are critics of vector targets (the `vector_critic`
capability): T_phi(phi(s), a, z) regresses on psi-(s') + gamma (1 - d)
T_phi-(phi-(s'), a', z), and T_psi likewise with the encoders' roles swapped.
Its `on_target` runs once per predictor and update, T_phi's then T_psi's (T_phi's
alone in the symmetric variant), before that predictor's step, so at the
parameters the step starts from. Its `target` is the predictor's regression
target, `[B, D]`, and the predictor regresses on the one `on_target` returns.
Its batch (`ajax.agents.TDJEPA.wiring.PREDICTOR_TARGET_KEYS`) holds:

| Key | What it is |
| --- | --- |
| `predictor` | `"phi"` (T_phi, on `agent_state.critic_state`) or `"psi"` (T_psi, on `agent_state.task_state`) |
| `observations`, `next_observations`, `actions` | the batch's rows |
| `rewards` | None: no target reads a reward |
| `gamma`, `dones`, `terminated` | the discount, and where the bootstrap is cut (the terminations) |
| `tasks` | the rows' task vectors z, `[B, task_dim]` |
| `next_actions` | a' = clip_noise(pi(phi-(s'), z)) |
| `target_latents` | the other encoder's next latent at its target parameters, `[B, D]` |
| `next_values` | the predictor's bootstrap T-(enc-(s'), a', z) before the discount, `[B, D]`; `target` is `target_latents + gamma (1 - dones) next_values` |
| `member_predictions()` | each member's prediction, `[members, B, D]` |
| `member_features()` | the hidden features each member's output layer reads, `[members, B, hidden]` |

The two readers run the predictor at the step's parameters, without a
gradient, only when called. Each member's output layer maps
`member_features()` to `member_predictions()`: its kernel and bias sit at
`ajax.agents.TDJEPA.networks.PREDICTOR_OUTPUT_BIAS` (`"predictor/net/head/bias"`,
`[members, D]`) and the kernel beside it. A metric both predictors' folds log
under one name is their mean; name it by `batch["predictor"]` to log each.

`critic_objective(predictions, targets)` gets the predictions with the members
first, `[members, B, D]`, and the targets `[B, D]`, and replaces both predictors'
regression loss, the squared error summed over the latent and averaged over
the members and rows; the encoders' orthonormality terms stay. The objective
is bound once per update, before T_phi's `on_target`. `optimizer_settings`'
`"critic"` entry reaches both predictors' optimisers, not the encoders', and
`"actor"` the policy's. With `rate_scales` at 0 on `PREDICTOR_OUTPUT_BIAS`, an
extension can step the output bias itself in `post_update`, from what its
`on_target` measured (each member's mean residual per dimension, in its state).

`gamma` is `None` for an average-reward agent (ASAC, APO). `dones` marks
where the target cut the bootstrap; `terminated` is the episode's own end,
where `dones` may not cut (a continuing run). `targets` is the target,
held constant. The critic (`critic_params`, or `q_state` on DQN and PQN) and
the actor (`actor_params`) are the parameters being differentiated.
`pi_mean` is the actor's mean action, `None` for a discrete policy.
`raw_observations` are the environment's own observations, before any
normalisation; a replay agent keeps them only in a run with an expert, and
passes `None` otherwise, except UDRL, whose replay holds them anyway, and so
for every stored field (`next_action`, `return_to_go`, the `behaviour_*`
fields, ...) a run does not store. `next_actions` are the next actions the
target scored (`None` for a target on a state value, IQL's V(s')).
`next_values` is the value the target bootstrapped at s', before the
discount, the cut and the reward scale. `critic_subset` holds the indices of
the target critics whose minimum the target took, where it took a random
subset of them (REDQ's), and `None` where it took all of them.
`predictions()` is the critics' mean prediction at the batch's rows, and
`target_value_at(observations, actions)` their mean value at the target's
parameters; each runs only when an extension calls it. `replay_slots` is each
row's place in the replay (`ajax.buffers.utils.REPLAY_SLOT`), the same each
time the row is drawn, whatever its values round to (`None` without a replay).
The `behaviour_*` keys hold, per row, the distribution its stored action was
drawn from (the `buffer_fields`, below).

An extension never falls back to adding nothing, so a misplaced extension
cannot look like a result. One declaring the keys it reads (`batch_keys`) is
refused when the agent is built if the batch lacks them: `ImitationLoss` on
PPO, whose actor batch has no `pi_mean`. One reading a key it does not
declare raises when the program is built.

## What an extension declares

Besides its phases, an extension states what it needs as class attributes
(`buffer_fields`, `requires`, `provides`, `context`, `batch_keys`,
`expert_fields`, `sweepable` and others) which the agent reads when it is
built. [Writing an extension](writing-an-extension.md#what-an-extension-declares)
lists them. `buffer_fields` names replay fields beyond the agent's own:
`raw_next_obs` (the environment's own next observation; SAC, TD3, REDQ,
CrossQ, TQC, ASAC, RVISAC, AVG and IQL store it), `next_action`,
`return_to_go` and the `behaviour_*` fields (below).

`prioritises_replay` says the agent's replay draws its rows by priority
(`PrioritisedReplay`): the replay keeps a sum tree beside its rows
(`ajax.buffers.priorities`), and each sample carries `replay_probability`
and `replay_slot`. An extension replacing the critics' loss
(`critic_objective`) beside it sets `applies_importance_weights` and weighs
each row by `context.importance_weights`; one that does not is refused.

### The behaviour distribution of a row

An off-policy correction (Retrace, ReF-ER, V-trace) reweights a row by how
likely its action was under the policy that acted. The agents with a
tanh-squashed Gaussian actor record that policy per row when an extension
declares the fields (`ajax.buffers.utils.BEHAVIOUR_FIELDS`), in agent units,
as the actor that drew the action built them:

| Field | Shape | What it holds |
| --- | --- | --- |
| `behaviour_loc` | `[action_dim]` | the pre-tanh Gaussian's mean |
| `behaviour_log_scale` | `[action_dim]` | its log standard deviation |
| `behaviour_log_prob` | `[1]` | the log-density of the stored action, the tanh's Jacobian included, summed over the action's dimensions |

A row whose stored action is not the actor's draw holds:

| The row stores | `behaviour_loc`, `behaviour_log_scale` | `behaviour_log_prob` |
| --- | --- | --- |
| the uniform warm-up's draw | NaN | `-action_dim * log 2`, the uniform density on `[-1, 1]^action_dim` |
| an expert's or a warm-up chooser's action, one an `action`, `transform_action` or `choose_replay_action` extension put there, a prefill's or a dataset's row | NaN | NaN |

Which draw a row stores is read off its bits: two continuous draws are never
equal. Gain mode, a residual policy and CHEQ store the draw itself (the
actor's, or the warm-up's) and execute another action made from it, so their
rows hold that draw's values.
The fields cost `2 * action_dim + 1` floats per row. An agent refuses them
where a row holds no single draw: with memory (replayed windows) or with
SAC's `n_step` above 1. Each is a `None` key in the `on_target` and
`critic_loss` batches of a run that does not store it.
