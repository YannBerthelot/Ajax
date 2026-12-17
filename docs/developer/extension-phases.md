# Extension phases

The points of the training loop where an extension acts, what each hands
it, and what an extension declares. The [user guide](../guide/extensions.md)
shows how to use extensions, and [Writing an extension](writing-an-extension.md)
how to add one.

## The phases

An extension overrides one or more *phases*, the points of the training loop
where it may act. Every other phase keeps a default that changes nothing.

| Phase | When it runs | What it may do | Across a stack |
| --- | --- | --- | --- |
| `init_state` | once, on a fresh run | build the extension's state | one state per extension |
| `pretrain` | once, before training, on a fresh run | change the agent's state (clone the actor, pre-train a critic) | in list order, the replay's seeders (`ExpertPrefill`, `PriorData`, `RetainedDemonstrations`, `RLPD`) first |
| `reward` | after each rollout, before the agent's targets | replace the rollout's rewards, and update the extension's own state | in list order, each sees the previous result |
| `on_target` | at each critic update; on TD-JEPA at each predictor's (T_phi's, then T_psi's) | change the TD or value target, and log metrics | in list order, each sees the previous result |
| `critic_loss` | at each critic update | add a term to the critic loss, and log metrics | summed |
| `critic_objective` | at each critic update, on SAC, TD3, CrossQ, PPO and TD-JEPA (both predictors) | replace the critics' mean squared error by another regression loss of their predictions on the targets (`EVarEst`), reading the extension's state as the previous update left it and the collector's step (a schedule, a temperature or a dual, which its `on_target` steps); the agent keeps its own factors around it | one per stack |
| `actor_loss` | at each actor update | add a term to the actor loss, and log metrics | summed |
| `action` | at each collection step | replace the action the agent would take; after the warm-up's choice it may also write `replay_action`, the action the replay stores (`CHEQ`'s RL action) | the last proposal wins |
| `eval_action` | at each evaluation step, on the agents evaluating through the shared loop | replace the executed action | the last proposal wins |
| `transform_action` | at each collection step, before the action is chosen, in the losses and at evaluation | make the executed action a function of the policy's and the expert's; the replay stores the executed one, which the critics score | one per agent |
| `actuate` | at each collection step, after the action is chosen, and at evaluation | execute the chosen action through the expert (gain mode); the replay stores the chosen one | one per agent |
| `choose_warmup_action` | at each warm-up step (before `learning_starts`) | choose the warm-up's actions instead of the uniform ones, and say whether the expert took them (the replay flags those rows) | one per agent; the agents whose uniform warm-up takes one (<!-- agents: warmup-action -->SAC, ASAC, RVI-SAC, REDQ, CrossQ, TD3, IQL, DQN, AVG<!-- /agents -->) |
| `choose_replay_action` | at each collection step, as the replay stores the step | choose the action the replay row stores instead of the executed one | one per agent; the [replay agents](../algorithms/index.md#agent-families) but DAgger, and UDRL (<!-- agents: replay-action -->SAC, ASAC, RVI-SAC, REDQ, CrossQ, TQC, TD3, IQL, DQN, UDRL<!-- /agents -->) |
| `track_memory` | at each collection step, after the environment steps, on the agents on the shared collector | set the expert's memory after the step from the action applied (`BumplessTracking`); by default it is the expert's own step | the first one's |
| `post_update` | after each update; on a replay agent, after each iteration's last (`gradient_steps`) | change the agent's state (schedules, refreshes) | in list order |
| `eval_metrics` | at each evaluation | add metrics to the log | merged |
| `observe` | whenever an observation arrives, in collection and evaluation | append columns to it, stored with it (an observation feature) | in column order: the normalised ones, then the raw ones |
| `optimizer_settings` | when the agent is built and when a train call binds its extensions, on every agent but the world models (their optimisers are their own) | set `OptimizerConfig` fields of one network's optimiser, over the agent's reference: `{"critic": {"eps": 1e-3}}`, or the critic's `rate_scales` (`CRITIC_OUTPUT_BIAS` at 0 freezes its output bias; on TD-JEPA, whose "critic" is its predictors, `PREDICTOR_OUTPUT_BIAS`); a network the agent lacks is refused | merged; two setting one field differently raise |

The agent hands its stack (an `ExtensionStack`) to its training step, which
makes one call per phase: `apply_init` (every initial state, then every
`pretrain`), `adjust_value_targets`, `compute_extensions_critic_loss`,
`compute_extensions_actor_loss`, `apply_post_update` and `apply_eval_metrics`,
and `bind_critic_objective` once per update, before the critic's step.
Each call gets a random key of its own, on which the agent draws nothing else
(`init_state` and `eval_metrics` split it, one sub-key per extension). On an
empty stack a fold returns its input untouched and draws nothing. The `action`,
`transform_action` and `actuate` phases are the exceptions: the agent's
controller (its action pipeline, the shared collector and evaluation) calls
them directly ([which agent runs which phase](../guide/extensions.md#which-agent-runs-which-phase)).

## What a phase hands an extension

`on_target`, `critic_loss` and `actor_loss` hand the extension a `batch`
dictionary of the quantities at that point of the update. Every agent folding
a phase passes the keys of the first column; each agent lists the rest in its
`phase_batch_keys` (`ajax.SAC.phase_batch_keys`, for instance). The replay
actor-critics (SAC, TD3, REDQ, CrossQ, TQC, ASAC, AVG, IQL) share most of
theirs:

| Phase | Every agent folding it | The replay actor-critics add |
| --- | --- | --- |
| `on_target` | `observations`, `next_observations`, `rewards`, `gamma` | `actions`, `dones`, `reward_scale`, `raw_next_observations`, `next_a_expert`, `next_action`, `behaviour_loc`, `behaviour_log_scale`, `behaviour_log_prob` (None where nothing stores them), `next_actions`, `critic_subset` |
| `critic_loss` | `observations`, `targets` | `actions`, `next_observations`, `critic_params`, `critic_state`, `actor_state`, `return_to_go`, `replay_slots`, `behaviour_loc`, `behaviour_log_scale`, `behaviour_log_prob` |
| `actor_loss` | `actor_params` | `actor_state`, `observations`, `raw_observations`, `pi_mean`, `agent_loss`, `critic_state`; `actions` and `a_expert` on most (None without an `expert_policy`) |

PPO and APO add `terminated`, `truncated`, `gae` and `values` to `on_target`;
DQN and PQN add `actions`, `dones`, `reward_scale` and their `q_state`; APG's
`actor_loss` holds its `rollout` and `returns`. `pi_mean` is None for a
discrete policy. TD-JEPA's `on_target` is its predictors' (next section).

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

`gamma` is `None` for an average-reward agent. `dones` marks where the
target cut the bootstrap. `targets` is the target, held constant. The critic
(`critic_params`, or DQN's and PQN's `q_state`) and the actor
(`actor_params`) are the parameters being differentiated. `pi_mean` is the
actor's mean action. `raw_observations` are the environment's own
observations, before any normalisation; a replay agent keeps them only in a
run with an expert, and passes `None` otherwise, except UDRL, whose replay
holds them anyway. `next_actions` are the next actions the target scored
(None for a target on a state value, IQL's V(s')). `critic_subset` holds
the indices of the target critics whose minimum the target took, where it
took a random subset of them (REDQ's), and None where it took all of them.
`replay_slots` is each row's place in the replay
(`ajax.buffers.utils.REPLAY_SLOT`), the same each time the row is drawn,
whatever its values round to (None without a replay). The `behaviour_*`
keys hold, per row, the distribution its stored action was drawn from (the
`buffer_fields` below).
An agent's own keys are in its `phase_batch_keys`.

An extension never falls back to adding nothing, so a misplaced extension
cannot look like a result. One declaring the keys it reads (`batch_keys`) is
refused when the agent is built if the batch lacks them: `ImitationLoss` on
PPO, whose actor batch has no `pi_mean`. One reading a key it does not
declare raises when the program is built.

## What an extension declares

Besides its phases, an extension states what it needs as class attributes,
which the agent reads when it is built:

| Attribute | What it says |
| --- | --- |
| `buffer_fields` | replay fields beyond the agent's own that the extension reads: `raw_next_obs` (the environment's own next observation), `next_action` or `return_to_go`. An agent stores one only when an extension declares it, and refuses an extension needing one it cannot store; SAC, TD3, REDQ, CrossQ, TQC, ASAC, RVISAC, AVG and IQL store `raw_next_obs`. SAC, ASAC, RVISAC, REDQ, CrossQ and TQC, whose actor is a tanh-squashed Gaussian, also store `behaviour_loc`, `behaviour_log_scale` and `behaviour_log_prob` (below). |
| `expert_fields` | the fields holding an expert. The agent converts each one to [agent units](../guide/expert-guidance.md#the-expert), and a run whose extensions hold an expert keeps the replay fields only experts read. |
| `experts()` | the experts the extension calls itself, without a state, on the observations it is given. |
| `reads_agent_expert_actions` | the extension reads the expert's actions the agent stored at collection when its expert is the agent's own `expert_policy` (SAC, TD3, REDQ, CrossQ, TQC, ASAC, RVISAC, AVG, DQN, APO and DAgger store them). |
| `uses_expert_actions_as_policy_actions()` | the extension puts an expert's actions where the policy's go: as the actor's target, or as an action its critics score. Gain mode refuses it, since there the policy chooses gains. |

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
| `requires` | the capabilities it needs beyond those its phases imply (`needs()` returns them all; an extension whose needs depend on its options overrides it). |
| `provides` | the capabilities it gives the rest of its stack: `MCPretrain` provides `phi_star`. |
| `context` | the agent-context keys it cannot work without (`bind_to_agent`); an agent's `extension_context` lists those it binds. |
| `pretrain_context` | the `ExtensionContext` fields its `pretrain` reads (`update`, `buffer`: `PriorData`); an agent's `pretrain_context` lists those its loop fills. |
| `batch_keys` | per phase, the batch keys it reads beyond those every agent folding the phase passes (`reads()` returns them). |
| `reads_step_in_episode` | the extension reads each copy's step within its episode, which the agent then counts. |
| `reads_last_rollout` | the extension reads the agent's latest rollout (`state.last_rollout`), which an on-policy or incremental agent then keeps. |
| `action_slot` | where in the shared collector's action stage its `action` runs, before or after the warm-up's choice. |

`φ*` is a separate critic fitted to an expert's returns before training.
`MCPretrain` fits it (it provides `phi_star`); `OnlineBC`, `CriticBlend`,
`MCVarianceCorrection`, `ValueBox` and `PhiRefresh` read it (they require
`phi_star`). Without `MCPretrain` in the stack they would add nothing for the
whole run, or fail when the program is built, so the agent refuses them. `EDGEExploration` scores with `φ*` when it exists and with the
agent's own critic otherwise, so it needs no `MCPretrain`.
