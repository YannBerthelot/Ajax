# Changelog

Versions follow semantic versioning; before 1.0, a breaking change bumps
the minor version. Each release is tagged `vX.Y.Z` on main and published to
PyPI as `ajax-rl`.

## Unreleased

- **HL-Gauss critics on SAC, TD3 and REDQ** (Farebrother et al., ICML
  2024): `extensions=(HLGaussCritic(v_min, v_max, num_bins=101,
  sigma_ratio=0.75),)` from `ajax.extensions.classification`. Each critic
  outputs logits over the bins of `[v_min, v_max]`, every reader of Q reads
  the expected bin centre, and the critics train on the cross-entropy
  against a Gaussian histogram of each TD target. The transform is
  `ajax.distributional.HLGauss`; the extension fills a new phase,
  `critic_head`, which a stack holds at most once and never beside a
  `critic_objective`. The head is a pytree on the critic's train state, so a
  later head may hold state (PopArt's statistics) that `post_update`
  updates and every reader of Q then sees. CHEQ takes a head with
  `mask_rate=1.0` only, as it takes EVarEst, HeldMembers with
  `member_critics=False` only, and PrioritisedReplay not yet, as it
  refuses an objective that would drop its importance weights. Without the
  extension nothing changes.
- **A run names its process after its job.** When `$LAB_NAME` (set by the
  labd scheduler to `<project>/<job id>`) or `$AJAX_PROCESS_TITLE` is set,
  `train()` sets the process title to it, so htop and nvidia-smi show it
  instead of the interpreter's path. New dependency: `setproctitle`.
- **Prioritised experience replay on SAC and TD3.**
  `PrioritisedReplay(alpha=0.6, beta0=0.4, eps=1e-6)`
  (`ajax.extensions.prioritised`) draws each replay row with probability
  proportional to `(|delta| + eps)^alpha` (Schaul et al., 2016), from a sum
  tree kept beside the rows (`ajax.buffers.priorities`). Each row's squared
  error is weighed by its importance weight, with `beta` annealed to 1. New
  rows take the largest priority so far, and twin critics give a row their
  larger `|delta|`. Two new phases: `importance_weights`, and
  `replay_priority`, which lets an extension give its own error in place of
  `|delta|`. An extension replacing the critics' loss declares
  `applies_importance_weights`. The feature works with host replays, sweeps
  and checkpoints. Without the extension, training is unchanged.
- **Exploration options for SAC's ensembles.** `HeldMembers` trains
  `num_members` member actors beside SAC, each with its own temperature and,
  by default, a critic with a fixed random prior (`critic_prior_scale`,
  sweepable); each training episode runs SAC's actor with probability
  `scored_share`, else one member, for the whole episode. `PinkNoise`
  replaces SAC's white action noise with colored noise (Eberhard et al.,
  2023), one sequence per env and episode. `TrainingEpisodes` logs each
  finished training episode's return, length and action autocorrelations.
  The new `after_collect` phase hands extensions each collection step on the
  replay agents, and `LoggingConfig(episode_returns=True)` logs each
  evaluation episode's return (`Eval/episode returns`).
- **`hpo.confirm` resumes and reports its progress.** With `out_dir`, each
  interim's scores are written as it ends and each train call checkpoints
  itself, so a stopped confirmation resumes where it stopped; a folder
  holding another confirmation is refused. labd's progress file now holds
  the share of the `K` interims done; before, each interim's train call
  wrote its own share, so the file read 1 for hours.
- **Helpers other modules use have public names**:
  `controller.observe_inputs`, `create.EnvBuild`, `create.build_record_of`,
  `create.rebuild_for_evaluation`, `utils.action_centre_and_half_range`,
  `hpo.search.progress_kept_from_train`, `read_record`, `write_record`,
  `sharing.borrow_encoder`, `wrappers.FINAL_OBS_KEYS` and
  `wrappers.call_if_any`. The underscore names stay as aliases until 0.11.
- **Craftax and Navix by id**, each behind its own extra
  (`ajax-rl[craftax]`, `ajax-rl[navix]`): `craftax:Craftax-Symbolic-v1`,
  `craftax:Craftax-Classic-Symbolic-v1` and `navix:<any Navix id>`, with
  flat observations and discrete actions. Craftax's time limit is a
  truncation in Ajax, not a death. Pixel ids and `action_repeat` are
  refused.
- **ActionMask on DQN and PQN.** Masked Q-values give the greedy action,
  evaluation and the bootstrap maximum over legal actions only, and epsilon
  and warm-up draws are uniform over legal actions. ActionMask now requires
  the `legal_action_mask` capability.
- **Settings that reach no training are declared inert** (`inert` on the
  agent class): `torch_linear_init` on TD3, TQC, DQN, ASAC and REINFORCE,
  and DAgger's `bootstrap_truncations`. Sweeps refuse them with their
  reason instead of grouping them.
- **Episodes in the logs.** `agent.log_episode(state, logging_config,
  step, ...)` records one evaluation episode after a `train` call, the one
  `agent.evaluate` scores, and logs it with its return to the run's
  TensorBoard (a GIF image and `episode/return`) or W&B (a video, or a page
  on Brax). Envs with no drawing are refused, naming `draw=`.
- **A command line.** `python -m ajax train AGENT ENV [--preset NAME]
  [--steps N] [--seeds N] [--set key=value ...] [--out DIR]` trains an
  agent, writes `config.json` and `evaluations.npz`, and prints each seed's
  mean return at the last evaluation; `python -m ajax list` lists agents
  and presets. Values are read as Python literals, never run. The package
  installs the same as an `ajax` command.
- **Train options travel as one object.** `ActorCritic.train` builds a
  frozen `TrainCall` (total steps, evaluation episodes, env, optimizer and
  network configs, extensions, run ids, logging, start and end steps) and
  every agent family's `make_train` takes it whole, so a new train option
  is one field instead of five signatures. `make_context` keeps its keyword
  form; an option given twice raises a TypeError naming it. No number moves.
- **Sweeps over settings that change shapes.** `train(sweep=...)` now
  groups configurations by the settings that change array shapes (network
  widths, `batch_size`, `n_envs`, `n_epochs`, SAC's `gamma` with
  `n_step` > 1), runs one ordinary sweep per group and joins the
  evaluations in the caller's member order; the state is a list, one per
  group, which resumes the call. These settings were refused before.
- **ActionMask** masks illegal actions of discrete policies (Huang and
  Ontañón, FLAIRS 2022): `ActionMask(legal_actions)` maps observations to
  a boolean mask, stores it with each row, and sets illegal logits to
  -1e8 for sampling, log-probabilities and entropy. PPO, APO, REINFORCE
  and UDRL; continuous actions and the DQN family are refused.
- **Results as rows.** `Evaluations.to_records()` gives one row per run
  and evaluation (seed, the swept values, timestep and every logged
  metric), and `to_frame()` the same as a pandas DataFrame (pandas is
  imported only when called). `save(path)` and `Evaluations.load(path)`
  keep evaluations in an .npz file, with no pickle.
- **Evaluation on another environment.** `agent.evaluate(state, episodes,
  seed, env=..., env_params=...)` evaluates a trained agent on a held-out
  environment or with other env params, and refuses one whose observation
  shape or kind of action differs from the training environment's.
- **PPO stores the expert's actions**, as APO does: ImitationLoss and the
  other cloning extensions now work on PPO with an expert that carries
  memory between steps. PPO without an expert is unchanged.
- **The networks' trunk options are declared once.** `Actor`, `Critic` and
  `MultiCritic` inherit their 14 shared options from a `Trunk` base in
  `ajax.networks.networks`, and those options are now keyword-only (every
  call in Ajax and its known users passes them by name). The parameter tree
  is unchanged, and a test now pins it.
- **TD3+BC is its own extension.** `ajax.extensions.offline.TD3BC(alpha=2.5)`
  (Fujimoto and Gu, 2021) replaces `ImitationLoss(target="replay",
  alpha=...)`, which still works as before. The D4RL preset and the docs
  use TD3BC; its runs log `td3bc/term` and `td3bc/mse`.
- **Smaller consolidations.** TD3 and IQL share one summed critic loss
  (`ajax.agents.critics.compute_summed_critic_loss`; IQL's own wrapper is
  now `compute_critic_loss`). Instrumentation's helpers that other modules
  import have public names, the old ones kept as aliases.
  `ajax.types.FloatOrCallable` is now an alias of `ajax.schedule.Schedule`.
- **UDRL collects through the shared collector.** Its own copy, which had
  already drifted once, is gone; the collector gains an `ObservationTail`
  hook for the columns an agent appends to its observations (UDRL's
  command). One number moves: without an acting extension UDRL now records
  the expert's share as 0, as every other agent does, where it was NaN.
- **APO's advantage normalisation stays finite with one trained row.** With
  `normalize_advantage=True`, a rollout with a single trained row made every
  advantage NaN (the unbiased deviation's n - 1 was 0); its counts are now
  floored at 1. Rollouts with two or more trained rows are unchanged.
- **The replay steps return the agent state alike.** `update_steps.policy_step`,
  the actor step, returns the agent state with the stepped actor, as
  `critic_step` does with the stepped critic. `actor_step`, which returned
  the actor state alone, still works with a FutureWarning and goes in a
  later release.
- **The replay agents' train shows its arguments.** `help(SAC.train)`, IDEs
  and the API pages list train's documented parameters for every replay
  agent, instead of `*args, **kwargs`. The checks it ran after training move
  to a `check_result` hook on `ActorCritic`, with the same errors.
- **One core for the soft actor-critics.** SAC, ASAC, AVG, CrossQ, REDQ,
  RVI-SAC and TQC build their networks and temperature through
  `ajax.agents.soft_actor_critic` and `create_temperature_state`; the five
  replay agents share one wiring base, and the seven share their
  capabilities and log types. Each agent keeps its own equations and key
  scheme, and its old log names still import. Training is unchanged to the
  bit.
- **One module for the policy-gradient agents' shared pieces.** PPO, APO
  and REINFORCE take their update logs, policy metrics, initial state,
  extension loss terms and (PPO and REINFORCE) advantage normalisation from
  `ajax.agents.policy_gradient`. Their old names still import. Training is
  unchanged to the bit.
- **octax 0.2.** `octax:` games build on octax 0.2, which stores the
  emulator's screen packed into bits; the image's shape now comes from the
  frames octax's reset returns. On octax 0.2 a game with levels named
  without one (`octax:space_flight`) builds its first level, as octax does.
- **evaluate's outputs have names.** `ajax.evaluate.evaluate` returns an
  `EvaluationResult` (mean_return, entropy, average_reward, value_bias,
  episode_length, expert_return), or with a controller's choosers a
  `ControlledEvaluationResult` that adds expert_share. Both are named
  tuples, so unpacking by position works as before.
- **FB has a wiring module**, as the other agents do: its declarations,
  checks and metric classes are in `ajax/agents/FB/wiring.py`, and FB.py
  holds the algorithm. REDQ's ensemble divergence diagnostics move to its
  wiring module. Every name still imports from where it did.
- **Policies that run without Ajax**: `ajax.export.export_policy` saves a
  trained policy, its parameters included, as a `jax.export` program that
  any process with JAX can load and call on a batch of observations. It
  needs the new `export` extra (`pip install "ajax-rl[export]"`). Policies
  that carry memory between steps are refused.
- **Checking an environment you wrote**: `ajax.environments.check_env`
  lists, in one error, each way a JAX environment would fail in Ajax (spaces,
  shapes and dtypes, jit and vmap, the end of an episode and auto-reset),
  with what to change.
- **Results over several tasks**: `ajax.stats.probability_of_improvement`
  and `ajax.stats.performance_profile` (Agarwal et al., 2021), with
  intervals from a bootstrap that resamples each task's runs on its own.
- **Environment code in smaller modules.** `ajax.environments.interaction`
  is split into `env_io` (reset, step and what a step reports), `acting`
  (policies and action pipelines) and `expert_acting` (the expert's state
  and actions); the collector stays in `interaction`, which still exports
  every name it did. TD-MPC2's and TDMPC2MultiTask's defaults come from
  `TDMPC2Config`. Training is unchanged to the bit.
- **TD-JEPA's readers**: `infer_task`, `task_actions` and
  `successor_features`, as FB's, with a "Reading a trained model" section on
  its page.
- **Progress outside labd**: the progress file is read from
  `AJAX_PROGRESS_FILE`, then `LAB_PROGRESS`. `ajax.prune_compile_cache`
  prunes the compile cache from user code.
- **Docs**: a troubleshooting page with a glossary; a shorter README (one
  speed figure, "What is in Ajax" in place of "Why Ajax"); FB and TD-JEPA in
  the compatibility table; the performance pages name the agents the CPU
  benchmark lacks.
- **SAC's critics as an ensemble.** Three options, off by default; the
  default run is unchanged to the bit.
  - `ensemble_target`: `"min"` (SAC's), `"mean"` (one target from the
    members' mean) or `"own"` (each critic bootstraps on its own target
    network). Under `"mean"` and `"own"` the actor maximises the mean.
  - `critic_prior_scale`: each critic adds a fixed random prior network
    times this scale, online and in the target (Osband et al., 2018).
  - `SUNRISEExploration`, an extension: SUNRISE's upper-confidence action
    choice during collection (Lee et al., 2021), the best of a few policy
    samples by the members' mean plus `ucb_lambda` times their spread.
- **FB's forward members trained apart.** Three options, off by default;
  the default run is unchanged to the bit.
  - `share_forward_embeddings=False`: each member of F is a whole network
    of its own, initialised apart. B stays one, shared.
  - `ensemble_target`: `"min"` (the paper's), `"mean"` or `"own"` (each
    member regresses on its own target network's measure), as SAC's. Under
    `"mean"` and `"own"` the policy maximises the members' mean.
  - `forward_prior_scale`: each member adds a fixed random prior network
    times this scale, online, in the target and in `agent.forward`
    (Osband et al., 2018).
  - SAC's `bootstrap_value` and `ENSEMBLE_TARGETS` now live in
    `ajax.networks.ensembles`; the old import paths still work.
- **Fixed: long packed runs saving checkpoints stalled.** After a save,
  `train(checkpoint_path=...)` goes on in a new call, which compiles again.
  `checkpoint_every` counted that compile as training and timed it as a
  piece. A run whose compile outlasted `checkpoint_every` (250 packed SAC
  Hopper runs on Warp: 15 min) trained one tick and saved, over and over.
  The timer now starts after a call's first piece, and that piece no longer
  sets the piece length.
- **Fixed: 1-tick checkpoint pieces never growing back.** A piece grew back
  only when it trained in under a quarter of its 1 s target. With 250 packed
  runs, a piece's fixed cost alone was 0.3 s, so 1-tick pieces stayed at
  1 tick. Pieces now grow back under half the target, the mirror of the
  bound that shrinks them (twice the target).
- **Fixed: a resumed packed run saving after one piece.** A packed run
  resuming from a save traces its training once without running it, to
  find the leaves its seeds share. That trace carried the call's stop, which
  started its save timer there, so every resumed call saved after its first
  real piece: 250 packed SAC Hopper runs saving hourly trained one tick an
  hour. The trace now runs without the stop.
- **Fixed: packed runs saving checkpoints trained in tiny pieces.** Packed
  runs train under `jax.vmap`, where waiting on a value returns at once, so
  `train(checkpoint_path=...)` timed each piece by its dispatch and picked
  its length from noise, then never let it grow. 250 SAC Hopper runs on Warp
  trained in 4-tick pieces or shorter, each paying a piece's fixed cost: 0.5
  steps/s a run. A piece is now timed once its work is done, and grows back
  when it trains in under a quarter of its target.
- **Docs, docstrings and errors brought in line with the code.** A review
  of the whole library rewrote the docs, docstrings and comments that had
  drifted from what the code does, and dropped one-machine timings from the
  README and the installation page. No training numbers change.
  - Clearer errors: an unknown Gymnasium MuJoCo id suggests its `mujoco:`
    form; `ajax.compare.estimate` and the manifold embeddings name the
    extra they need; DreamerV3 says it does not encode images yet; TD-MPC2
    points terminating tasks at `episodic=True`; APG's `lr_schedule` error
    names both accepted values.
  - Three user-facing warnings now point at the caller's line.
  - MC and Bellman pretraining no longer print debug lines during training.
  - Removed `ajax.extensions.pretrain.collect_and_store_expert_transitions`,
    which nothing called: call `collect_prefill_transitions`, then
    `store_expert_transitions`.
  - Removed the alias `sg` (for `jax.lax.stop_gradient`) from DreamerV3's
    learner and world model modules.
- **Fixed: bugs found by the same review.** Default training is unchanged;
  numbers move only in the settings named.
  - `train(checkpoint_path=...)`:
    - episodic TD-MPC2 with several seeds no longer stops with "the seeds'
      n_updates differ";
    - a file written by `agent.save` gets an error saying to pass it as
      `initial_state`, instead of a `KeyError`;
    - a resume under other agent arguments or evaluation settings
      (`num_episode_test`, `log_frequency`, `evaluate_last_fifth_only`) is
      refused, naming each difference;
    - under the default logging, evaluations stay where the run without
      saves puts them, under one progress printer.
  - phi* (`MCPretrain`) is read without the online critic's random prior
    (`critic_prior_scale`), and `MCPretrain` refuses critics it cannot read
    phi* through (`share_encoder`, `critics_share_encoder`, quantile and
    memory critics).
  - REDQ reads its 0.2 temperature at the first update only, then
    `alpha_init`, even when `alpha_update_start` holds the temperature back.
  - AVG with `num_critics` above 1 regresses every critic on the target,
    not only the lower one.
  - IQL's online cosine decay of the actor's learning rate ends at the
    actor's last optimiser step under `gradient_steps`, `train_frequency`,
    `policy_update_start` and `learning_starts`.
  - A run without a `run_name` is named by its run id alone, not
    `None_<run id>`.
  - Pruning the compile cache skips files another process removes meanwhile.
- **Refused: settings that failed late, silently or with NaN.** Every
  default and preset still runs; the error names the setting and what to do.
  - Counts of 0 or out of range: REDQ `subset_size` (at most `num_critics`)
    and `num_critic_updates`, SAC `num_critic_updates`, CrossQ and TD3
    `policy_delay`, TD3 and AVG `num_critics`, DQN `target_update_interval`,
    DAgger `iteration_steps`, UDRL's counts and sizes.
  - `seed=[]`, repeated seeds, and a sweep field given one value or a string.
  - Extension settings: `BiasVorePenalty`, `CriticBlend`, `CriticDiagnostics`,
    CHEQ's band and rates, JSRL's counts, `ExpertWarmup`, `ExpertGains`; CHEQ
    with a critic objective other than MSE (EVarEst) below `mask_rate=1`;
    `MCPretrain` with fewer than 256 transitions a rollout.
  - Options that were accepted and ignored: PQN's
    `penultimate_normalization=True`, `physics=` on an env outside MuJoCo
    Playground, `precision="bfloat16"` on agents reading images.
  - An FB backward map not ending on the sphere, UDRL in `final_evaluation`,
    an AdaStop comparison naming an unknown agent, a `CNNSpec` whose tuples
    differ in length, clashing evaluation-metric names, `draw=` frames that
    are neither integers nor floats.
- **Fixed: more bugs found by the review.** Default training is unchanged;
  numbers move only in the settings named.
  - Checkpoint files and their folder are synced to disk before and after
    the rename, so a power loss cannot leave an empty last save.
  - UDRL's previous-reward feature reads the env's own reward under
    `normalize_rewards`, as evaluation does; with no warm-up it counts its
    phases from the first episode.
  - `train_curriculum(reset_optimizer=False)`: the warmup-cosine schedule
    spans all stages, so two stages train as one run; stages with another
    horizon or controller are refused.
  - DreamerV3 resumed in another precision keeps a host ring in host memory.
  - TD-JEPA whitens its goals at full matmul precision on GPUs.
  - `BiasVoreDecomposition` reads the agent's gamma and reward scale; EDGE's
    fixed gate draws once per env; `PhiRefresh` refreshes on every multiple
    of `interval` whatever `n_envs`; MC pretraining shuffles its rows on each
    pass, and its docs describe the bias of returns cut at time limits.
  - A hand-built Brax or Playground env is evaluated as built, not rebuilt
    from its class name; a gymnax env is never taken for a Brax one;
    `RetainedDemonstrations` keeps MinAtar's pixel packing.
  - `evaluations.by_configuration` labels rows with their own call's sweep.
  - ASAC sweeps `target_entropy_per_dim` when `fixed_alpha=False`.
  - Metrics: IQL logs V's loss before its step, APO averages its diagnostics
    over the rows its losses use. A stop request on replay agents lands one
    tick earlier.
  - Signal handlers set outside Python stay in place; integer `draw=` frames
    are read as colours from 0 to 255.

## 0.9.0

2026-12-19. What a user of 0.8.0 meets:

- **Replays take less memory.** A replay stores each observation once,
  packs 0/1 images, and can live in host memory (`replay_on_host`) or keep
  16-bit observations.
- **Long runs survive interruptions.** `train(checkpoint_path=...)` saves
  as it goes and on Ctrl-C or SIGTERM, and the same call resumes. Runs on
  Gymnasium and MuJoCo Warp now resume too.
- **Sweeps reach nearly every setting**, extensions' fields included, in
  one program, and `train` checks a sweep before compiling it.
- **`ajax.stats`**, the IQM and its bootstrap intervals, and an
  experimental **`ajax.hpo`**, hyperparameter search.
- **FB**, forward-backward representations, offline and zero-shot.
- **Two extensions, EVarEst and gSDE**, and new phases to write others:
  replace the critics' loss, set a network's optimiser.
- **More seeds train faster on large images**, such as octax's games.
- **Each agent's main file holds the algorithm alone**, the rest beside it.

Some changes are breaking: CHEQ's and `APG.contextual_controller`'s results,
the replay's layout, and a few helpers' names and signatures. "Upgrading
from 0.8.0", after the changes, says what to do for each.

### Memory and speed

- **Breaking: a replay stores each observation once.** A row's next
  observation is almost always the next row's, so the replay agents' ring
  keeps `obs` alone and reads `next_obs` off the next row when it samples.
  The rows where the two differ, mostly episodes a time limit cut, keep
  theirs in a small store of final observations. The batches are the same.
  Hopper's 30-seed 1M-row replay falls from 3.13 to 2.01 GiB.

  `replay_final_share` sizes that store, as a share of the replay's rows:
  - `"auto"`, the default, is 1 / the environment's time limit in agent
    steps, all that cut episodes can need. Where the environment declares no
    limit it is 0.1, with a warning.
  - `"auto"` stores `next_obs` whole, as before, where no share is a bound
    (FB, TD-JEPA, offline training, `PriorData`) and for limits under 10
    steps. With CHEQ, which rewrites the last observation, `next_obs` is
    always whole.
  - `None` always stores `next_obs` whole.

  A run can stop early for this: an environment that also cuts episodes by
  its own rule, or a share set too low, can need more places than the store
  has. The run then stops at the end of the chunk, before a save, and the
  error names a share that is enough.
- **A replay packs boolean observations**, 8 cells to a byte. With each
  observation stored once, a 10-seed Breakout DQN's 1M-row replay in host
  memory falls from 7.60 to 0.65 GiB.
- **A replay can live in host memory.** `replay_on_host=True`, on every
  agent of the shared replay, keeps the rows in pinned host memory and
  copies each batch to the device. A run trains to the same numbers. Its
  rows also stay in host memory when it resumes, whether its seeds train
  together, one after another, in groups or over `devices`. For 30
  SAC seeds on Hopper at 270,000 steps on an L40S, the GPU peaked at 0.45 GB
  instead of 2.15, for 2% more time
  ([Performance](docs/guide/performance.md#the-replay-in-host-memory)).
- **A replay can keep 16-bit observations**, for exploratory runs:
  `replay_obs_decimals=2` rounds them to two decimals (Grossman and
  Plancher, ICRA 2023) and `replay_obs_float16=True` stores float16, for
  ranges as wide as Humanoid's. Both halve the observations' memory.
  Updates then read rounded observations, so reproductions keep the default,
  float32.
- **A run trained in several calls compiles its programs once.** The replay
  is sized for the run's horizon (`total_timesteps`) in the first call, so
  no later call grows it, and resumed calls load their programs from the
  compile cache. A run told a far horizon holds that horizon's replay from
  its first call.
- **More seeds train faster on large images.** Seeds batched together run a
  large convolution one seed at a time instead of as one grouped
  convolution. On octax's games with 50 seeds on an L40S, PPO went from
  53,000 to 102,000 env steps a second and PQN from 60,000 to 123,000.
  MinAtar's smaller network keeps its batched program. octax:brix is back in
  the speed comparison, timed again with this change.

### Checkpoints and resuming

- **`train(..., checkpoint_path=path)` saves the run as it goes**, every
  `checkpoint_every` seconds (15 minutes by default), and on SIGINT or
  SIGTERM, when it raises `ajax.interrupt.TrainingInterrupted`. The same
  call made again resumes, returns what the uninterrupted call returns, and
  removes the file. It works with a sweep, but not with `runs_at_once` or
  `devices`, on a Gymnasium environment, or for an agent that trains in one
  program, such as APG
  ([Checkpoints and resuming](docs/guide/checkpoints.md)).
- **A run on a Gymnasium environment resumes.** Its state now holds what the
  Python simulators need, and a run cut and resumed on Hopper or Ant
  computes the uncut run's evaluations and state exactly. As every other
  resume, it takes over the state it is given: save that state first to use
  it again.
- **A run of several seeds on MuJoCo Warp resumes**, and trains in groups
  (`runs_at_once`) or over `devices`. Warp keeps one contact buffer for all
  its worlds, which Ajax took for a row per seed.
- **A resumed run of several seeds runs the fresh run's program.** The two
  programs rounded apart, and training amplified the difference. SAC's split
  runs on Hopper now match the uninterrupted run bit for bit.

### Sweeps

- **Every number an agent or an extension takes sweeps unless its class
  says why not.** Fields annotated `float` join `train(sweep=...)` with no
  declaration, and a refusal gives the reason listed in `unsweepable`. An
  extension's fields are named `"<class>.<field>"`:
  `sweep={"MEW.speed": [1e-6, 1e-4]}`.
- **Implementation details sweep too**, on every agent of the shared loop:
  `adam_eps`, `max_grad_norm`, `normalize_observations`,
  `normalize_rewards` and two new settings. `bootstrap_truncations=False`
  stores a time limit as a termination, as ppo2 and CleanRL do, and
  `torch_linear_init=True` starts every layer as torch's `nn.Linear`. PPO
  adds `clip_value_loss`, `normalize_advantage` and `observation_clip`.
  On/off settings take 0 and 1, and a bound's "none" is `inf`.
- **`train` checks a sweep before compiling it.** A swept field must trace
  as a number, reach what the members train, and leave nothing of the
  agent's own value in their program. Otherwise `train` refuses it and says
  which of the three failed.

### Statistics and hyperparameter search

- **`ajax.stats`: the IQM and bootstrap intervals over seeds**, as rliable
  reports them (Agarwal et al., NeurIPS 2021): `iqm`, `interval` for one
  arm, and `paired_difference` for arms trained on the same seeds.
- **Experimental: `ajax.hpo`, hyperparameter search on few, wide
  processes.** It has been validated on PPO CartPole only, and its API may
  change in any release.
  - `hpo.search` runs Hyperband's brackets (Li et al., JMLR 2018) over
    candidates BOHB proposes (Falkner et al., ICML 2018), each bracket one
    sweep, narrowed as it cuts.
  - `hpo.search_funnel` searches wide on few seeds and spends more on the
    best, shared by one worker per GPU.
  - `hpo.confirm` tests the pick against baselines on fresh seeds, and
    `hpo.pilot` measures whether a task's early ranks foretell its final
    ones.

  Both searches restart from their last save
  ([Hyperparameter search](docs/guide/hyperparameter-search.md)).

### Agents

- **FB: forward-backward representations** (Touati and Ollivier, NeurIPS
  2021; Touati, Rapin and Ollivier, ICLR 2023). `ajax.FB` learns offline,
  from transitions without rewards, a policy for every task vector. The
  vector of a reward comes from `agent.infer_task` (for the policy) or
  `agent.reward_vector` (for values). Its updates match the authors' code to
  float32 rounding; no learning results are recorded yet.
- **A replay agent can take several gradient steps per tick:**
  `gradient_steps`, as Stable-Baselines3's. With
  `gradient_steps_repeat="critic"` the actor and the temperature step only
  on the tick's last update, as in REDQ.
- **Actions in the environment's units.** PPO and REINFORCE take
  `action_units="env"`, which clips the Gaussian's sample to the
  environment's box, as Stable-Baselines3 does, instead of mapping
  `[-1, 1]` onto it.
- **Breaking: `APG.contextual_controller` follows its reference's code in
  three more places** (Busetto et al., 2024). It descends that code's loss
  (`objective="reference_mse"`, a new setting of APG), its transformer uses
  the exact GELU, and its PID has no derivative term at an episode's first
  step. Plain APG is unchanged.
- **The critics' residual is logged**, as `value/residual_mean` (positive
  for an overestimate) and `value/residual_var`, by SAC, TD3, CrossQ,
  RVI-SAC and PPO.
- **More updates checked against their originals:** DQN (CleanRL),
  REINFORCE (Spinning Up), IQL (the authors' code) and DAgger's fit
  (`imitation`) match to float32 rounding on the updates recorded.

### Extensions

- **EVarEst** (Berthelot et al., EWRL 2025): the critics regress on
  `alpha * bias^2 + (1 - alpha) * variance` of their residuals; `alpha=0` is
  AVEC's residual variance.
- **gSDE**: `GSDE(sample_freq=n)` gives PPO, APO and REINFORCE
  state-dependent exploration noise, as Stable-Baselines3's `use_sde=True`.
- **An extension can replace the critics' loss.** The phase
  `critic_objective(predictions, targets, ext_state, context)` takes the
  place of the regression loss of SAC, TD3, CrossQ, RVI-SAC, DQN, PPO and
  TD-JEPA. A stack holds one such extension, and PPO takes one only with
  `clip_value_loss=False`.
- **An extension can set its networks' optimisers**, with the phase
  `optimizer_settings()`. `OptimizerConfig.rate_scales` scales the learning
  rate of the parameters under a path, and 0 freezes them.
- **Extensions reach TD-JEPA's predictors** as they reach SAC's critics.
  They are a new capability, `vector_critic`; extensions that read one value
  per row now need `value_critic`.
- **A replay row can keep the distribution its action was drawn from.** An
  extension asks for `behaviour_loc`, `behaviour_log_scale` and
  `behaviour_log_prob` through `buffer_fields`, on SAC, ASAC, RVI-SAC, REDQ,
  CrossQ and TQC.
- **Breaking: CHEQ draws a row's masks from its place in the replay**, not
  from its values. One rounding step in a value drew other masks, so a sweep
  with CHEQ trained apart from its separate runs.

### Environments and logging

- **An environment can vary with the run's seed.** A task defining
  `for_seed(self, seed)` trains and evaluates each run on its own variant,
  the same alone or packed with other seeds ("A task per seed" in the
  environments guide).
- **A run under labd reports its progress:** with `LAB_PROGRESS` set,
  `train` writes its share done to that file.

### Fixes

- RVISAC crashed at its first update with `centering=ReferencePoint(...)`.

### The code's layout and names

- **Every agent's source reads as the algorithm.** `<Agent>.py` keeps the
  hyperparameters, the initial state, the update and its losses. What agents
  share is in `wiring.py` beside it, and presets are in `presets.py`. The
  agents' classes and functions still import from
  `ajax.agents.<Agent>.<Agent>`, and each agent's page lists where its
  defaults come from.
- **Clearer names for shared training helpers.** The old names are listed
  below; they still work, with a warning.

### Upgrading from 0.8.0

Agents not named below train to the same numbers as in 0.8.0 from the same
seed, but for float32 rounding on large images (octax's) and in runs of
several seeds resumed part-way. Their 0.8.0 checkpoints resume.

- **CHEQ's results change**: it draws other masks. *What to do:* compare
  runs of this version, and run baselines with CHEQ again. No setting brings
  the old masks back.
- **`APG.contextual_controller`'s results change**: another loss, the exact
  GELU and no derivative term at an episode's first step. *What to do:*
  - `objective="return"` descends 0.8.0's loss, and
    `pid=PIDHeadConfig()` (`ajax.modules.pid_head`) keeps its PID.
  - The GELU has no argument here. Plain APG with
    `memory=MemoryConfig(..., gelu_approximate=True)`, the default there,
    keeps 0.8.0's.
  - A controller trained by 0.8.0 loads, its parameters unchanged, but acts
    slightly differently with the exact GELU.
- **A replay's state has another layout.** It keeps no `next_obs` of its own,
  and MinAtar's images are packed. *What to do:*
  - Code that reads `buffer_state.experience["next_obs"]` or the images
    reads `ajax.buffers.utils.whole_rows(buffer_state)`, or passes
    `replay_final_share=None` to keep `next_obs` stored.
  - A 0.8.0 checkpoint resumes as it is: the restore moves it to the new
    layout, or keeps `next_obs` where `replay_final_share=None`. A
    checkpoint saved by 0.9.0 does not load in 0.8.0.
  - On an environment with no declared time limit, set `replay_final_share`
    to 1 / its limit in agent steps. That also silences the warning.
  - If a run stops because its final observations overflowed, pass the share
    the error names. With `checkpoint_path`, the same call then resumes from
    the last save.
- **Changed signatures:**
  - `ajax.agents.recurrent.compute_rollout_values` takes `num_minibatches`
    instead of `pieces`, and itself chooses whether to value the rollout in
    chunks (only a critic with a convolution does).
  - `ajax.extensions.cheq.row_masks` takes `slots`, the rows' places in the
    replay, instead of `rows`.
  - `PPO.minibatch_step` takes `minibatch_scheme` instead of `split`.
  - TD-JEPA's `compute_representation_losses` takes `targets` and
    `objective` instead of `target` and `discount`.
  - The `ValueAuxiliaries` of SAC, TD3, RVISAC and PPO, and
    `ajax.agents.critics.CoreCriticAux`, need `residual_mean` and
    `residual_var`. An agent that builds one itself passes them on from the
    critic loss's.
- **Removed:** `ajax.agents.minibatch.observations_as_read`
  (`train_on_minibatches_for_epochs` now reads the observations back itself)
  and `ajax.extensions.centering.reference_scorer` (use
  `ajax.agents.centering.reference_reader`).
- **Extensions of your own:** one that requires the capability `critic` and
  reads one value per row should require `value_critic`, since `critic` now
  includes TD-JEPA's vector predictors.
- **Renamed, the old name working with a `FutureWarning`** until a later
  release:

  | Module | 0.8.0 | 0.9.0 |
  | --- | --- | --- |
  | `ajax.schedule` | `at` | `schedule_value_at` |
  | `ajax.agents.update_steps`, `ExtensionStack` | `apply_on_target` | `adjust_value_targets` |
  | `ajax.agents.minibatch` | `RolloutSplit` | `MinibatchScheme` |
  | | `choose_rollout_split` | `choose_minibatch_scheme` |
  | | `check_rollout_split` | `check_minibatch_scheme` |
  | | `run_epochs` | `train_on_minibatches_for_epochs` |
  | `ajax.networks.sharing` | `with_critic_encoder` | `use_critic_encoder` |
  | `ajax.agents.recurrent` | `predict_value_in_pieces(pieces=)` | `predict_value_in_chunks(num_chunks=)` |
  | `ajax.controller`, `TrainContext` | `make_scored_actions` | `executed_action_maps` |
  | `ajax.controller` | `ScoredActions` | `ExecutedActionMaps` |
  | `ajax.agents.temperature` | `keep_actor_then_update_temperature` | `apply_actor_step_when_due_then_update_temperature` |

  Two of them changed more than their name. `ExecutedActionMaps`' fields are
  `at_obs` and `at_next_obs`, where `ScoredActions` had `map_actions` and
  `map_next_actions`; the old field names are gone.
  `train_on_minibatches_for_epochs` takes `cut_into_minibatches` and
  `gradient_step` as keywords, where `run_epochs` had `minibatches` and
  `step`, and it adds an `entropy_key` to each minibatch.

## 0.8.0

2026-12-02. What a user of 0.7.0 meets:

- **MinAtar's games train with MinAtar's network by default**, so MinAtar
  results differ from 0.7.0's; `cnn_image_shape=None` keeps the MLP. The
  benchmark's MinAtar results were run again with it.
- **octax's arcade games**, `"octax:<game>"` with the `octax` extra, each
  agent with the network octax's own agents use.
- **Network options as arguments:** `head_architecture` and
  `head_kernel_init` on every agent whose networks Ajax assembles,
  `CNNSpec`'s `dense_architecture` and `image_divisor`, and networks that an
  environment declares per agent.
- **UDRL runs Srivastava et al.'s algorithm**, as the authors' LunarLander
  notebook does: whole episodes after a random warm-up, a replay of the best
  ones, the paper's commands and a fast-weight layer for the command. Its
  results change everywhere. On LunarLander its 20 seeds end at a mean
  return of 178, below the paper's 200.
- **PQN reads images as purejaxql does**, divided by 255.
- **Faster, leaner training on images.** PPO runs a shared encoder once per
  minibatch, PPO and PQN keep 0/1 images in a byte, and PQN reuses the
  Q-values it acted with. On Breakout-MinAtar with 10 seeds on an L40S, PPO
  went from 329,000 to 506,000 env steps a second.
- **Breakout-MinAtar in the speed comparison**, with DQN, PPO and PQN.
  octax:brix is timed against octax's own agents but left out of the
  figures until it is settled why its total speed falls as seeds are added.
- **TD-JEPA**, zero-shot reinforcement learning from reward-free
  transitions, offline only, with the pieces it is built from: `ajax.latent`,
  ExORL's datasets and DeepMind Control's walker and cheetah tasks. One
  update matches the authors' code; the reproduction of the paper's results
  is still to come.

The changes in full follow. "Upgrading from 0.7.0", after them, gives what
to do for each change that can break code or results.

### Changes since 0.7.0

- **Breaking: MinAtar's games train with MinAtar's network by default.**
  Ajax read gymnax's images with a CNN only when the call passed
  `cnn_image_shape`, so `DQN("Breakout-MinAtar")` trained an MLP on the
  flattened image, as did Ajax's own MinAtar benchmark. An environment now
  declares its image, which `cnn_image_shape="auto"`, the new default,
  reads: MinAtar's games declare theirs with MinAtar's network (one 3 x 3
  convolution of 16 channels, then 128 units; DQN and PQN at their
  references' initialisations), and octax's games theirs, so
  `PQN("octax:brix")` needs no shape either. With the image come the
  agents' other image settings, as a passed `cnn_image_shape` already
  gave them: DQN's centred RMSProp and Huber loss, and PPO's encoder
  shared by its actor and critic. Results on MinAtar change.

  *Upgrading:* `cnn_image_shape=None` keeps 0.7.0's MLP on the flattened
  image; a MinAtar checkpoint saved by 0.7.0 without a shape loads only so.
  A call that passed `cnn_image_shape` on MinAtar already had a CNN: DQN and
  PQN keep theirs, while the other agents now build MinAtar's network in
  place of `CNNSpec()`'s; `cnn_spec=CNNSpec()` keeps 0.7.0's, and its
  checkpoints load only so.
- **octax's arcade games.** `"octax:<game>"`, such as `"octax:brix"`, builds
  one of [octax](https://github.com/riiswa/octax)'s CHIP-8 games, emulated
  in JAX, as a gymnax environment: it trains in the same compiled program as
  the agent and its seeds. The images are 32 x 64 with a channel per frame,
  which agents read with octax's own networks. They come with the new
  `octax` extra.
- **An environment can declare its networks.** An environment whose
  `reference_networks` holds a `ReferenceNetworks` gives each agent the
  entry for its class, else its default, unless the call passes
  `cnn_spec`, `head_architecture` or `head_kernel_init`. octax's games
  declare the networks octax's agents use: PPO's shared convolutions with
  256 units per head, PQN's 256 units with a LayerNorm, and 256 units for
  the other agents.
- **Head layers as arguments.** Every agent whose networks Ajax assembles
  takes `head_architecture` and `head_kernel_init`: hidden layers between
  each network's trunk and its outputs, now in DQN's and PQN's Q-networks
  too. APG, DreamerV3 and TD-MPC2 refuse them. Left out, each agent keeps
  its reference's heads. The Q-network modules' field for their output
  layer's initialiser is now named as the other networks' is.

  *Upgrading:* code that builds `QNetwork`, `DuelingQNetwork` or
  `PQNNetwork` itself and passed `head_kernel_init` for the output layer
  passes `output_kernel_init`; `head_kernel_init` now initialises the head
  layers.
- **A CNN's dense layers.** `CNNSpec(dense_architecture=...)` sets the
  layers after the convolutions, written as an MLP's, `()` for none; left
  out, the projection stays as before.
- **Breaking: PQN's image network reads the image divided by 255**, as its
  reference's Q-network does (purejaxql's `pqn_minatar.py` and
  `pqn_atari.py`), MinAtar's 0/1 images included; Ajax left the scaling to
  the environment before. A new `CNNSpec` field, `image_divisor`, does the
  division. octax's games keep octax's network, which does not divide.
  PQN's results on images change.

  *Upgrading:* a `cnn_spec` with `image_divisor=1.0` keeps 0.7.0's network,
  for instance
  `reference_cnn(shape)._replace(kernel_init="he_normal", layer_norm=True)`
  (`ajax.networks.networks`). A PQN checkpoint trained on images by 0.7.0
  has the same parameters but acts as trained only with that `cnn_spec`.
- **Breaking: UDRL runs Srivastava et al.'s algorithm, as the authors'
  LunarLander notebook does** (arXiv:1912.02877; the paper links the
  notebook). UDRL's defaults had drifted from the paper; on MinAtar with one
  env they took a gradient step per collected step on a replay of the last
  4,096 steps, and the policy turned deterministic before it learned. Now:
  - **Episodes and a warm-up.** The first `n_warm_up_episodes` (50) act at
    random; after them, every `n_episodes_per_iter` (20) start a training
    phase of `n_updates_per_iter` (150, was 64) gradient steps on batches of
    `batch_size` (768, was 64). `n_steps` (16, was 64) is now only how
    often the loop checks for a phase.
  - **The replay keeps the best `replay_size` episodes (600) by return**,
    not a first-in first-out set of segments. A training example is an
    episode drawn uniformly, then a step in it, commanded with what
    followed to the episode's end.
  - **Commands.** After each phase they come from the best `command_topk`
    episodes (100, was 32): an episode starts from a return between their
    mean M and M plus their spread, and the floor of their mean length.
    Evaluation starts from M. `command_scale_r` is 0.015 (was 0.02) and
    `command_scale_h` 0.03 (was 0.01). A new `command_return_max` caps the
    return the actor reads (the notebook's 300 on LunarLander; default
    None).
  - **The network.** The command enters through a bilinear fast-weight
    layer (`command_layer`: `"bilinear"`, `"gated"` or `"concat"`), the
    first hidden layer on vectors and the output layer after a CNN. The
    hidden layers are 64, 128 and 128 (was 128 and 128 with a LayerNorm),
    started as the notebook's (orthogonal, gain sqrt 2 after the command's
    layer, the output layer at torch's default). The learning rate is
    8.7096e-4 (was 3e-4) and Adam's eps 1e-8 (was 1e-5). With
    `command_layer="concat"` the command joins the input instead; on images
    it joins the CNN's features, and `actor_architecture`'s hidden layers
    now come after it (`head_architecture`), as on vectors, where 0.7.0 sent
    the features and the command straight to the output layer, so that the
    command moved every state's action scores alike.
  - **Evaluation samples discrete actions**, as the paper and the notebook
    evaluate. Continuous actions take the mean of a Normal whose mean goes
    through tanh and whose log std lies in [-6, 2] (the paper's App. C.1),
    its samples clipped to the bounds; it was a tanh-squashed Gaussian.

  UDRL's results change everywhere. `tests/conformance/test_udrl_notebook.py`
  checks Ajax's network, command scaling, loss and optimiser step against
  the notebook's. On Gymnasium's LunarLander-v3 at these defaults with
  `command_return_max=300`, 20 seeds of 10 million steps end at a mean
  evaluation return of 178.1 (95% bootstrap interval 145.4 to 205.6;
  median 198.5), below the paper's 200: 10 of the 20 seeds end above 200,
  and 2 do not learn (UDRL's page says why).

  *Upgrading:* see "Upgrading from 0.7.0" below.
- **New generic pieces, used by UDRL first:** `ajax.buffers.best_episodes`
  (whole episodes in fixed slots, the best by return kept, trailing
  segments drawn); `ajax.networks.context.ContextLayer` and
  `NetworkConfig.context_layer` (an actor reading the columns its agent
  appends through gated or bilinear fast weights);
  `NetworkConfig.log_std_sigmoid_range`; `Controller.samples_discrete_actions`
  (evaluation draws discrete actions); `ajax.evaluate.infer_episode_steps`;
  and an agent's `removed_arguments`, which names what replaces an argument
  it no longer takes.
- **A shared encoder runs once per minibatch.** With `share_encoder=True`,
  PPO's and APO's updates run the encoder once for both heads instead of
  once per network; networks with memory still run it once each. The
  maths is the same, rounding aside. PPO shares its CNN on images by
  default: on Breakout-MinAtar, 10 seeds on an L40S, it goes from 329,000
  to 506,000 env steps per second (PureJaxRL's PPO: 559,000). Code that
  calls the losses itself: PPO's and APO's `compute_policy_loss` and
  `compute_value_loss` take the policy and the values, as
  `policy_and_values_on_minibatch` gives them, instead of each network's
  parameters and state, and `compute_actor_critic_gradients` is gone (take
  one gradient of the summed loss with `compute_gradients`).

  *Upgrading:* code calling those losses or
  `ajax.agents.update_steps.compute_actor_critic_gradients` changes as
  above. PPO's and APO's runs with a shared encoder can change by rounding.
- **PPO needs less memory on images.** Its rollout keeps 0/1 images
  (MinAtar's and octax's, when the observations are not normalised) in a
  byte each, as a replay already did, and each minibatch is read back in
  float32; a CNN critic values the rollout a minibatch's worth of steps at
  a time instead of all at once. The maths is the same, rounding aside. On
  `octax:brix` with octax's PPO settings (512 envs x 32 steps) on an L40S,
  the training program's temporary memory goes from 2.15 to 0.44 GB per
  seed, so 50 seeds fit under JAX's default memory cap (22 GB; they needed
  about 108).

  *Upgrading:* PPO's runs on 0/1 images can change by rounding. Code that
  reads PPO's or PQN's `agent_state.last_rollout` there finds the
  observations as bool; `ajax.buffers.utils.as_read` gives them in float32.
- **PQN needs less memory on images.** Its rollout keeps 0/1 images
  (MinAtar's and octax's, when the observations are not normalised) in a
  byte each, as PPO's does, and each minibatch is read back in float32. The
  maths is the same. On `octax:brix` with octax's PQN settings (512 envs x
  32 steps) on an L40S, the training program's temporary memory goes from
  1.23 to 0.42 GB per seed, so 50 seeds fit under JAX's default memory cap
  (21 GB; they needed about 61).
- **PQN reads the Q-values it acted with.** PQN's targets bootstrap on
  max_a Q at each step's next observation, for which it ran the Q-network
  over the whole rollout again after collecting it. It now keeps the
  Q-values its acting pass computed, as purejaxql does, and runs the network
  on the last next observations only; the targets are the same, rounding
  aside. On Breakout-MinAtar, 50 seeds on an L40S, it goes from 1,827,000
  to 2,026,000 env steps per second (purejaxql's PQN: 2,051,000). The
  rollout's transitions carry those Q-values (`Transition.q_values`, kept by
  `explore_pipeline(keep_q_values=True)`).

  *Upgrading:* PQN's runs can change by rounding.
- **TD3's actor step applies its first critic alone.** TD3's actor loss
  reads Q1 only, but ran every critic forward and back to the action. The
  maths is the same, rounding aside; on Pendulum-v1, 10 seeds on 4 CPU
  cores, TD3 trains about 8% faster.

  *Upgrading:* TD3's runs can change by rounding.
- **Breakout-MinAtar in the speed comparison.** DQN, PPO and PQN on
  Breakout-MinAtar with 1, 10 and 50 seeds, every library with MinAtar's
  network; SB3, SBX and CleanRL step MinAtar's NumPy original
  (`benchmarks/speed`, figures in the README and the guide).
- **octax:brix in the speed harness.** `benchmarks/speed` times PPO and PQN
  on octax's CHIP-8 Brix with 1, 10 and 50 seeds on the GPU, against
  octax's own agents at the commit of riiswa/octax#21. Their records are
  kept but left out of the figures and tables: in both libraries the total
  speed falls as seeds are added, and why is not settled yet. Ajax's PQN and
  TD3 cells were timed again after #577 and #580, and the comparison's GPU
  runs keep JAX's default memory preallocation.
- **The benchmark's MinAtar results train MinAtar's network.** DQN, PQN,
  PPO and UDRL ran their 16 MinAtar cells again (10 seeds, 5,242,880 steps)
  with MinAtar's network, their default since #572, in place of an MLP on
  the flattened image; the MLP's records moved to each cell's `mlp/`
  folder. PQN's ran after it divided the image by 255 (#575) and UDRL's
  after its image fix (#576). UDRL's MinAtar cells now run with 16 envs:
  with one, its policy turned deterministic within 80,000 steps and stopped
  improving. It learns Breakout and SpaceInvaders that way but not Asterix
  or Freeway. The benchmark page compares the two networks' scores.
  UDRL's cells ran before it took its paper's algorithm (above) and have
  not run again.
- **The performance page's Breakout timings train MinAtar's network.** Its
  CPU-or-GPU and gain-by-seeds tables timed DQN, PQN, PPO and UDRL on
  Breakout with an MLP on the flattened image; they now time Ajax's default,
  MinAtar's network. With 10 seeds, one L40S trains them 50 to 238 times as
  fast as four CPU cores, against 3.7 to 17 times before. TD3's rows were
  timed again after #577. UDRL's rows were timed before it took its paper's
  algorithm and have not been timed again.
- **The README speed figures are drawn at the README column's width** (838 px
  on github.com), so their text is about the size of the README's; the
  time-to-train curves take three columns at most.
- **TD-JEPA: zero-shot reinforcement learning from reward-free data.**
  `TDJEPA` (Bagatella et al., 2025, arXiv 2510.00739) learns from
  transitions alone a policy for every task vector `z`: a state encoder φ, a
  task encoder ψ, predictors of each policy's successor features trained by
  temporal difference in latent space, and the policies, built from
  `ajax.latent`. Given a reward, its `z` is a least-squares fit on ψ
  (`ajax.zero_shot`). It trains offline only (`train_offline`; agents now
  declare `trains_online`), and each evaluation infers its task from the
  replay's rewards, through the command a replay agent's evaluation now
  passes on (UDRL's mechanism). After a termination its replay keeps the
  observation the step reached, which its target encodes, where other
  agents' replays keep the reset one (`keeps_terminal_obs`, which any agent
  can set). Its defaults are the authors' DeepMind Control configuration
  (`facebookresearch/td_jepa`, CC BY-NC 4.0: Ajax copies none of it).
  A conformance test (`tests/conformance/test_td_jepa_original.py`) finds
  one update equal to the authors' code's, to float32 rounding, for the
  asymmetric agent, the symmetric one and goals whitened by ψ's covariance,
  and a probe (`tests/probing/test_zero_shot.py`) checks that opposite
  rewards give policies acting on opposite sides. The reproduction of the
  paper's DeepMind Control results is still to come.
- **Latent models as components: `ajax.latent`.** Encoders, predictors, the
  normalisations their latents take and their losses, for agents to compose
  instead of writing networks of their own: `LatentEncoder` and
  `LatentPredictor` (a trunk, then a head, reading an optional condition such
  as a task embedding), `simnorm`, `unit_l2` and `symlog_mse`. TD-MPC2's
  encoder and latent dynamics are now built from them; the critics' ensembles
  and TD-MPC2's Q ensemble from one `ajax.networks.ensembles.stacked`; and
  DreamerV3's head (`MLPHead`, its decoder among others) moves to
  `ajax.networks.blocks`. Results do not change: Ajax's exact pins of TD-MPC2,
  DreamerV3 and the SAC and TD3 families are bitwise. The old names still
  import; `ajax.agents.TDMPC2.networks.Encoder` and `Dynamics` now build the
  same modules with a FutureWarning, and go in a later release.
- **Latent pieces for task-conditioned networks.** The architecture strings
  take `"layernorm(eps, two_pass=True)"` (torch's LayerNorm at `eps=1e-5`;
  plain `"layernorm"` is unchanged) and `"sphere"`, the projection of each
  feature vector on the sphere of radius `sqrt(width)`. `ajax.latent` adds
  `BranchedPredictor` (a latent read with the action in one embedding and
  with a task vector in another, the forward-backward networks' layout),
  `sphere`, and two losses: `latent_td_loss`, which trains a predictor of
  discounted future latents by temporal difference, and
  `orthonormality_loss`; `ajax.networks.ensembles.pessimistic_mean` reduces
  an ensemble's outputs. They are the pieces TD-JEPA is built from.
- **ExORL's datasets load into transition datasets.**
  `ajax.datasets.exorl.load(folder, n_episodes)` reads ExORL's exploratory
  DeepMind Control episodes (Yarats et al., 2022) once extracted, in
  file-name order, optionally with a task's relabelled rewards in place of
  the recorded ones; any replay agent then trains on them with
  `train_offline`.
- **DeepMind Control's walker and cheetah tasks, on MuJoCo.**
  `"gymnasium:dmc/<domain>-<task>-v0"` runs walker stand, walk, run, flip
  and spin and cheetah run, run_backward, walk and walk_backward, the tasks
  TD-JEPA and other zero-shot methods evaluate on (`ajax.environments.dmc`).
  They step as dm_control steps them, without dm_control, which needs
  labmaze and cannot be installed past Python 3.12: a conformance test
  finds them equal to dm_control 1.0.48's recorded steps.
  `ajax.datasets.exorl.relabel` computes a task's rewards from ExORL's
  recorded simulator states, for `load`. The tasks' code and models are
  copied from dm_control (Apache 2.0) and Touati et al.'s
  `controllable_agent` (MIT), with their licences; walker spin is written
  from the definition TD-JEPA's code uses.

### Upgrading from 0.7.0

The changes above that can break code or results each end with an
*Upgrading:* note. In brief:

- **MinAtar's games read their image with MinAtar's network**, so MinAtar
  results differ from 0.7.0's. *What to do:* pass `cnn_image_shape=None`
  to keep the MLP on the flattened image, or, where a call passed
  `cnn_image_shape` to an agent other than DQN and PQN, `cnn_spec=CNNSpec()`
  to keep that CNN; 0.7.0's MinAtar checkpoints load only with the same
  setting.
- **PQN divides images by 255.** *What to do:* pass a `cnn_spec` with
  `image_divisor=1.0` (above) to keep 0.7.0's network, also to run a PQN
  checkpoint trained on images by 0.7.0.
- **UDRL runs its paper's algorithm.** Its defaults are the paper's
  LunarLander values, so its runs differ. *What to do:*
  - `buffer_capacity` is gone: the replay holds whole episodes, so pass
    `replay_size`, a number of episodes. `command_return_boost`,
    `command_target_tau`, `command_return_init` and `command_horizon_init`
    are gone too: the commands are the paper's, and the warm-up's random
    episodes need none. Passing one raises, naming what replaces it.
  - The changed defaults: `n_steps` 64 -> 16, `batch_size` 64 -> 768,
    `n_updates_per_iter` 64 -> 150, `command_topk` 32 -> 100,
    `command_scale_r` 0.02 -> 0.015, `command_scale_h` 0.01 -> 0.03,
    `actor_learning_rate` 3e-4 -> 8.7096e-4, `actor_architecture`
    (128, 128) -> (64, 128, 128), Adam's eps 1e-5 -> 1e-8; new ones:
    `n_warm_up_episodes` 50, `n_episodes_per_iter` 20, `replay_size` 600,
    `command_layer` "bilinear", `command_return_max` None.
  - For a network closer to 0.7.0's, pass `command_layer="concat"`,
    `actor_architecture=("128", "relu", "128", "relu")`,
    `actor_learning_rate=3e-4`, `command_scale_r=0.02` and
    `command_scale_h=0.01`, and on images `head_architecture=()`, which
    puts the command next to the output layer (on MinAtar the CNN stays
    MinAtar's, the first change above); the replay of segments has no
    setting.
  - A short run trains only once episodes end: pass a smaller
    `n_warm_up_episodes` and `n_episodes_per_iter` for one.
  - The replay holds `replay_size + n_envs` episodes as long as the time
    limit: on MinAtar's images about 1 GB per seed. Lower `replay_size`
    for many seeds on images.
  - Evaluation returns of discrete tasks are those of sampled actions.
  - A UDRL checkpoint saved by 0.7.0 does not restore: its replay's layout
    changed. Retrain.
- **Renamed and removed names:**
  - `QNetwork`'s, `DuelingQNetwork`'s and `PQNNetwork`'s output-layer
    initialiser is `output_kernel_init`; `head_kernel_init` now initialises
    their head layers.
  - `ajax.agents.update_steps.compute_actor_critic_gradients` is gone, and
    PPO's and APO's `compute_policy_loss` and `compute_value_loss` take the
    policy and the values (`policy_and_values_on_minibatch`).
  - PPO's and PQN's `last_rollout` keeps 0/1 images as bool; read them with
    `ajax.buffers.utils.as_read`.
- **Some results move by float32 rounding**, with the same algorithms:
  PPO and APO with a shared encoder, PPO on 0/1 images, PQN and TD3.

  *What to do:* compare with runs of this version.

## 0.7.0

2026-11-30. What a user of 0.6.0 meets:

- **MuJoCo Warp by default on an NVIDIA GPU.** Playground and `"mujoco:"`
  tasks step MuJoCo Warp there, 15 times faster than pure JAX for 50
  HalfCheetah-v5 environments on an L40S, so GPU results differ from
  0.6.0's; `physics="jax"` keeps pure JAX.
- **Faster training on a GPU.** On-policy rollouts run as one CUDA graph
  (`uv.lock` installs the CUDA 12.9 runtime), and off-policy agents choose
  their warm-up action with a select and plan their updates before the run.
  On an L40S with 10 seeds, PPO on CartPole-v1 went from 707,000 to
  1,002,000 env steps a second.
- **Every CPU core and groups of seeds.** With `JAX_NUM_CPU_DEVICES` set,
  `train` splits a CPU run's seeds over the devices it gives;
  `train(runs_at_once=...)` trains the seeds in groups.
- **A progress bar** on a terminal or in a notebook, and less compiling: a
  call's chunks and evaluations compile once each.
- **Speeds against other libraries**, in figures in the README and on the
  performance page: SAC, TD3, PPO, DQN and PQN timed in Ajax and in
  Stable-Baselines3, SBX, CleanRL, PureJaxRL, Brax and purejaxql at 1, 10
  and 50 seeds, and how long a 1,000,000-step run takes.
- **No hang at the end of training** when a logging worker dies, as 0.6.0
  could.

The changes in full follow. "Upgrading from 0.6.0", after them, gives what
to do for each change that can break code or results.

### Changes since 0.6.0

- **A logging worker that dies no longer hangs the end of training.**
  Stopping the worker waited for it to handle every message, which a dead
  worker never does: one that died as training ended, such as a worker
  importing a script that trains without `if __name__ == "__main__":`,
  hung `train` for good. The stop now waits on the worker's process, at
  most 300 s for it to write and close its backends, and warns that the
  logs are missing when the worker died. A program whose dead worker left
  more unwritten logs than a pipe holds no longer hangs at exit either.
  0.6.0 had both hangs.
- **The GPU-gain timings run MuJoCo on Warp, and the gain by seeds moves to
  HalfCheetah.** The performance guide's gain of one L40S over four CPU
  cores with 1, 10 and 50 seeds is now timed on HalfCheetah-v5 through
  gymnasium-mjx, the speed comparison's task, and on Breakout-MinAtar. On
  MuJoCo, the GPU steps MuJoCo Warp (the default) and the CPU pure JAX, the
  seeds split over one JAX device per core. The timing table stays on the
  benchmark's CheetahRun, re-timed the same way with 10 seeds, so the time
  axes of the benchmark's score-against-hours figures move from pure JAX to
  Warp. The timing script (`time_agents.py`) now takes each speed from the
  steps a timed call trains beyond a shorter, warm one. It used to time one
  resumed call whole, counting its fixed cost (about 2.3 s a call with Warp)
  and the first resumed call's one-off work as training.
- **Two more speed figures, in the README and the guide, light and dark.**
  The wall clock each library takes to train every seed for 1,000,000 steps
  with 1, 10 and 50 seeds, Ajax on HalfCheetah both on MuJoCo Warp and on
  MJX's pure JAX; and a table of Ajax's speed over each library's with as
  many seeds ("45× faster", "1.5× slower"), each library on its faster
  device. A new "How long a run takes" section sets full 1,000,000-step
  runs of SAC against the figure (within 5%, within 2% from 10 seeds) and
  gives Ajax's start-up, cold and warm, for each cell
  (`benchmarks/speed/speed_figure.py`; `drive.py --mjx` times either
  physics).
- **On a GPU, off-policy agents plan their updates before they run.**
  Which steps update follows from `learning_starts`, `train_frequency` and
  the steps each tick collects. On a GPU the training loop now works it
  out on the host, where it used to gate every step's update with a
  `lax.cond`, a slow conditional node of the step's graph there. CPU runs
  are unchanged. On an NVIDIA L40S, DQN
  on CartPole-v1 with 10 seeds trains 1.34 times as many env steps a
  second (263,000 against 197,000), and SAC on Pendulum-v1 3% more.
  `train(unroll_ticks=True)` compiles the steps between two updates one
  after another, for long GPU runs: DQN then trains 1.64 times as fast as
  before, but each call compiles about 16 s longer. The algorithms are
  unchanged.

  *Upgrading:* off-policy runs on a GPU can change by rounding.
- **Off-policy agents step faster on a GPU.** The warm-up's choice between
  the uniform action and the policy's is an elementwise select instead of a
  `lax.cond`, which on a GPU was a slow conditional node in every step's
  graph, and a run that logs nothing no longer keeps its last update's
  metrics, so their computation (the gradients' norm, the loss statistics)
  is dropped. On an NVIDIA L40S, DQN on CartPole-v1 with 10 seeds trains
  24% more env steps a second, SAC on Pendulum-v1 4%. The algorithms are
  unchanged: DQN and TD3 train bit for bit as before, and some runs of the
  SAC family move by float32 rounding. An unlogged run's
  `last_update_metrics` stays NaN.

  *Upgrading:* on a CPU too, runs that pass through the SAC family's
  policy step can change by rounding: SAC with an expert, an action
  transform or a warm-up chooser, the warm-ups of ASAC, CrossQ and REDQ,
  and IQL trained online.
- **On-policy rollouts run as one CUDA graph on a GPU.** `uv.lock` now
  installs the CUDA 12.9 runtime (12.6 before). Below 12.9, XLA keeps a
  rollout step's writes into the rollout out of the step's CUDA graph, so
  each step ran as several pieces, each launched by the CPU. Separately,
  the episode-keyed auto-reset of gymnax environments no longer makes XLA
  copy the env state at every step. On an L40S with 10 seeds, in env steps
  per second, all seeds together:
  - PPO on CartPole-v1: 707,000 to 1,002,000.
  - REINFORCE on CartPole-v1: 755,000 to 1,063,000.
  - APO on Pendulum-v1: 382,000 to 475,000.
  - PQN on CartPole-v1: 1,997,000 to 2,176,000.

  The off-policy agents are unchanged. pip already installs the newest
  CUDA wheels. An environment held to an older CUDA runtime (by a PyTorch
  built for CUDA 12.6, say) keeps the slower rollouts.

  *Upgrading:* GPU runs can change by rounding.
- **MuJoCo Warp is the default physics on an NVIDIA GPU.** Playground and
  `"mujoco:"` tasks now step MuJoCo Warp on a GPU wherever it can run
  (`physics="auto"`, the new default of `build_env_from_id`), and MJX's
  pure-JAX physics elsewhere: on a CPU, on a MuJoCo before 3.13, without
  the warp package, and with `differentiable_reset=True`. On an L40S, 50
  HalfCheetah-v5 environments stepped 15 times faster on Warp. Runs on a
  CPU do not change.

  *Upgrading:* a GPU run of these tasks now steps other physics, so its
  results differ from 0.6.0's. To keep pure JAX, build the environment
  with `build_env_from_id(env_id, n_envs=..., physics="jax")` and pass it
  to the agent with the same `n_envs`; resume a GPU run saved under 0.6.0
  that way too. Warp's contact buffer has a fixed room, so a very large
  batch of seeds and envs can now stop with an error that names
  `physics="jax"`.
- **Every CPU core.** With `JAX_NUM_CPU_DEVICES` set before JAX starts (or
  `jax.config.update("jax_num_cpu_devices", n)` before importing Ajax), JAX
  shows a CPU as several devices, and `train` splits a run's seeds over them
  without `devices=`, as `devices=` splits them over GPUs. On four of bob's
  cores, PPO on MJX HalfCheetah-v5 trains 2.5 times as fast with 10 seeds
  and 14 times as fast with 50, DQN on CartPole-v1 1.8 to 1.9 times, SAC on
  Pendulum-v1 1.2 times. One seed, a Gymnasium environment and an
  `evaluation_device` keep a run on one device. The run config records how
  many devices trained (`devices`). Without the setting, a CPU run whose
  seeds could split says once how to split them, with the number of cores
  the process can use; a chosen count (`JAX_NUM_CPU_DEVICES=1` included)
  leaves the note out.

  *Upgrading:* a process that already showed several CPU devices now splits
  its CPU runs, which changes their results by rounding;
  `devices=jax.devices("cpu")[:1]` keeps one device.
- **Docs: many MJX simulations at once on a CPU.** From about 20 MJX
  simulations at once (the seeds times their environments), XLA's CPU
  compiler hands the small sums of MJX's constraint solver to YNNPACK, which
  runs them 3 to 4 times slower than XLA's own loops. The performance page
  gives the flag that keeps them in XLA's loops,
  `XLA_FLAGS=--xla_cpu_experimental_ynn_fusion_type=-reduce`, and when to
  set it: PPO on HalfCheetah with 50 seeds trained 3.6 times as fast with
  it on one device, while the agents without MJX ran from 25% slower to 38%
  faster. Ajax does not set it. Split over CPU devices (above), each device
  counts its own simulations.
- **`train(runs_at_once=...)`** trains a run's seeds (or a sweep's runs) in
  consecutive groups of that many, one group after another, each seed as it
  would with all of them at once, but for rounding. On a GPU a group can fit
  a cache that all the seeds overflow: REDQ's GPU speed fell from 563 env
  steps per second at 10 seeds to 360 at 50 because its ten critics
  outgrow an NVIDIA L40S's 96 MB L2 cache past about 12 seeds, and its 50
  seeds ran 1.7 times as fast 5 at a time. The printed progress gives a
  line per group, and a CPU run in groups stays on one device. `None`, the
  default, trains every seed at once as before.
- **Docs: speeds on one GPU.** The performance page's timing table adds one
  NVIDIA L40S beside the four CPU cores, with each agent's gain, and replaces
  the dated comparison of 2026-11-06. The benchmark's score-against-time
  figures count hours on that GPU, and the README's speed line gives the new
  gains.
- **Docs: the GPU's gain by number of seeds.** A figure and a table give
  each agent's gain at 1, 10 and 50 seeds trained together (DreamerV3 at 1
  and 10). On the CPU, where JAX's one device trains every seed, most
  agents train about as many steps a second at 50 seeds as at 10; on the
  L40S they train more, so most gains grow with the seeds, SAC's from 15 to
  44 times. The timing script takes `--seeds`.
- **Docs: speed against other libraries.** The performance page ("Against
  other libraries") times SAC, TD3, PPO, DQN and PQN in Ajax and in
  Stable-Baselines3, SBX, CleanRL, PureJaxRL, Brax and purejaxql, with the
  same settings, at 1, 10 and 50 seeds, each library on four CPU cores or
  one NVIDIA L40S, whichever trains it faster, on cores no other process
  used (`benchmarks/speed/`). With 10 seeds Ajax trains SAC and TD3 8.3 to
  76.7 times as fast as the fastest other library on each task, PPO 0.9 to
  1.1 times, DQN and PQN 1.0 to 1.3 times. "One seed and many" shows, on
  PPO HalfCheetah, why SB3 is faster with one seed (a step of MJX's physics
  takes about 0.6 ms on four CPU cores, one of C MuJoCo's about 0.03 ms)
  and that Ajax on one L40S passes it from about a dozen seeds. The
  harness runs Ajax's two timed calls once untimed first on every device,
  as it already did with several CPU devices: the first resumed call's
  one-off work had overstated Ajax's single-device speeds, by about 12% for
  PPO on HalfCheetah with one seed on a CPU. The 48 records it affected
  were timed again; with one seed on a CPU, PPO on CartPole-v1 now trains
  at 0.93 times PureJaxRL's speed.
- **REINFORCE declares `reward_learning`**: it learns from the reward. The
  expert modules that need it (`ExpertActionInput`, `ResidualPolicy`,
  `ExpertGains`, `OuterLoopReference`) are still refused on REINFORCE, now
  for the right reason: it takes no `expert_policy` yet (`NotWired`), not a
  capability its algorithm lacks.
- **IQL stores its expert's actions** (`stores_expert_actions`), as the
  other replay actor-critics do: a stateful expert, such as a PID, given as
  its `expert_policy` now works with `ImitationLoss`, `IBRL` and
  `LCBGatedBootstrap`, which read the actions collection stored from the
  expert's state; IQL refused it before. With an expert, IQL's replay also
  keeps the environment's own observations and the expert flags, so its
  evaluations log `replay/expert_share`, and an extension calling an expert
  of its own reads the raw observations, not the normalised ones it was
  given under `normalize_observations=True`.

  *Upgrading:* IQL runs with an expert and `normalize_observations=True`
  whose extensions call that expert change. A checkpoint of an IQL run
  with an expert saved by 0.6.0 restores and resumes with its replay as
  0.6.0 kept it, without the new fields.
- **A refusal names the phase that needs the missing capability.** An
  extension acting at `action` on PPO, APO or REINFORCE, which run the
  phase, is refused because the phase needs an off-policy update; the
  message now says so: `... which needs off_policy (...) for its action
  phase`.
- The agents named in `ImitationLoss`'s, `ExpertValueMetrics`',
  `CloningPretrain`'s, `ExpertPrefill`'s and `PriorData`'s docstrings and
  error messages are those that run them: CrossQ, TQC, RVI-SAC, IQL, AVG
  and DAgger were missing where they apply.
- **Docs: the PQN comparisons against purejaxql are version 4**, a
  correction of their text only. The initialisation is matched (Ajax's PQN
  has started as purejaxql's since before version 3 ran), and PQN-Asterix
  no longer says Ajax cannot build pqn_minatar.py's network: both sides
  keep pqn_gymnax.py's MLP, as its first version ran. Nothing was rerun;
  the results page still reports version 3's run for PQN.
- **A progress bar.** On a terminal or in a notebook, `train` with no
  `logging_config` draws a progress bar (tqdm) under its lines, with the
  rate and the time left, which the lines then leave out. It moves as
  training goes on, about a hundred times a call on a GPU and twenty on a
  CPU; in a log file or CI nothing is
  drawn and the lines are as before. APG's lines
  keep the time left: it trains in one program, with no chunks to report.
- **`LoggingConfig(on_progress=...)`**, the bar's hook: a function called
  with each seed's fraction done as training goes on.
- **One call to the host per evaluation.** The seeds trained side by side
  share each evaluation's call to the host, to log and to hand over to an
  `evaluation_device`; JAX's own rule made one per seed, each on a GPU a
  sync of the device. On bob's L40S, a 500-tick chunk of SAC on gymnax
  Pendulum-v1 and its evaluation take 732 ms instead of 772 ms at 50
  seeds, 173 ms instead of 180 ms at 10. `on_evaluation` now gets NumPy
  arrays (JAX arrays before), the seeds side by side in their order.

  *Upgrading:* an `on_evaluation` that uses JAX arrays' own methods
  (`.block_until_ready()`, `.at[...]`, `.devices()`) converts its metrics
  with `jnp.asarray` first.
- **Chunks and evaluations compile once per call.** A `train` call that
  evaluates as it trains compiled its chunk program and its evaluation
  program twice each: the start state handed the first chunk some leaves
  (an optimiser's zeros, the evaluation rows, a few Python floats) in
  another layout than every later chunk returned them. All chunks now get
  one layout, so each program compiles once: on bob's CPU with 2 seeds at
  agent_bench's size, SAC, TD3, DQN, APO and CrossQ compile 3 programs a
  call instead of 5, 2 to 3 s less. With a warm persistent compile cache
  the saving is smaller. Results are bit for bit as before, but APO's.

  *Upgrading:* APO's runs that evaluate as they train can change by
  rounding: its first chunk now runs the program the later ones run.
- **On a CPU, chunks of different lengths share one program.** A run that
  evaluates as it trains trains in chunks between its evaluations, and
  each chunk length compiled a program of its own. Where the last chunk was
  shorter than the others, it compiled while the earlier ones trained, on
  the cores they trained on: at agent_bench's size PQN's chunks took 1.3 to
  6 times as long then, which made PQN and UDRL look faster with the
  progress bar, whose pieces already shared one program. On a CPU a call
  whose chunks have more than one length now trains them all with one
  program: at that size PQN's run compiles 3 programs instead of 4 and
  takes 11% less time, TDMPC2's compiles 3 instead of 5. Calls whose chunks
  have one length, runs on a GPU and runs that draw the bar train as
  before.

  *Upgrading:* a CPU call whose chunks differ in length trains in another
  program, which can change its results by rounding; the exact pins' 196
  small runs did not change.
- **The progress bar on a CPU: one program a piece.** With the bar, a CPU
  run trains each chunk in pieces with a report after each, and ran the
  chunk's last tick as a program of its own. Each piece now trains as a
  chunk does without the bar, its last tick included: at agent_bench's size
  PQN's chunks with the bar take 35% less time and AVG's 27%, and the calls
  of six of eight agents timed 5-26% less, as each compiles one training
  program instead of two. A one-tick chunk now traces its tick once instead
  of twice, as the bar's last-tick program did: without the bar, APO's and
  PPO's calls take 3-4% less time at that size.

### Upgrading from 0.6.0

The changes above that can break code or results each end with an
*Upgrading:* note. In brief:

- **A GPU run of a Playground or `"mujoco:"` task steps MuJoCo Warp**, so
  its results differ from 0.6.0's. *What to do:* build the environment
  with `build_env_from_id(env_id, n_envs=..., physics="jax")` and pass it
  to the agent with the same `n_envs`, also to resume a GPU run saved under
  0.6.0. A very large batch of seeds and envs can stop with an error naming
  `physics="jax"`: Warp's contact buffer has a fixed room.
- **`on_evaluation` gets NumPy arrays**, not JAX arrays, with the seeds
  trained side by side in their order. *What to do:* a callback that uses
  JAX arrays' own methods converts its metrics with `jnp.asarray`.
- **IQL with an expert keeps the raw observations and the expert flags in
  its replay.** Under `normalize_observations=True`, an extension calling
  that expert now hands it raw observations, so those runs change. An IQL
  checkpoint saved with an expert by 0.6.0 resumes with 0.6.0's replay,
  without those fields. *What to do:* compare with runs of this version;
  retrain rather than resume where the expert's observations matter.
- **Some results move by float32 rounding**, with the same algorithms:
  - GPU runs: `uv.lock`'s CUDA 12.9 runtime and its kernels, and the
    off-policy updates planned before the run;
  - on a CPU too, runs through the SAC family's policy step (SAC with an
    expert, an action transform or a warm-up chooser, the warm-ups of
    ASAC, CrossQ and REDQ, IQL trained online);
  - a process that already showed several CPU devices, whose CPU runs now
    split over them (`devices=jax.devices("cpu")[:1]` keeps one);
  - a CPU call whose chunks differ in length;
  - APO's runs that evaluate as they train.

  *What to do:* compare with runs of this version.

## 0.6.0

What a user of 0.5.0 meets:

- **A first run shows itself.** `train` with no `logging_config` now
  evaluates about ten times and prints a line each time, with the time left;
  a run with a `LoggingConfig` of yours says where it logs. The results come
  back by name (`evaluations.returns`), `agent.evaluate` scores a trained
  policy, and `agent.save` and `ajax.load` keep an agent with its state.
- **Clearer errors and warnings**, after six newcomer trials: an unknown id
  or argument names the closest ones, Stable-Baselines3's call shapes and
  argument names get Ajax's answer, a state from another agent or
  environment is refused saying so, a run that ends inside the warm-up says
  it does not train, and warnings name your line.
- **The README and the docs it links to were rewritten** for a first-time
  user.
- **Defaults from each agent's reference code.** PPO's are ppo2's MuJoCo
  run (normalisation, value clipping, TensorFlow 1's Adam, one env, 64-64
  tanh layers), DQN's are CleanRL's, APO, PQN, IQL and DAgger follow their
  own code, and SAC, TD3, REDQ, ASAC, TQC and RVI-SAC with `memory=` build
  Ni et al. (2022)'s networks. Results change; "Upgrading from 0.5.0" gives
  the arguments that restore the earlier ones.
- **A new agent, REINFORCE**, as Spinning Up's Vanilla Policy Gradient runs
  it. Ajax has twenty agents.
- **Gymnasium's eleven MuJoCo tasks in JAX** (`"mujoco:HalfCheetah-v5"` and
  the others, with the `gymnasium-mjx` extra), and **training on MuJoCo
  Warp** on an NVIDIA GPU, about five times faster than pure JAX for SAC
  and PPO on an L40S.
- **Sweeps, devices and presets.** `train(sweep=...)` trains several
  configurations in one compiled program, `train(devices=...)` splits the
  seeds over devices, and `Agent.preset(name, env_id)` takes the values an
  agent's reference code tunes for one task (`PPO.preset("SB3", env_id)`,
  Stable-Baselines3's).
- **`agent.render`** saves an episode as an animation, and
  **`train(precision=...)`** runs the networks in bfloat16.
- **Faster training in places, with the same maths**: DreamerV3 on the GPU,
  REDQ, APG, TD-MPC2, UDRL and DQN on MinAtar, logged runs that evaluate
  between compiled chunks, and datasets loaded into the replay in one step.
- **The agent benchmark** has 15 agents on 19 DeepMind Control and MinAtar
  tasks, summed up per suite in two figures (scores, and scores against
  hours), and the performance page times each benchmarked agent on four CPU
  cores. Ajax's PPO, SAC and DQN were run beside SBX's and
  Stable-Baselines3's under the reproduction protocol, with no difference
  shown at 96 seeds a side.
- **Requirements:** JAX 0.10.2 or newer, and the `playground` extra takes
  MuJoCo 3.7 to 3.15. Ajax ships a `py.typed` marker.

The changes in full follow. "Upgrading from 0.5.0", after them, gives what
to do for each change that can break code or results.

### Changes since 0.5.0

- **Deprecated: `ConditioningMetrics` is now `CriticDiagnostics`.** The
  extension has a name that says what it logs: whether the critic's
  features are degrading (their effective rank, the fraction of dormant
  units, the feature and weight norms). Its metrics keep their keys
  (`Cond/...`). `ConditioningMetrics` still works: importing it warns
  (`FutureWarning`) and gives `CriticDiagnostics`. On a replay agent it, and
  `BiasVoreDecomposition`, now read the agent's own replay: `buffer=`, which
  took the replay of a second agent built with the same settings, is needed
  no more.
  Upgrade: rename the import; drop `buffer=` unless it names another replay.
- **Docs:** the README was rewritten for a first-time user: install, a
  first run that acts and saves, the Stable-Baselines3 page, and a sweep of
  seeds and learning rates in a few lines. Every page it links to was
  shortened and checked against the code (names, defaults, outputs), and
  wide tables keep names on one line.
- **Docs: the agent benchmark at a glance.** The benchmark page opens with
  two figures per suite: the interquartile mean of the normalised final
  returns beside the performance profile, as rliable draws them, and that
  mean through training against the hours four CPU cores take. The
  performance page's table of speeds comes from a timing pass of every
  benchmarked agent (`benchmarks/suite/results/timing-0.6`).
- **Progress lines give the time left.** From a run's second evaluation, each
  line `train` prints ends with the call's time left, at the pace of the last
  interval between two evaluations.
- **A run with a `LoggingConfig` of yours prints one line when it starts**:
  how often it evaluates and where it logs. It printed nothing until `train`
  returned.
- **A call that ends before the first update warns.** An off-policy call
  ending before `learning_starts` steps collected trains nothing; it now
  says so.
- **Stable-Baselines3's call shapes get Ajax's answer.**
  `PPO("MlpPolicy", env)` says Ajax takes the environment alone;
  `agent.predict(obs)` and `agent.save(path)` say the trained state comes
  first; a Gymnasium environment object, or an id without its prefix, names
  the `gymnasium:` form; SB3's own argument names (`verbose`, `net_arch`,
  `policy_kwargs`, `tensorboard_log`, `seed`, `device`, `progress_bar`) say
  where Ajax takes each, and the others point to the SB3 page instead of a
  misleading spelling match.
- **Warnings name your line**, not Ajax's (the Gymnasium and whole-rollouts
  warnings did), and a script that logs without a main guard is told so
  without a traceback before the message.
- **Docs:** the SB3 page says `predict` returns the action alone, as a JAX
  array (a Gymnasium environment takes it through `np.asarray`), and that
  `load` returns the agent and its state; the quickstart renders 100 steps
  and prints where the GIF went; installing the TensorBoard viewer; the
  warm-up defaults in the training guide.
- `agent.render` no longer floods the output with ALSA errors on a machine
  without a sound card: Gymnasium's classic-control drawings start pygame,
  which opened an audio device every frame. SDL now gets its dummy audio
  driver while an episode is drawn, unless `SDL_AUDIODRIVER` is set.
- Ajax ships a `py.typed` marker (PEP 561), so mypy and pyright check calls
  into Ajax against its annotations.
- **Changes results: an agent's actions on `mujoco:InvertedPendulum-v5`
  and `mujoco:Pusher-v5` now span Gymnasium's action space.** Agents act
  in [-1, 1], and on `mujoco:` tasks that went to the motors unscaled.
  InvertedPendulum's motor takes ±3 and Pusher's take ±2, so agents
  reached a third and a half of the range, and Pusher's control cost a
  quarter of Gymnasium's largest. gymnasium-mjx's adapter, which now
  holds the `mujoco:` tasks, maps [-1, 1] onto each motor's range, as
  Ajax does for `gymnasium:` tasks; the Humanoids' motors take ±0.4. The
  other six tasks, whose motors take ±1, are unchanged, as are
  Playground's own environments. Upgrade: results
  recorded on those two tasks before this change are not comparable.
- **Ajax needs JAX 0.10.2 or newer** (was 0.10.0). Before 0.10.2, JAX's
  CPU backend kept a pinned_host placement in device memory, so DreamerV3's
  latents kept on the host stayed on the device. Upgrade:
  `pip install -U "jax>=0.10.2"` (or `"jax[cuda]>=0.10.2"`).
- **The `playground` extra needs MuJoCo 3.7 or newer** (was 3.6). MJX 3.6
  passes `a_min` to `jnp.clip`, which JAX 0.10, Ajax's floor, no longer
  accepts, so `"mujoco:"` and Playground tasks failed with `clip() got an
  unexpected keyword argument 'a_min'` on an install at the floors.
- **New: `REINFORCE`, the plain policy gradient** (Williams, 1992), as
  Spinning Up's Vanilla Policy Gradient runs it: one full-batch policy step
  per rollout on GAE advantages of a learned baseline, then 80 critic
  steps. `baseline=False` weights each step by its reward-to-go alone, and
  `REINFORCE.preset("rtg_pg", env_id)` is Spinning Up's plain example.
  Discrete and continuous actions; no memory yet. See
  [REINFORCE](docs/algorithms/reinforce.md). PPO's GAE moved to
  `ajax.agents.returns.compute_gae`, which PPO, APO and REINFORCE share;
  it was private (`_compute_gae`), so no public name changed.
- **New: `agent.render(state, path)` saves an episode of the trained
  policy as an animation**: a GIF on the gymnax tasks gymnax draws, on
  MuJoCo Playground and on the `mujoco:` tasks, an interactive page on
  Brax (Train, evaluate, deploy, "Watch the policy"). The new `render`
  extra installs what the gymnax drawings need: matplotlib and
  Gymnasium's classic-control drawings.
- **New: `ajax.wrappers.ObservationWrapper`**, a base class whose
  `observation(obs)` changes every observation, the one an episode's end
  leaves in the info included. A wrapper changing only what `reset` and
  `step` return trained on two kinds of observations, with no error
  (Environments, "Changing the observations"). The memory guide trains on
  a CartPole with hidden velocities built with it.
- **An architecture of widths alone warns.** `actor_architecture=[64, 64]`
  (SB3's `net_arch` habit) built layers with no activation between them,
  with no word; the agent now warns and shows the tuple to write.
- **`agent.evaluate`, `predict`, `policy` and `save` name the argument
  meant**, as `render` and `train_offline` do.
- **A state from another agent or environment is refused saying so.**
  `evaluate`, `predict` and `render` gave flax's error about a parameter's
  shape; they now say the state acts with the agent and environment that
  trained it.
- **A `LoggingConfig` whose `log_frequency` is past the run's end warns.**
  Its default is 10,000 steps, so a shorter run with a `LoggingConfig` of
  your own returned no evaluation, with no word.
- **The warning for a budget that is not whole iterations** no longer says
  the missing evaluation is NaN: the evaluations returned have no column
  for it.
- **Docs: "Coming from Stable-Baselines3" says whose defaults Ajax keeps**
  (each algorithm's original) and lists, for PPO, SAC, TD3 and DQN, where
  SB3's differ. The tables of default `n_envs` and default networks had
  drifted from the code for PPO, APO, PQN, DQN and others; tests now hold
  them to it.
- **Fixed: a logged run with `JSRLCurriculum` warned `invalid value
  encountered in cast`.** The steps without an evaluation held NaN in place
  of JSRL's integer stage. No logged value changes.
- **`agent.render` and `agent.train_offline` name the argument meant.** A
  keyword neither takes is refused in the agent's name with the closest
  names (`PPO.render has no argument 'max_step'. Did you mean max_steps?`),
  and a call without the state says what the method needs.
- **New: `PPO.preset("SB3", env_id)`**, Stable-Baselines3's PPO defaults in
  Ajax's names, for settings brought from SB3 or SBX. Ajax's PPO defaults
  are ppo2's, which clip the value loss and normalise observations and
  rewards; SB3 and SBX do neither. The PPO page lists the differences
  ("Presets").
- **Ajax's PPO and SAC were run beside SBX**, Stable-Baselines3's JAX
  version (0.28.0), under the reproduction protocol. Both are similar by
  the registered margin, with no difference shown at 96 seeds a side
  (Reproduction, "Results"). A first PPO run left Ajax's value-loss clip
  on, which SBX does not have, and ended lower (489.4 against 500); the
  comparison's second version turns it off. The PPO comparison with
  Stable-Baselines3 was run again with the same setting written out
  (version 3), since its earlier record predates the clip being PPO's
  default.
- **Ajax's DQN was run beside Stable-Baselines3's** on CartPole-v1 under
  the reproduction protocol, set up as SB3's (Huber loss, one update per
  step). No difference is shown at 96 seeds a side (243.7 against 245.9),
  and the verdict is inconclusive: both end near half of the task's 500
  and vary from seed to seed, so the interval is wider than the ±25 margin
  (Reproduction, "Results"). The run does not cover DQN's own defaults.
- **`agent.render` draws Gymnasium environments and your own.** A
  `gymnasium:` environment is saved as a GIF of its own pictures. Any other
  environment takes `agent.render(state, path, draw=my_draw)`, where
  `my_draw(env_state)` returns one picture. Both were refused before.
- **Sweeps on every agent of the shared loop.** `train(sweep=...)` now
  varies numbers on APO, ASAC, AVG, CrossQ, DAgger, DQN, IQL, PQN, REDQ, RVI-SAC,
  TD3, TQC and UDRL as on SAC and PPO; `agent.sweepable_fields()` lists each
  agent's. A class declares the fields it defines (`sweepable`), a mixin its
  own, and an agent takes the union, less those it refuses with a reason
  (`unsweepable`). One test checks every declared field of every agent
  against separate runs, and against a sweep of the agent built with the
  value: CrossQ's sweep rounds apart from a separate run too soon for the
  first comparison. Not yet: the world models and APG, and fields whose
  optimiser or schedule is built with the agent (DQN's and CrossQ's
  `learning_rate`, the exploration's `epsilon_decay_frac`).
- **The seed axis is said where it is read.** Results keep their seed axis
  whatever the number of seeds. The last line `train` prints now gives
  `evaluations.returns`' layout and shape, `print(evaluations)` opens on it,
  and the quickstart and the training page show a single seed's curve as
  `evaluations.returns[0]`.
- **Checks and messages**, after a fifth newcomer trial:
    - a script that trains at its top level with a logging backend used to
      lose its logs silently (the logging process failed on importing the
      script): the run now warns that the logs are missing, and both
      messages say to guard the entry point;
    - `train` refuses a seed that is no integer (`seed=1.5` gave "'float'
      object is not iterable"), a negative `n_timesteps` (it trained one
      rollout) and `num_episode_test=0` (it returned NaN); `LoggingConfig`
      refuses a `log_frequency` below 1 (it returned no evaluation);
    - a `total_timesteps` below the call's steps says that `n_timesteps` is
      what the call trains;
    - `evaluate`, `render`, `predict` and `policy` refuse an integer or
      `None` given as the state, showing the call;
    - docs: where a one-network agent keeps its network and how to print
      an agent's network shapes, a resumed call's new run ids, the agents
      for image observations, and DQN's optimiser on the page for people
      coming from SB3.
- **DQN's default optimiser and loss on vector observations are CleanRL's**
  (default change): Adam at eps `1e-8` and the squared error, as the
  `dqn.py` its other defaults come from. They were the authors' centered
  RMSProp and Huber loss, which the authors run on Atari's clipped rewards:
  with them the default did not learn CartPole-v1 (a return near 10 after
  500,000 steps on four seeds, where CleanRL's code and the new default
  reach 500). On image observations (`cnn_image_shape`) the authors'
  optimiser and loss stay. To keep the earlier loss, pass
  `td_loss_fn=compute_huber_1_td_loss` (`ajax.agents.critics`).
- **More checks**, after a third newcomer trial:
    - an expert whose action drops its last axis is refused where Ajax
      first calls it, naming the expert and the axis (before, a
      broadcasting error, or a silent broadcast);
    - `LoggingConfig(backends=TensorBoardBackend(...))`, without the tuple,
      shows the tuple to write;
    - `train` refuses a keyword it does not take before anything starts,
      naming the one meant (`logging`: `logging_config`);
    - a dataset whose rows do not fit the agent's environment says so, and
      a gymnax environment with a step of its own (bsuite's DeepSea) names
      the two lines that build it;
    - the docs give each expert piece's module, how to `record` a trained
      agent's policy, what the seeds of a resuming call do, and what
      `render` needs for MinAtar (nothing) and Brax (the internet).
- **Clearer errors and checks**, after a second newcomer trial:
    - an unknown environment id names the closest ids, and an unknown agent
      argument the closest arguments (`learning_rate`:
      `actor_learning_rate`, `critic_learning_rate`);
    - an agent on the wrong kind of actions names the agents that fit;
    - a `mujoco:` id without MuJoCo names the `playground` extra, and a
      Gymnasium environment outside the `gymnasium` extra (LunarLander's
      Box2D) no longer points at that extra;
    - `predict` checks the observation's shape, `policy` and `predict`
      refuse a `seed_index` the state does not hold (it returned an action
      before), `policy.act` refuses an observation without a row per
      environment, and `evaluate`, `policy` and `predict` say so when given
      train's evaluations instead of its state;
    - image observations read by an MLP warn and name the
      `cnn_image_shape` to pass, and one in another order than the
      environment's (channels first) raises;
    - a budget below one rollout warns that no evaluation is recorded.
- **Docs:** where each source lists its environment ids, a hand-written
  loop for one environment with a recurrent policy, and PPO's rollout count
  corrected (Training).
- **New: a sweep reads by configuration.** A sweep's default progress
  shows a line per configuration under each evaluation, and
  `agent.by_configuration(evaluations.returns)` gives each configuration
  with its rows, one per seed.
- **New: `print(agent)` shows the call that builds it**, with the arguments
  that differ from their defaults.
- **Docs: writing your own environment** has its own example
  (Environments), which says that gymnax applies the time limit: `step_env`
  returns the termination only. The sweep, save and load, TensorBoard and
  hand-written loop pages are corrected after a newcomer trial.
- **New: `train(precision=...)` runs the networks in bfloat16.** Mixed
  precision: parameters, gradients and optimiser stay float32, the layers
  compute in bfloat16, every network returns float32. `"auto"` uses
  bfloat16 only where every device has bfloat16 units (NVIDIA compute
  capability 8.0 or more, TPU) and float32 elsewhere; `"bfloat16"` forces
  it; `None` (the default) is each agent's original precision, float32 for
  all for now, so nothing changes unless asked. The run config records the
  result. DreamerV3, whose original computes in bfloat16, stores its replay
  latents in the compute dtype: half the replay, without loss
  (`docs/guide/performance.md`, "bfloat16").

- **Changed: a resume holds no second copy of a large replay.** A
  checkpoint now stores its arrays of 16 MiB or more after the pickle
  stream, and a restore copies each from the file straight to where the
  state keeps it (a 10-seed DreamerV3 replay in host memory: 80 GiB, held
  once instead of up to three times). `load_checkpoint` and `load` no
  longer keep the file's state while restoring it. Checkpoints written
  before still load. Upgrade note: a checkpoint holding such an array is
  no longer one pickle stream: read it with `restore_into`,
  `load_checkpoint` or `load`, not `pickle.load`, and an older Ajax cannot
  read it.

- **Fixed: a forced reset kept the reward normaliser's running return.**
  With `normalize_rewards` and forced resets (`num_resets_per_eval`), the
  abandoned episodes' discounted return carried into the new episodes'
  rewards and statistics. It now restarts at zero, as SB3's
  `VecNormalize.reset` does; the statistics stay.

- **Deprecated: `LoggingConfig(sweep=...)` is now
  `evaluate_last_fifth_only`.** The flag evaluates only in the last fifth
  of training; its name was also that of `train(sweep=...)`, which trains
  several configurations in one program. `sweep=True` is still accepted:
  it warns (`FutureWarning`), sets the new field and reads `False`
  afterwards.
  Upgrade: rename the argument, and read `evaluate_last_fifth_only`.

- **DQN's Atari preset holds epsilon at 1 during the warm-up.** Mnih et
  al.'s code starts the decay after its 50,000 warm-up steps and ends it a
  million steps later (google-deepmind/dqn@9d9b1d1,
  `NeuralQLearner.lua:369-371`); the preset decayed from step 0 to the same
  end, so its epsilon was up to 0.043 lower in between. DQN gains
  `epsilon_decay_start` (0 by default: other runs are unchanged), which the
  preset sets to 50,000 with `epsilon_decay_frac=0.02`. Upgrade: for the
  earlier schedule, pass `epsilon_decay_start=0,
  epsilon_decay_frac=0.021` to `DQN.preset("Atari", ...)`.

- **Fixed: n-step rewards were clipped after the sum.** With `n_step` above
  1 and `normalize_rewards`, each reward of a row is now divided and clipped
  at 10 before the discounted sum, as collection clips it and as SB3's
  `NStepReplayBuffer` does. Results change only where a normalised reward
  exceeds the clip.

- **`agent.policy`'s `act` refuses a missing reward after an episode's first
  step.** A policy that reads the last reward (`PreviousReward`, on by
  default with `memory` on SAC, TD3, REDQ, ASAC, TQC and RVI-SAC; UDRL)
  read zero when `act` was given neither `done` nor `reward`. Upgrade: pass
  `done` and `reward` to every `act` after the first.

- **Fixed: `PreviousReward` read the normalised reward in training.** With
  `normalize_rewards`, collection appended the normalised reward where an
  evaluation and `agent.policy` append the environment's own, about 35
  times apart on Pendulum. Collection now appends the environment's own.
  Recurrent SAC, TD3, REDQ, ASAC, TQC and RVI-SAC add the feature by
  default, so their results with `normalize_rewards` change.

- **Fixed: `CloningPretrain` made APO and AVG normalise observations
  twice.** APO with `normalize_observations` and AVG store normalised
  observations; cloning also put the dataset's statistics on their
  networks, which normalised them again, and dropped `observation_clip`.
  Their results with `CloningPretrain` change.

- **PPO clips its value loss, as ppo2 does.** Each squared value error is
  the larger of its own and that of the value clipped to `clip_range`
  around the value the rollout was collected with (Baselines' ppo2,
  `model.py:66-75`; PureJaxRL's recurrent PPO does the same). The new
  `clip_value_loss` turns it off; by default (`None`) PPO clips, except
  with `unroll_length`, Brax's PPO, which does not. PPO's results change.
  Upgrade: pass `clip_value_loss=False` for the old loss.

- **PPO steps TensorFlow 1's Adam, as ppo2 does.** ppo2's
  `tf.train.AdamOptimizer` adds epsilon to the square root of the second
  moment before the bias correction; optax's Adam adds it after, an
  epsilon 32 times smaller at the first step and about the same after a
  few thousand. The new update rule `"tf1_adam"` (`OptimizerConfig`,
  `ajax.networks.utils.scale_by_tf1_adam`) is PPO's; with `memory` or
  `unroll_length` PPO keeps optax's Adam, as PureJaxRL and Brax use it.
  PPO's results change. Upgrade: no option restores optax's Adam on
  feedforward PPO; compare with runs of this version.

- **`PreviousAction()` appends the action executed before each
  observation** (`ajax.extensions.observe`): zero at an episode's first
  observation, in agent units, a discrete action one-hot, never
  normalised. Collection stores it, and evaluation and `agent.policy`
  append it as collection does, so an actor with memory can read its own
  past actions, as Ni et al. (2022)'s recurrent actor does; a recurrent
  Q-critic then reads it from the observation instead of appending its
  own. It is opt-in: default runs do not change. Observation features
  read the action through `ObserveInputs.previous_action`.
- **`PreviousReward()` appends the reward paid for the action executed
  before each observation** (`ajax.extensions.observe`), raw, zero at an
  episode's first observation, as Ni et al.'s recurrent networks read it.
  Collection stores it, evaluation appends it, and `agent.policy`'s `act`
  reads the reward it is given (it refuses `done` without `reward`).
  Features read it through `ObserveInputs.previous_reward`. APG refuses it:
  its closed-loop rollout passes the features no reward yet.
- **Breaking: SAC, TD3, REDQ, ASAC, TQC and RVI-SAC with `memory=` build
  Ni et al. (2022)'s recurrent networks** (twni2016/pomdp-baselines, the
  owner's reference for them; TQC and RVI-SAC by analogy). The memory reads
  the previous action, the previous reward and the observation through
  embeddings of 16, 16 and 32 units; a run with memory adds
  `PreviousAction()` and `PreviousReward()` where its extensions hold
  neither, so `agent.policy`'s `act` needs each reward. The memory is 128
  units wide and starts as Ni et al.'s unless the `MemoryConfig` sets
  them. The networks' layers run after the memory, on its output joined
  with a shortcut embedding of the observation (the critic's with the
  action asked about), and the critics read one memory. Every layer starts
  as Ni et al.'s. `NetworkConfig` gains `input_embedding`,
  `shortcut_widths`, `embedding_kernel_init` and `critics_share_encoder`;
  `MemoryConfig.hidden_size` defaults to `None`, the agent's reference
  width (64 where an agent has none, as before). *Upgrade:* a checkpoint of
  one of these agents trained with memory does not restore into this
  version: its parameters are another network's. Retrain, or pin the
  previous version to use it.
- **Breaking: their replay takes Ni et al.'s windows**: `burn_in=0` (was 8),
  `sequence_length=64` (was 16) and, with memory, `batch_size=64` windows
  (was 256). `batch_size` now defaults to `None`: 256 rows without memory,
  as before. A window's first row reads no previous action or reward (Ni et
  al.'s `a[0] = r[0] = 0`), unless the window starts from a stored memory.
  *Upgrade:* pass `burn_in=8, sequence_length=16, batch_size=256` to train
  as before.
- **Recurrent TD3 is Ni et al.'s**: its actor maximises min(Q1, Q2), and
  `policy_delay` defaults to `None`, 2 without memory as before and 1 with
  it; with memory, TD3's and REDQ's critics read the agent's [-1, 1]
  actions, not the env's units. Results with memory change. Upgrade: pass
  `policy_delay=2` for the delayed actor; the critics' action units have no
  option.
- **Recurrent SAC's numerics are Ni et al.'s**: with memory, the squashed
  log-density subtracts log(1 − tanh² + 1e-6) (also TQC's and RVI-SAC's;
  REDQ's and ASAC's already did), the critics' squared errors are summed,
  and the temperature steps alpha on the actor loss's own log-densities.
  Results with memory change, and no option restores the earlier numerics.
- **SAC, TD3, REDQ, TQC, ASAC and RVI-SAC can share a memory.** With
  `share_encoder=True`, `memory=` and `PreviousAction()`, the critic's
  encoder and memory block read the observation and the previous action
  for both networks, as Ni et al.'s shared recurrent network does; the
  action the critic is asked about joins after the memory. The critic's
  loss trains it and the actor reads it without a gradient. Without
  `PreviousAction()` the agent refuses a shared memory.

- **Three defaults now come from the agents' reference code.** An audit of
  every agent's defaults against its original code found these without a
  source:
  - SAC's actor and temperature step from the first update, as
    softlearning's do; `policy_update_start` and `alpha_update_start` were
    2,000. Default runs do not change (the warm-up is 10,000 steps); runs
    with a shorter `learning_starts` do. Upgrade: pass both at 2,000 for the
    old behaviour.
  - REDQ warms up for 5,000 steps (`learning_starts`), its official code's
    `start_steps`, not 10,000. Upgrade: pass `learning_starts=10_000`.
  - DAgger's expert share falls linearly from 1 to 0 over 15 iterations,
    the reference code's `LinearBetaSchedule(15)`. `beta_decay` becomes
    `beta_schedule`: `LinearBetaSchedule(rampdown_rounds)` or
    `ExponentialBetaSchedule(decay)`, both in `ajax.agents.DAgger.DAgger`.
    Upgrade: `beta_decay=d` becomes
    `beta_schedule=ExponentialBetaSchedule(d)`; the old default was
    `ExponentialBetaSchedule(0.0)`.

- **DAgger fits its policy as its reference code does.** At the end of each
  iteration of `iteration_steps` steps, it trains for 4 epochs over every
  state the replay holds, in shuffled minibatches of 32
  (HumanCompatibleAI/imitation's `DAggerTrainer`); before, it took one
  gradient step per environment step. Its policy is a Gaussian with one
  learned standard deviation per action dimension (categorical for discrete
  actions), fitted by likelihood with an entropy bonus of weight 1e-3, and it
  acts by sampling; before, it was deterministic and fitted by squared error.
  This changes results. The new `fit` argument picks the fit:
  `IterationFit(epochs=4, entropy_weight=1e-3)`, the default, or
  `OnlineFit()`, the earlier one; both are in `ajax.agents.DAgger.DAgger`.
  DAgger takes no `train_frequency`: its fit sets it. Upgrade: pass
  `fit=OnlineFit()` for the old behaviour, and to restore a DAgger
  checkpoint saved before this release.

- **`normalize_rewards` divides by the discounted return's spread and
  clips, as SB3's `VecNormalize` does.** It divided each reward by the
  running standard deviation of the single-step reward, which is 0 for a
  constant reward (CartPole, MountainCar, Acrobot): every reward became
  ±10,000, and recurrent PPO with normalised rewards failed masked
  CartPole. `reward_normalization_gamma` now defaults to the agent's
  `gamma` (0.99 for APO, ASAC and RVI-SAC), and normalised rewards are
  clipped to ±10, at collection, at replay sampling and in evaluation.
  This changes results for runs with `normalize_rewards=True`. Upgrade:
  pass `reward_normalization_gamma=0` to divide by the single-step
  reward's standard deviation again (now clipped).
- **PPO normalises observations and returns by default**, as ppo2's MuJoCo
  run wraps its env in `VecNormalize`: `normalize_observations=True`,
  `normalize_rewards=True` (the return's spread, with `gamma`, clipped at
  10) and the new `observation_clip=10.0`, which on-policy agents take
  (replay agents refuse it). This changes PPO's results. A sweep no longer
  varies `gamma` while the reward normaliser discounts with it; set
  `reward_normalization_gamma` to sweep it. Upgrade: pass
  `normalize_observations=False, normalize_rewards=False` for the old
  behaviour.
- **PPO's defaults are ppo2's MuJoCo run**: one env (was 4) and 64-64 tanh
  layers (was 128-128), so 2048 steps make ppo2's 32 minibatches of 64.
  This changes results. Upgrade: pass `n_envs=4, actor_architecture=("128",
  "tanh", "128", "tanh"), critic_architecture=("128", "tanh", "128",
  "tanh")`.
- **APG's in-context controller, IQL and PQN follow their reference code.**
  - `APG.contextual_controller` builds the reference's transformer layers:
    no bias outside the input embedding, LayerNorm epsilon 1e-5, and an MLP
    four times as wide (buswayne/in-context-controller, `--bias False`).
    `MemoryConfig` gains `bias`, `layer_norm_epsilon` and `mlp_ratio`, whose
    defaults keep every other memory unchanged. Upgrade: a controller saved
    before restores with `bias=True, layer_norm_epsilon=1e-6, mlp_ratio=2`.
  - IQL's actor learning rate decays to 0 by a cosine over the run's
    updates, its reference Learner's default
    (`actor_learning_rate_decay="cosine"`). A run split into calls passes its
    whole horizon (`total_timesteps`) to each. Upgrade:
    `actor_learning_rate_decay=None` keeps the rate constant, as the
    reference's fine-tuning config does; pass it to fine-tune a state
    trained offline.
  - PQN's defaults are purejaxql's MinAtar config: 128 envs of 32 steps, 2
    epochs of 32 minibatches, RAdam at 5e-4 decayed linearly over the run
    (`learning_rate_decay="linear"`), epsilon decaying over the first 10% of
    the run. Upgrade: `n_envs=8, n_steps=128, n_epochs=4, num_minibatches=4,
    learning_rate=2.5e-4, learning_rate_decay=None, epsilon_decay_frac=0.5`.

- **DQN's defaults are CleanRL's `dqn.py`** (cleanrl `fe8d8a0`), its
  vector-observation reference: a 120-84 ReLU network (was 128-128), a
  replay of 10,000 (was 100,000), batches of 128 (was 64), 10,000 warm-up
  steps (was 1,000), one update every 10 environment steps (was every
  iteration) and a target refresh every 50 updates (was 500), CleanRL's
  500 environment steps. The authors' centered RMSProp and Huber loss stay.
  This changes results. Upgrade: pass `architecture=("128", "relu", "128",
  "relu"), buffer_size=100_000, batch_size=64, learning_starts=1_000,
  train_frequency=1, target_update_interval=500` for the old behaviour.
- **Replay agents take `train_frequency`**, SB3's `train_freq`: from
  `learning_starts`, an update each time the steps collected reach a
  multiple of it. The default, 1, updates every iteration, as before, on
  every agent but DQN. An evaluation between two updates logs the last
  one's training metrics.

- **APO's defaults are its reference code's MuJoCo config** (xtma/apo,
  `mujoco_appo.py`): rollouts of 10 envs x 200 steps (was 4 x 2,048), 20
  minibatches per epoch (`num_minibatches=20`; was cut by `batch_size`),
  advantages not normalised (was normalised) and `nu=1.0` (was 0.1). This
  changes results. A rollout's `n_steps * n_envs` must now be a multiple of
  `num_minibatches`; `num_minibatches=0` cuts it by `batch_size` as before.
  To reproduce earlier runs, pass `n_envs=4, n_steps=2048,
  num_minibatches=0, batch_size=64, normalize_advantage=True, nu=0.1`. The
  benchmark's APO entry runs 500 such rollouts, evaluated every 20,000
  steps, as the reference.
- **Per-task presets.** `Agent.preset(name, env_id, **overrides)` builds an
  agent with the values its reference code tunes for one task, named after
  the task ("Hopper", "AntMaze", "Atari") rather than an env id; the
  arguments given win, and the run config records the name under
  `"preset"`. Each agent module keeps its presets, with their sources, in a
  `PRESETS` table: ASAC's ten Gymnasium MuJoCo tasks, TQC's and REDQ's five
  MuJoCo tasks, CrossQ's Swimmer, IQL's AntMaze, TD3's D4RL (TD3+BC), PPO's,
  PQN's and DQN's Atari, PQN's CartPole, and DreamerV3's DMC, whose values the
  world-model paper protocol now reads. No default changes.
- **Hyperparameter sweeps in one program.** `agent.train(seed=...,
  sweep={"actor_learning_rate": [1e-4, 3e-4]})` trains several
  configurations, each with every seed, in one compiled program, as
  PureJaxRL does by vmapping over hyperparameters. Each member trains as a
  separate run of its configuration would, up to floating-point rounding,
  and `agent.members` lists the seed and values of each leading row. SAC
  and PPO declare which fields can vary (their learning rates, `gamma` and
  the like); other agents, and settings that change shapes, are refused.
  To allow it, PPO's GAE no longer takes `gamma` and `gae_lambda` as
  static jit arguments; results are unchanged.
- **DreamerV3 can keep its replay latents in host memory.** With
  `replay_on_host=True`, the posterior latents stored with each replay row
  (about 99% of the replay's bytes: 8 GB per seed for 2^20 rows at 12M) stay
  in pinned host memory, inside the training state, so that more seeds fit
  on one accelerator, or a run fits on a busy one. Results are bitwise those
  of the default; each update is a little slower. A checkpoint restores
  each array into the memory its skeleton keeps it in, so a resumed run
  keeps the latents on the host.
- **The actor and the critic can share their encoder; image PPO now does
  by default.** PPO, APO, SAC, TD3, REDQ, TQC, ASAC, RVI-SAC, AVG and IQL
  take `share_encoder`. With `True` the two networks read the observations
  through one encoder (the hidden layers or the CNN, and with PPO or APO
  the memory block). The critic owns it, and the actor reads a copy
  refreshed after every update. PPO and APO train it with both losses, as
  ppo2's one network; the off-policy agents with the critic's loss alone,
  the actor reading it without a gradient, as SAC-AE and DrQ do; their
  encoder is `actor_architecture`, and the critic's `critic_architecture`
  layers read its features with the action. `None`,
  the default, follows each agent's reference code: PPO shares its CNN, as
  ppo2 and CleanRL do on Atari; every other network stays apart, as
  before. This changes the results of PPO with `cnn_image_shape`.
  - **Upgrade:** to resume an image PPO checkpoint saved before, or to
    keep the earlier networks, pass `share_encoder=False`.
- **Recurrent PPO's heads each read the memory through a layer of their
  own**, as PureJaxRL's recurrent PPO does (`ppo_rnn.py`: a Dense(128) and
  a ReLU per head, orthogonal with gain 2). The new
  `NetworkConfig.head_architecture` gives any agent's networks such hidden
  layers after the encoder and the memory block, and `head_kernel_init`
  their initialiser. This changes the results of PPO with `memory`. Its
  actor and critic keep separate memories: a shared one fails the memory
  probe, even with these layers.
  - **Upgrade:** to resume a recurrent PPO checkpoint saved before, or to
    keep the earlier networks, set
    `agent.network_args = agent.network_args.replace(head_architecture=())`.
- **DreamerV3 trains faster on the GPU.** The world model's gradient
  through its 64 filtering steps now takes each RSSM weight's gradient once
  per update, as one product over all steps, instead of adding 64 small
  per-step products. Results are the same up to floating-point rounding.
  On a shared L40S (MuJoCo Warp Hopper), an update took 6-10% less time at
  1 and 2 seeds; it has not been timed on a machine with no other job. It uses about
  0.2 GB more GPU memory per seed, and the CPU bench's DreamerV3 run is
  about 6% slower.
- **The `playground` extra allows MuJoCo up to 3.15.** It held `mujoco`
  and `mujoco-mjx` below 3.10 for one bug: Playground 0.2 compares MuJoCo
  versions as strings, so its `ReacherEasy` and `ReacherHard` failed on 3.10
  and later with `'MjSpec' object has no attribute 'find_body'`. As a
  deliberate workaround, Ajax now gives Playground's Reacher builder
  upstream's fix (Playground commit 33f1b284), only while the installed
  Playground still compares strings; it goes once a Playground 0.x release
  holds that commit. Every Playground task, Reacher included, takes MuJoCo
  3.6 to 3.15 (MuJoCo Warp computes contact forces from 3.14).
- **MEW temperature annealing.** `MEW()` (Adamczyk et al., 2026) lowers the
  temperature of a maximum-entropy agent (SAC, ASAC, AVG, CrossQ, REDQ,
  RVI-SAC, TQC) at a pace set by how much its recent rewards vary, in place
  of the agent's own temperature rule. It is opt-in: no agent's default
  changes. Other agents refuse it, naming the `entropy_temperature`
  capability they lack.
- **Logged runs evaluate between training chunks.** With a `LoggingConfig`,
  training runs up to each evaluation as one compiled chunk, and the
  evaluation runs between chunks as a program of its own, as Brax does.
  Before, the evaluation sat inside every training step, which slowed the
  steps between evaluations too. Evaluations come at the same steps as
  before, with the same results up to floating-point rounding. On MuJoCo
  Warp (L40S, 10 seeds), a million-step run evaluated every 10,000 steps
  took 4% less time with SAC and 1% less with PPO.
- **Faster REDQ, and SAC without its unneeded gates.** REDQ evaluates only
  the 2 target critics its target draws, as its official code does (Ajax
  evaluated all 10), and its 20 critic steps no longer copy every critic at
  each step. SAC no longer checks its 2,000-step actor and temperature
  starts at every update when, as by default, its updates start later.
  Results are the same up to floating-point rounding. At 10 seeds on a
  GTX 1080 Ti, REDQ took 20% less time and SAC 5% less; REDQ took 10%
  less on a CPU.
- **Datasets load into the replay in one step.** `train_offline`,
  `PriorData` and retained data used to write a dataset into the replay
  one row per env at a time, which took about 20 s per million rows on a
  GPU. They now write it at once, with the same result. IQL's offline run
  on a million rows (1080 Ti, 2,000 updates) went from 17 s to 3 s.
  `fill_replay(buffer_state, data)` and `seed_replay(agent_state, data,
  env_args)` no longer take the replay's buffer: drop that argument.
- **Evaluation on another device.** `LoggingConfig(evaluation_device=...)`
  scores each evaluation in a thread on that device, a second GPU or the
  CPU, while training goes on. The scores are those of the evaluation in
  place, and they reach the backends under their own timestep. It is
  opt-in: by default training still waits for each evaluation.
- **Training on MuJoCo Warp.** On an NVIDIA GPU, agents now train on
  Playground tasks and the `"mujoco:"` tasks built with
  `build_env_from_id(..., physics="warp")`, about five times faster than on
  pure JAX for SAC and PPO on an L40S. Every online continuous-action agent
  was checked. Before, every agent failed on its first step: the auto-reset
  merged each physics array env by env, and Warp keeps its contact buffer
  for the whole batch of environments. That buffer now passes through the
  reset. Warp refuses a MuJoCo before 3.13 (the first whose Warp reports
  the convex collisions it drops), a CPU, `differentiable_reset=True` and
  APG, saying why. Pure-JAX runs are unchanged.
- **Warp's contact room.** MuJoCo Warp keeps one contact buffer for all the
  worlds a run steps at once (seeds times envs). The `"mujoco:"` tasks left
  it at MuJoCo Warp's default, 48 contacts in all, which 47 Hopper worlds
  overflowed, and Warp then drops contacts with only a printed warning. They
  now give it 49,152 (1,024 worlds of 48), and a Warp step that runs out of
  contact or constraint room stops the run with an error.
- **Warp's convex-collision room.** MuJoCo Warp sizes the buffer of its
  convex (GJK/EPA) collisions like the contact buffer unless told, and each
  physics call allocates scratch for every slot: 320 MB on
  `"mujoco:Pusher-v5"`. Each CUDA graph Warp captures of a call reserves
  its own addresses for that scratch, and on an 11 GB GPU, after about 76
  graphs (a few PPO evaluations on Pusher), new ones failed with an
  out-of-memory error while under 1.4 GB was in use. The `"mujoco:"` tasks now give the buffer a slot for each of
  their geom pairs in 1,024 worlds (47 MB of scratch on Pusher), and a step
  that drops convex collisions stops the run with an error.
- **Gymnasium's MuJoCo tasks in JAX.** `"mujoco:HalfCheetah-v5"`,
  `"mujoco:Hopper-v5"`, `"mujoco:Walker2d-v5"`, `"mujoco:Swimmer-v5"`,
  `"mujoco:Reacher-v5"`, `"mujoco:Pusher-v5"`,
  `"mujoco:InvertedPendulum-v5"` and `"mujoco:InvertedDoublePendulum-v5"`
  run Gymnasium's own models and rules on MJX, inside the compiled program,
  and so do `"mujoco:Ant-v5"`, `"mujoco:Humanoid-v5"` and
  `"mujoco:HumanoidStandup-v5"`. The tasks come from the gymnasium-mjx
  package, installed by the new `gymnasium-mjx` extra; without it, a
  `"mujoco:"` id raises an ImportError naming the extra.
  *Upgrade,* for code written against main since 0.5 (no release held
  these tasks): install `ajax-rl[gymnasium-mjx]`, as the `playground` extra
  alone no longer brings them, and import `gymnasium_mjx` where you imported
  `ajax.environments.mujoco`, which is gone. The ids are unchanged.
  A mujoco_playground env object, such as gymnasium-mjx's
  `PlaygroundTask(gymnasium_mjx.make("Hopper-v5"))`, can be given to an
  agent in place of an id; it trains and evaluates the same way.
- **Agent benchmark filled in.** SAC, TD3, RVI-SAC and ASAC now have scores
  on all fifteen DeepMind Control tasks, APO's HumanoidWalk run finished, and
  REDQ, TQC, CrossQ, TD-MPC2 and DreamerV3 have CheetahRun scores, from runs
  on a GPU ([Agent benchmark](docs/reproduction/benchmark.md)).
- **Agent benchmark rerun at the new defaults.** PPO, APO, DQN, PQN and
  REDQ were rerun at `2ef57fe`; the page lists what moved (PPO on CheetahRun
  215 to 497, PQN on Breakout 24 to 71, DQN on Breakout 84 to 50; REDQ on
  CheetahRun stays at about 910). The other agents' rows are from the
  earlier commits
  ([Agent benchmark](docs/reproduction/benchmark.md)).
- **Agent benchmark page in tabs.** One tab per suite, each with its table, a
  heatmap and learning curves. `benchmarks/suite/publish.py` writes the
  tables, figures and the README summary from the records, and a test checks
  they still match.
- **Adam keeps its moments as one vector per optimiser.** Each agent's Adam
  runs on the gradients joined into one vector; weight decay, the learning
  rate and gradient clipping stay per array. The maths is unchanged: float32
  results move by an ulp or two. On an L40S, agents ran 6% to 17% faster;
  on a Mac's CPU, IQL runs about 17% slower. A checkpoint saved with one
  moment per array restores: its moments are joined on load.
  `ajax.networks.utils.map_optimizer_moments(opt_state, params, edit)`
  edits moments in either layout. Upgrade: code reading
  `opt_state` moments by the parameters' tree calls
  `map_optimizer_moments` instead.
- **Three ways to keep an expert and change what is around it**
  (`ajax.extensions.structure`), all off unless asked for:
  `OuterLoopReference(target_channels, max_change)` has the policy move the
  target the unchanged expert reads (Arroyo and Giraldo, 2020);
  `GainScheduledLaw(expert, obs_width)` under `ExpertGains(max_factor=...)`
  has it set a rate-limited multiplier per gain (Bloor et al., 2024); and
  `BumplessTracking(reading_channels)` has the expert's memory follow the
  action applied (Hanus et al., 1987). APG and UDRL refuse tracking.
- **A final evaluation and a step ledger.** `ajax.log.final_evaluation`
  scores a run's seeds on fixed episode sets, keyed by the task and the seed
  number, so every arm and the expert meet the same episodes; it returns
  per-episode costs and trip counts. `ajax.ledger` counts every environment
  step of a run against one budget, pretraining included:
  `online_steps(agent, budget)` gives the `n_timesteps` that spends it
  exactly.
- **AdaStop compares paired runs.** `AdaStop(..., paired=True)` and
  `compare(..., paired=True)` test the differences between same-numbered
  seeds, for runs whose seed `i` shares something across agents, such as its
  evaluation episodes. The default test is unchanged.
- **Runs at any sensor noise level, and a measured reward.** Evaluation and
  UDRL read the expert's observation under the run's params, not the env's
  defaults. `MeasuredRewardWrapper(env)` trains on the env's
  `info["measured_reward"]`; evaluation still reports the true reward.
- **TD-MPC2 evaluates at multiples of `log_frequency`.** Its evaluations
  drifted from the env steps (65,535, 98,302, ...) and a long call returned
  one empty row. They now land on exact multiples, one row each, so its
  evaluation numbers shift slightly; training is unchanged.
- **Faster APG, TD-MPC2, UDRL and DQN on MinAtar**, with the same maths.
  APG's transformer controller caches its keys and values during a rollout
  (`MemoryCell(..., cache_keys_values=True)`, off for every other agent).
  TD-MPC2's planner rolls its policy-prior candidates out once per decision,
  not once per iteration (12% less time per decision on an L40S; results
  move by rounding). UDRL's episode-stream scan is unrolled (54% faster on
  MinAtar on a GPU, same bits). DQN's replay keeps MinAtar's 0/1
  observations in a byte, a quarter of the memory, and reads them back as
  the same float32.
- **PORL.** `porl(CloningPretrain(expert))` gives SAC's keyword arguments for
  Xiao et al. (2025): the expert's clone stays frozen and acts epsilon-greedily
  (`EpsilonGreedyPresample`) while a fresh critic trains, then the agent
  fine-tunes it. The update ratio and the critics stay the agent's own settings.
  The module's docstring lists where it departs from the paper.
- **Three more ways to use an expert or recorded data.** `RLPD` and
  `RetainedDemonstrations` keep their rows in a ring of their own, which no
  later step evicts, and `RLPD` fills half of each batch from it. `CHEQ` blends
  the agent's action with the expert's, by a weight that falls as the critics
  disagree. The update ratio and the critics stay the agent's own settings.
  Each one's docstring lists where it departs from its paper.
- **n-step returns on SAC.** `n_step` sums that many rewards before the
  critics' target bootstraps, stopping at an episode's end. The return is
  uncorrected, as Rainbow's is, with no entropy bonus for the steps between.
  The first update waits for each env's replay to hold `n_step` rows. 1 is the
  default and changes nothing.
- **An offline phase on the agent's own observations.** `ExpertPrefill` takes
  `offline_updates`, as `PriorData` does, so an agent reading observation
  features has offline updates on rows that hold them, which a dataset cannot.
- **A recording expert of its own.** `ExpertPrefill`, `RetainedDemonstrations`
  and `RLPD` take `expert=`. The agent's `expert_policy` is called on every
  step collected; this one on the recording's steps alone, so an arm with no
  expert online queries none.
- **IQL takes `normalize_rewards`**, as SAC does. Off by default.
- **`ajax.ledger` charges `JSRLCurriculum`'s gate** and
  `ResidualPolicy(zero_start=True)`, whose pretraining costs no step, where it
  refused one and missed the other. A run with a gate can stop short of its
  budget by less than one evaluation, which no run length spends exactly, and
  `assert_budget` takes that.
- **Representations during training.** `RepresentationProbe` reads an
  agent's activations and parameters on a fixed set of states every
  `probe_interval` steps, writes them to a directory per seed, and logs each
  layer's effective rank, alignment with the previous probe, activation norm
  and dead units. Off unless listed. An architecture's activations are now
  layers without parameters, so flax's `capture_intermediates` reads a layer
  after its nonlinearity; saved parameters are unchanged. The agents on the
  on-policy family now bind `env_args` for their extensions. `python -m
  ajax.representation`, with the new `manifolds` extra, embeds a run's
  activations (Aligned UMAP, M-PHATE) and weights (PCA beside a matched random
  walk) and plots its metrics. `replay_states=` also keeps observations of a
  training batch at each probe, on a replay agent.
- **On-policy agents train the steps they are asked for.** PPO (with or
  without memory), APO and PQN trained one rollout more than their budget
  in every `train` call. They now train the whole rollouts the budget
  holds, at least one, as their original implementations do, and a run
  split into calls of whole rollouts ends where one call does.
- **APO evaluates at PPO's cost, as its official code does.** Its reward
  rate (`Eval/mean average reward`) took 10,000 more steps per test episode,
  so each of APO's evaluations lasted up to ten times as long as PPO's. It
  now follows the official evaluation: 10 environments of 1,000 steps,
  stopped once 10 trajectories have ended, and the mean of their return /
  length. With the default `num_episode_test=10` it shares the test
  episodes' run.
- **A simulator that diverges no longer ends a run.** On a Brax or Playground
  env, a step whose observation or reward is not finite now ends its episode
  as a termination, with reward 0, and the run goes on. Before, one such step
  made every network parameter NaN. This is a workaround: the physics behind
  it, on Playground's humanoid tasks, is unchanged. Runs log the count as
  `Train/non-finite env steps`, and the benchmark's records keep it per seed.
  Runs without such a step are unchanged, and checkpoints saved before this
  restore, their count at 0.
- **Playground tasks run on a GPU.** They crashed there, because Ajax chose
  pure-JAX physics on a CPU only and a GPU fell through to Playground's Warp
  default. Pure JAX is now the default on every device, so a run's physics no
  longer depends on the device; `build_env_from_id(..., physics="warp")`
  selects Warp, which needs a GPU.
- **Reproduction protocol, version 2.** A comparison whose score range says
  nothing about learning registers its own margin, with the reason. SAC and
  TD3 against Stable-Baselines3 on Pendulum (specs version 2) register ±14
  and list what their matched arms still cannot match. PQN's specs (version
  3) drop the optimiser from that list, since Ajax's PQN now uses
  purejaxql's.
- **Expert guidance on Pendulum.** A pre-registered comparison of
  `ExpertPrefill`, `JSRLCurriculum`, `IBRL` and `ResidualPolicy` against SAC
  alone, with a swing-up controller as the expert; the results are in the
  reproduction docs.
- **A benchmark of every agent** (`benchmarks/suite/agent_suite.py`): the
  continuous agents on MuJoCo Playground's CheetahRun, the discrete ones on
  Breakout-MinAtar, each at its defaults. `time` measures an agent's
  compile time, speed and memory; `run` trains a range of seeds in chunks
  that resume where the last one stopped and commits a record after each.
  [Its results](docs/reproduction/benchmark.md) cover ten agents on nineteen
  tasks.
- **The SAC family shares its update steps.** REDQ, TQC, ASAC and RVI-SAC
  share one actor step (`update_soft_actor`), and the soft actor-critics
  keep their actor's and temperature's steps through one helper
  (`keep_actor_then_update_temperature`), both in `ajax.agents.temperature`,
  so `fixed_alpha` works one way in SAC, ASAC and RVI-SAC. REDQ and AVG use SAC's soft Bellman target, and
  IQL's update reads as its value, actor and critic steps. Results do not
  change.
- **Known issue: the hopper and finger tasks with several seeds.** An XLA
  bug stops Playground's `HopperHop`, `HopperStand`, `FingerSpin`,
  `FingerTurnEasy` and `FingerTurnHard` from compiling when they are batched
  two ways, such as several seeds evaluated over several episodes.
  The environments guide gives the workaround, an XLA flag.

- **`train(devices=...)` splits the seeds over several devices.** Each
  device trains a consecutive slice of the seeds, or of a sweep's
  configurations over the seeds, at the same time; the results come back
  in the usual order on the first device. Without `devices` nothing
  changes.
- **`agent.save(state, path)` and `load`.** `save` writes the state with
  the agent's class and its plain constructor arguments; `ajax.load(path)`
  or `PPO.load(path)` returns `(agent, state)`. Arguments that are objects
  (a prebuilt environment, extensions, an expert policy) are passed to
  `load` again. `save_checkpoint` and `load_checkpoint` are unchanged, and
  read these files too.
- **Fixed: training held extra copies of its state.** Each evaluation
  between chunks of training returned a copy of the whole state, replay
  included. A resumed run also kept the shorter replay it had grown out of
  until the call ended. Evaluations now update the state in place, and a
  resume frees the replay it replaces. No result changes. A state passed
  as `initial_state` was already used up by the call; now its old replay
  is freed too.
- **Faster: training chunks compute only their last update's logs.** A
  logged run computed the update logs (losses, gradient norms, the
  ensemble's spread) at every step and read them once per evaluation. Now
  only the step before an evaluation computes them. Measured on an RTX 2080
  Ti at 10 seeds: SAC 4.9%, TD3 4.6%, TQC 3.9% less time per step; CrossQ
  and REDQ unchanged. Same steps in the same order; results move by
  floating-point rounding at most.
- **Faster: CQL and Cal-QL score their sampled actions in one critic pass**
  where there were four. Same values to rounding.
- **New: `TDMPC2.preset("MuJoCo", env_id)`.** The two settings the latest
  official TD-MPC2 code changes for its gym MuJoCo tasks: `discount_max=0.99`
  and `rho=0.7`. TD-MPC2's defaults are unchanged.
- **Changed default: a `train` call given no `logging_config` evaluates and
  prints.** It evaluates about ten times over the call (every tenth of its
  steps, rounded up to whole iterations of the agent), prints a line for
  each (the mean return over the seeds, with the lowest and highest), and
  returns the evaluations where it returned `None`. **Upgrade:** pass
  `logging_config=None` for the earlier behaviour: no evaluation, nothing
  printed, `None` returned, and the fastest run. A call with a
  `LoggingConfig` is unchanged.
- **New: the evaluations by name.** `train`'s second value is still the
  dict of logged names, and now also has `evaluations.returns` (seeds x
  evaluations) and `evaluations.timesteps`.
- **New: `agent.evaluate(state, episodes=10, seed=0)`**, the returns of
  fresh episodes of each seed's trained policy, one row per seed, acting as
  `agent.policy` does; on a Gymnasium environment the episodes step in
  Python, one seed after another. The hook of that
  name on agents with their own loop (UDRL, APG, DreamerV3, TD-MPC2) is now
  `evaluation_metrics`; `TDMPC2MultiTask.evaluate` is unchanged.
- **New: `LoggingConfig(on_evaluation=...)`**, a function called in the
  training process with each seed's evaluation.

### Upgrading from 0.5.0

The changes above that can break code or results each end with an "Upgrade:"
line saying what to do, most often the arguments that restore the earlier
behaviour: `train` without a `logging_config` (it now evaluates and prints),
PPO (value clip, TensorFlow 1's Adam, normalisation, one env and 64-64
layers, image PPO's shared encoder, recurrent PPO's heads), SAC's actor and
temperature start, DQN and its Atari preset, PQN, APO, APG's controller,
IQL's learning rate, REDQ's warm-up, DAgger's fit and `beta_schedule`,
`normalize_rewards`, the recurrent SAC family's networks and windows, Adam's
moments kept as one vector, the action range of `mujoco:InvertedPendulum-v5`
and `mujoco:Pusher-v5`, the `mujoco:` tasks' extra, the renamed
`LoggingConfig(sweep=...)` and `ConditioningMetrics`, `act` without a
reward, and the JAX floor. Checkpoints of recurrent SAC-family agents and of
DAgger saved before this version do not restore at the new defaults, and
image and recurrent PPO checkpoints restore with the arguments their Upgrade
lines give. The rest:

- **An expert must keep its action's last axis**, as the expert guide has
  asked: `expert(obs)` returns `(..., action_dim)`, an index column `(..., 1)`
  on discrete actions. One that returned `(...,)` and ran by broadcasting is
  now refused; add `[..., None]`.
- **On-policy runs train one rollout fewer per `train` call**, so their
  results move a little. A call asked for 8,192 steps of 1,024-step rollouts
  now stops at 8,192, not 9,216. *What to do:* compare with runs of this
  version. Code that took a second call's budget from the timestep reached
  can pass the run's remaining budget instead.
- **`JSRLCurriculum` follows its paper by default.** It read a default of 1000
  steps and fell with time. It now reads the horizon from the task and moves
  to the next stage when a moving average of the combined policy's evaluations
  comes within a tolerance of its best. `schedule="random"` is JSRL-Random.
  To keep the old form, pass `schedule="time"`: `decay_frac` alone now raises.
  `eval_episodes` now defaults to 1, Ajax's value and not the paper's, since
  each evaluation spends steps on the plant. *What to do:* pass
  `eval_episodes=10` for the old gate.
- **`ResidualPolicy` keeps the expert during the warm-up.** Its warm-up executed
  uniform actions without the expert; it now draws uniform residuals around
  it. `zero_start=True` starts the policy as the expert, and
  `critic_reads_residual=True` has the critics read the residual, as both
  papers do. Runs with a residual policy and a warm-up change. *What to
  do:* compare with runs of this version.
- **`PriorData`'s offline updates train SAC's actor and temperature.** They
  ran below `policy_update_start` and `alpha_update_start`, so only the critics
  moved. Those starts still count the env steps collected online. Runs with
  `PriorData` change. *What to do:* compare with runs of this version.
- **IQL's state value reads normalised observations**, as its actor and critics
  do. Runs with `normalize_observations=True` change. *What to do:* retrain;
  no option restores the raw read.
- **A replay row keeps the action executed.** IQL's unsquashed samples left the
  action box, the env clipped them, and the replay kept the raw sample beside
  the reward of the clipped one. Rows now hold the clipped action, as IQL's
  reference does. Runs training IQL online change. On other replay agents only
  a row where an expert's action left the box changes.
- **Cloning reads its inputs as the run does.** It divided by another standard
  deviation than the run on low-variance columns, and padded each epoch's last
  batch with zero rows. Runs with `CloningPretrain` change, and
  `reset_actor_head=True` now reaches TD3's output layer.
- **An expert reads the run's params.** It read the env's default params, so a
  sensor set through params reached the agent and not the expert. Evaluation
  and UDRL pass them too.
- **The `plane` group takes `target-gym>=0.7,<0.9`**, from a commit until 0.8.0
  is released. Build its experts with
  `REGISTRY[name].make_pid_controller().batched()`.
- **Fresh `playground` installs build the Reacher tasks.** MuJoCo Playground
  0.2.0 compares versions as strings, so `ReacherEasy` and `ReacherHard`
  failed on `mujoco` 3.10 and later with
  `'MjSpec' object has no attribute 'find_body'`. Ajax now patches
  Playground's Reacher builder, and the extra takes `mujoco` 3.6 to 3.15
  (see "The `playground` extra allows MuJoCo up to 3.15" above).
- **APO's `Eval/mean average reward` changes.** It was the mean reward over
  10,000 steps per test episode, the episodes restarting. It is now the
  official code's measure: the mean return / length of the first 10
  trajectories to end on 10 environments of up to 1,000 steps, whatever
  `num_episode_test` is. *What to do:* compare with runs of this version.
- **Fresh `playground` installs import MuJoCo again.** The extra now holds
  `mujoco-mjx` to `mujoco`'s range, `>=3.6,<3.16`. `mujoco-mjx` 4.0 requires
  `mujoco-core`, which MuJoCo 4 split out of `mujoco`, so installers paired it
  with `mujoco` 3.9 and `import mujoco` failed with
  `OSError: libmujoco.so.3.9.0: cannot open shared object file`. The two
  ranges move together.
- **`log_frequency=1` evaluates from the first step.** With one env it skipped
  the evaluation at step 1, so the run came out one evaluation short and its
  last row stayed empty. Other settings evaluate as before.
- **`LoggingConfig` evaluates every 10,000 steps by default**, not every
  1,000: 100 evaluations over a million steps. At 1,000, evaluation took
  about half the time of a 10-seed SAC run on MuJoCo Warp. *What to do:* pass
  `log_frequency=1_000` to keep the old rate.
- **`ajax.state.BaseAgentConfig` and `ajax.agents.recurrent.RecurrentReplayConfig`
  are removed.** Nothing has read them since 0.4.0: `expose_recent_rollout`,
  `burn_in`, `sequence_length` and `stored_state` are each agent's own fields.
  *What to do:* drop any import of them.
- **`ajax.state.with_batch_stats` is now `network_variables`.** It returns the
  same variables, and also the encoder a network shares with another
  (`share_encoder`). *What to do:* rename the call; no result changes.
- **The SAC family's update functions.** `critic_value_readers` moved from
  `ajax.agents.critics` to `ajax.agents.update_steps`, and `critic_step`
  builds it unless an agent passes its own. The SAC family's TD targets and
  SAC's soft policy loss take their key as `key`, not `rng`.
  `SAC.compute_td_target` no longer takes `recurrent`, nor `pre_train`
  `bc_min_log_std` and `bc_action_clip_eps`, which no caller set (they are
  constants now). *What to do:* code calling these by keyword renames or
  drops the argument; no result changes.

## 0.5.0

What a user of 0.4.0 meets:

- **Three new agents**, CrossQ (Bhatt et al., ICLR 2024), TQC (Kuznetsov
  et al., ICML 2020) and RVI-SAC (Hisaki and Ono, ICML 2024), an
  average-reward SAC, each checked one training step at a time against its
  authors' code. Ajax has nineteen agents.
- **Gymnasium environments, if you choose them** (`"gymnasium:<id>"`, the
  `gymnasium` extra): slower, as they step in Python, and a warning says
  so.
- **A trained agent acts and loads in one call**: `agent.policy`,
  `agent.predict` and `load_checkpoint`.
- **Logging goes through backends**, TensorBoard by default.
- **Each agent is one file on a shared family**, and the expert tools
  (residual RL, gain mode, observation features, EDGE, IBRL, JSRL, the
  warm-up and the prefill) work on every agent they fit.
- **Random numbers are stable**: keys are derived by name, so an option or
  an extension leaves every other draw as it was, and resets are keyed by
  episode.
- **Agents do what their authors' code does** where they differed: ASAC,
  REDQ, AVG, PQN, APO, IQL, APG's schedule and IBRL.
- **A replay reserves memory for the rows a run writes**, and the replay
  and incremental agents' updates run faster on a CPU.
- **The documentation site has a version per release.**

### Upgrading from 0.4.0

Each change below can break code or results that worked on 0.4.0, with
what to do about it. The sections after it give the details.

- **Every run draws other numbers from the same seed.** Keys are derived
  by name, collection and updates draw on two streams, resets are keyed by
  episode and evaluations by phase and timestep; several agents now follow
  their authors' code (next item); and the replay and incremental agents'
  update runs under a jit of its own, which XLA rounds differently.
  *What to do:* compare 0.5.0 results with 0.5.0 runs, not with 0.4.0's.
  `episode_keys=False` (`ajax.environments.create.build_env_from_id`, or
  `with_episode_keys(env, on=False)`) keeps 0.4.0's resets, but not its
  other draws.
- **Agents that now follow their authors' code**, so their results move:
  ASAC (a termination drops the next value), REDQ, AVG (its log-std head
  read as a log-variance), PQN and APO (time limits), IQL (its two
  critics' errors summed), APG (its learning-rate schedule steps the
  matrices alone), IBRL (its target selects on a fresh critic subset),
  EDGE (it scores the action executed). DQN draws its warm-up actions as
  the other agents do; PPO, APO and IQL start a PID actor's log-std at -1,
  as the others do; PPO, APO, PQN and AVG keep one set of observation
  statistics, in the collector. A pretraining that runs the agent's updates
  (`PriorData`, `BellmanPretrain`) keeps the states those updates give the
  other extensions, where the next phase read their initial states.
  *What to do:* nothing; re-run results you compare against.
- **IBRL acts as its authors' code does by default**
  (`IBRL(hybrid_acting=True)`): collection and evaluation execute the
  expert's action where the target critics rate it higher. *What to do:*
  `IBRL(hybrid_acting=False)` keeps 0.4.0's IBRL, which changed the target
  alone.
- **SAC with an expert no longer adds `ExpertWarmup(fraction=0.7)` and
  `ExpertPrefill(n_steps=20_000)` on its own.** *What to do:* pass them in
  `extensions=` to keep them.
- **Runs log to TensorBoard by default**, under `./tensorboard/<run id>/`,
  where 0.4.0 logged to Weights & Biases. `use_wandb` and
  `use_tensorboard` still work, with a FutureWarning. *What to do:*
  `LoggingConfig(backends=(WandbBackend(project, group),))` for W&B (with
  `pip install "ajax-rl[wandb]"`), `backends=()` for no files.
- **Checkpoints are written in format 3.** One saved before resets were
  keyed by episode is refused by an agent whose environment keys them.
  *What to do:* resume it with the environment built with
  `episode_keys=False`. `load_checkpoint(agent, path)` restores a
  checkpoint without a 0-step `train` call.
- **Brax environments reset as Playground's do** (`FreshAutoResetWrapper`)
  when resets are keyed by episode, the default. *What to do:*
  `episode_keys=False` keeps 0.4.0's stack.
- **Public names removed or moved.** The 0.4.0 compatibility layer is gone
  (Removed, below): each agent's `train_<A>`, `state`, `utils` and `core`
  modules, the `<A>Config` views and `agent.agent_config`, SAC's
  deprecated keywords, and the old step and loss names. Besides:
  - `agent.dreamer_config`, and TD-MPC2's `agent.agent_config`, are
    `agent.model_config`;
  - `ajax.agents.DreamerV3` and `ajax.agents.TDMPC2` no longer re-export
    `DreamerV3Config`, `MODEL_SIZES` and `TDMPC2Config`: import them from
    `ajax.agents.DreamerV3.state` and `ajax.agents.TDMPC2.state`;
  - the agents' target helpers (`compute_td_target`, `compute_td3_td_target`
    and the others), now in their agents' files, also return the value they
    bootstrapped: unpack one more value;
  - `PIDTermsWrapper` is the `PIDTermsInput` extension;
    `ActionPipelineResult.rng` is gone; `ajax.agents.steps` is
    `ajax.agents.update_steps`; the ring rules moved from
    `ajax.agents.DreamerV3.replay` to `ajax.buffers.ring`;
  - a name an agent module only imported for its own use (`ActorCritic`,
    `EnvParams`, `CNNSpec`, `AlphaConfig`, `run_config` and the like) no
    longer imports from that module: import it from its own module;
  - the helpers of SAC's removed observation keywords (`augment_obs`,
    `augment_from_batch`, `expert_state_dim`, `flatten_expert_state` and
    `maybe_append_train_frac` in `ajax.evaluate` and
    `ajax.environments.interaction`, `expert_next_actions`) are gone:
    `ExpertActionInput`, `ExpertStateInput` and `TrainingProgressInput` do
    their work.
- **Calls that ran on 0.4.0 and now raise**, each naming what to pass:
  `EDGEExploration` under gain mode (EDGE executes the expert's env action
  where the policy's gains go), refused when the agent is built; `BellmanPretrain` without a seeded replay
  (`ExpertPrefill` or `PriorData`), where it ran on an empty one;
  `ConditioningMetrics` and `BiasVoreDecomposition` on an agent that
  stores no steps (APG), where they logged nothing; IBRL's acting with an
  expert other than the agent's under a residual policy; a replay that has
  wrapped, resumed by an agent with a larger `buffer_size`.
- **No dependency moved into an extra.** A new one, `gymnasium`, installs
  Gymnasium with MuJoCo for the opt-in Gymnasium environments. In a
  checkout, `uv sync` no longer installs wandb: `uv sync --group wandb`
  does.
- **The benchmark** (`benchmarks/agent_bench.py`) adds CrossQ, TQC, IQL
  and DAgger and records each row's device; the other agents' runs are
  unchanged, and its baseline is re-recorded with five trials.

### New since 0.4.0, in brief

Not all of it has a section below:

- **CrossQ** and **TQC**: declared agents, with conformance checks against
  their authors' code; critics may predict quantiles
  (`NetworkConfig(critic_quantiles=N)`).
- **RVI-SAC** and the pieces it brings to the discounted agents:
  `ValueCentering` (a target centred on a learned reward rate) and
  `ResetCost` (terminations charged a learned cost); an extension's
  `on_target` may now learn from the target.
- **Gymnasium environments**, opt-in, by id or as `GymnasiumEnv`.
- **IBRL** acts as its authors' code does (`hybrid_acting`, on by default)
  and can choose softly (`soft_choice=True`, `soft_choice_beta`), as their
  `ibrl_soft`; its target selects on a fresh critic subset.
- **The expert tools reach every agent they fit**: EDGE's gates every
  continuous off-policy agent with an expert; residual RL and gain mode
  every continuous agent with one; the observation features
  (`ExpertActionInput`, `ExpertStateInput`, `TrainingProgressInput`,
  `PIDTermsInput`) every agent on the shared collector. Evaluations log
  the replay's expert share (`Eval/expert share`).
- **Evaluation acts through the agent's controller**, as collection does.
  Fixed: Brax and Playground evaluation now keeps the wrappers a user put
  over Ajax's environment; it ran without them.
- **The update's own jit**: the replay and incremental agents' update is
  compiled as a call of its own, which XLA's CPU pipeline runs about 8-10%
  faster (DQN, SAC, AVG; PERFORMANCE_REPORT.md), a deliberate workaround
  for its scheduling.

### Changes in detail

- **Gymnasium environments, if you choose them**: `"gymnasium:HalfCheetah-v5"`
  (or `GymnasiumEnv(...)` for an environment of your own) trains any agent on
  a Gymnasium environment, MuJoCo's tasks included. It steps in Python,
  outside the compiled program, so it is slower and its seeds train one after
  another; a warning says so and names the closest JAX tasks, with what
  differs. The new `gymnasium` extra installs MuJoCo for it. Nothing changes
  for JAX environments.
- **RVI-SAC.** A new average-reward agent, `RVISAC` (Hisaki and Ono, ICML
  2024): SAC learned by RVI Q-learning, its target `r - c 1(terminated) -
  xi + V'(s')` going on through terminations, `xi` following the batch mean
  of the next values, and a reset cost `c` learned as a Lagrange
  multiplier on the termination rate. Its defaults, initialisation,
  update order and evaluation action are the authors'
  (yhisaki/average-reward-drl); one update matches theirs leaf by leaf
  (`tests/conformance/test_rvisac_original.py`).
- **ValueCentering and ResetCost.** Two extensions bring RVI-SAC's pieces
  to the discounted agents. `ValueCentering(rule)` centres a one-step
  target on a learned reward rate (Naik et al., RLC 2024) by one of three
  rules in `ajax.agents.centering`: `RVIBatchMean`, `TDErrorCentering`,
  `ReferencePoint`. `ResetCost()` has the target go on through
  terminations and charges them a learned cost (`ajax.agents.reset_cost`).
  RVI-SAC calls the same functions.
- **What `on_target` may learn from.** An extension's `on_target` may now
  return `(target, metrics, ext_state)` to update its own state, and its
  batch holds `next_values` (the value the target bootstrapped),
  `terminated`, `predictions()` and `target_value_at(obs, actions)`.
  `update_steps.critic_step` returns the agent state (its critics stepped,
  the extensions' states updated) in place of the critic state, and
  `ExtensionStack.apply_on_target` returns the states as a third value.
  The agents' target helpers (`compute_td_target`, `compute_td3_td_target`,
  `compute_redq_td_target`, `compute_tqc_td_target`,
  `compute_asac_td_target`, `compute_avg_td_target`, IQL's
  `compute_bellman_target`, DQN's two) also return the value they
  bootstrapped. DQN's `td_target_fn` may return `(target, next_actions,
  next_values)`; one returning the target alone still works. Two new
  capabilities: `one_step_target` and `continuing_target`. An
  `Extension.check_stack(stack)` hook refuses a stack that cannot hold an
  extension. The outputs of every existing agent and extension are
  unchanged.
- **Pretraining keeps the states its updates move.** A pretraining that
  runs the agent's updates (PriorData, BellmanPretrain) now keeps the
  states those updates gave the other extensions, and a later pretraining
  reads the states the earlier ones left, where it read their initial
  ones.
- **`NetworkConfig.squash_sigma_point_mean`.** A squashed policy's
  deterministic action can be the mean of `tanh` at the latent mean plus
  and minus its standard deviation (RVI-SAC's authors' evaluation action),
  in place of `tanh` of the mean.
- **A replay reserves memory for the rows its run writes.** The replay
  agents' replays (SAC, TD3, REDQ, ASAC, TQC, CrossQ, IQL, DQN, DAgger,
  their recurrent forms too) held `buffer_size // n_envs` rows per env
  however short the run: 38 MB per seed on Pendulum. A run now holds the
  rows it writes, those written before training (ExpertPrefill, PriorData,
  an offline dataset) included, plus one, at most `buffer_size // n_envs`
  per env; a resumed run grows the replay to the uninterrupted run's, as
  the world models' do. The numbers are unchanged: the runs replay the
  same rows. A checkpoint saved before restores and resumes as it did.
  A replay that has wrapped and is resumed by an agent with a larger
  `buffer_size` now raises, naming `buffer_size`, as DreamerV3's does; it
  kept its smaller ring silently.
  The ring rules moved from `ajax.agents.DreamerV3.replay` to
  `ajax.buffers.ring`: `count_ring_rows` as it was, `size_ring` now
  returning the ring length alone (each replay grows its own state).
- **Logging backends.** `LoggingConfig(backends=(...))` names where every
  run logs its evaluations: `TensorBoardBackend(folder)`,
  `WandbBackend(project, group)`, or a backend of your own, any picklable
  object with `open(run)`, `log(run_id, step, metrics)` and `close()`
  (`LoggingBackend`; an optional `start(run)` runs in the caller before
  training). One backend object serves every seed's run. `ajax.logging` now
  exports `LoggingConfig`, `LoggingBackend`, `RunInfo`,
  `TensorBoardBackend` and `WandbBackend`; `ajax.logging.wandb_logging`
  still works. `backends=()` logs nowhere; train still returns the evaluations.
  Nothing default changes: without `backends`, `use_wandb` (on
  by default) and `use_tensorboard` decide as before. Setting either flag
  together with `backends` is refused. `config` defaults to an empty dict.
  `WandbBackend(steps=False)` creates each run and sends it no evaluation,
  which `use_wandb` with `sweep=True` names, as before.
- **The documentation site has a version per release.** It opens on the
  latest release's documentation; each release keeps its own as X.Y, and
  main's is the development version, dev, marked as such. A release's
  pages link to its source at its tag. The Release workflow deploys a
  release's version (mike).
- **A trained agent acts and loads in one call.** `agent.policy(state,
  seed_index)` returns a policy: `carry = policy.reset(n_envs)`, then
  `action, carry = policy.act(obs, carry, done, reward)` acts on the
  environment's own observations, in its units, exactly as the agent's
  evaluation acts (the observation normalised as the agent does, its
  features, a residual policy or gain mode, a recurrent actor's memory,
  UDRL's command, a world model's state). `agent.predict(state,
  observation)` returns one action for an agent without memory.
  `load_checkpoint(agent, path, **train_options)` restores a saved state
  into an agent built with the same arguments, its skeleton built with the
  run's train options where they shape the update (APG's schedule). TDMPC2MultiTask has no policy yet.
  Training and evaluation are unchanged: their programs are the same.
- A gymnax step no longer warns that float64 is unavailable: its
  terminated and truncated flags convert to float32 directly. Every
  number is unchanged.
- **ConditioningMetrics and BiasVoreDecomposition log on PPO, APO, PQN
  and AVG without `expose_recent_rollout`.** An extension declaring
  `reads_last_rollout` has an on-policy or incremental agent keep its
  latest rollout; before, these logged nothing. They now require
  `stored_steps` (a replay or such a rollout), which APG lacks.
  `expose_recent_rollout` still works. Runs that logged these metrics
  are unchanged.
- An extension passed bare (`extensions=X`) is refused with a TypeError
  that shows the tuple to write, `extensions=(X(...),)`, instead of
  saying only that it is not iterable.
- **Documentation**: the agent and extension totals match the code
  (thirty-two extensions; `PIDTermsInput` joins the catalogue), the memory
  table lists every agent, and Why Ajax adds TorchRL and Tianshou, drops
  TQC and CrossQ from what Ajax lacks and installs from PyPI. A fast test
  checks the totals and lists against the code.
- **Documentation examples run in the tests**, as the README's do: each
  page's Python blocks in order, the pages that train in the slow tier.
  Two examples did not run and are fixed: Environments used an undefined
  environment, and Comparing agents' `estimate` trained 100,000 steps, which
  ends inside a PPO rollout and leaves the last evaluation NaN.
- **Documentation site**: the world models' reference-comparison records
  (protocol, pre-registrations, diagnosis, results) leave the site and stay
  on GitHub, where the site's links to them now point; the design notes
  move under the Developer guide.
- The README says Ajax runs on a CPU or a GPU, and that its GPU speed is
  not yet measured, instead of putting every run on the GPU.
- **Resets are keyed by episode** (PEGASUS, Ng and Jordan 2000), on by
  default: env i's k-th episode starts on a key of (i, k), and a gymnax
  env's step t in it draws on a key of (i, k, t), so runs that differ by an
  option, an extension or their updates start every episode alike. gymnax
  envs get `EpisodeKeyedAutoResetWrapper` under their own wrappers, and
  brax stacks auto-reset as playground's (`FreshAutoResetWrapper`).
  `episode_keys=False` (`build_env_from_id`, or `with_episode_keys(env,
  on=False)`) reproduces earlier runs. Checkpoints are format 3; one from
  before is refused with episode keys on. Every run draws other numbers.
- **An evaluation's keys follow its training phase and timestep**
  (`ajax.log.evaluation_keys`), not its count: the log frequency no longer
  changes an evaluation's episodes, and the online evaluations after
  `train_offline` no longer replay the offline ones' keys. Every logged
  evaluation draws other episodes; training is unchanged.
- **No key is drawn twice.** The observation noise (gymnax and brax),
  InitialStateWrapper's initial state and ModelReferenceWrapper's reference
  draw on keys derived by name from the key the inner env is handed whole,
  so wrapping an env leaves the env's own draws as they were. The expert's
  collection (ExpertPrefill, MCPretrain, CloningPretrain, recorded datasets)
  splits its carry first instead of carrying an env's step key on, and
  TD-MPC2's task embeddings no longer draw on the policy's initialisation
  key. Runs with these draw other numbers.
- **Each extension draws on keys of its own, by name.** In every phase an
  extension's key is derived from its name and its occurrence among the
  stack's extensions of that name (`ajax.extensions.base.extension_key_names`),
  so adding, removing or moving another extension changes none of its keys.
  A pretrain or post_update running the agent's own steps (BellmanPretrain,
  PriorData, PhiRefresh, MCPretrain's rollout) draws on a key lent off the
  agent's, which then gets its own back. The action stage's extensions (EDGE's
  gates, IBRL's choice) and evaluation's choosers draw on keys derived from
  the step's instead of advancing the collection's or the evaluation's
  stream, and IBRL's subset and soft choice draw by name, so either option
  leaves the other's draw. `ActionPipelineResult.rng` is removed: a
  pipeline's key argument is the action stage's. Runs with extensions draw
  other numbers; runs without keep theirs.
- **Options and extensions no longer move the updates' keys.** A key
  that exists only under an option, a count or an extension is derived by
  name or index instead of drawn from the stream: the extensions'
  post_update, an actor that steps on some updates only (policy_delay,
  policy_update_start), several critic or gradient steps per update
  (num_critic_updates, n_gradient_steps), PPO's and APO's minibatches,
  ExpertWarmup's decision and a recurrent network's initial carry. Runs that
  differ by one of them share every other draw, and SAC, REDQ, TQC, ASAC
  and AVG no longer draw a dropped actor step's keys again before
  policy_update_start. The agents using any of these draw other numbers.
- **Updates and collection draw on two streams of keys.** Collection draws
  on its own key, `collector_state.rng`, and the updates on the agent
  state's, each handing out its keys after its carry
  (`ajax.random_keys`): an update drawing more or fewer keys leaves the env
  steps, the action noise and the warm-up as they were, and a forced reset
  draws on a key derived from the collection's. Every agent but APG and the
  world models draws other numbers from the same seed. Checkpoints are
  written in format 2; an older one restores with the collection's key
  derived from the updates'.
- **DreamerV3 is a declared agent**, read from `agents/DreamerV3/DreamerV3.py`
  on a new family, `OwnReplayAgent` (`ajax.agents.families`): each tick its
  row collector stores one row per env in a replay of its own, sized for
  each `train` call (`prepare_replay`), and it runs the updates its
  schedule gives the absolute tick. Its keywords are fixed fields,
  keyword-only after `env_id`; `gamma` is derived, no keyword.
  `agent.dreamer_config` is renamed `agent.model_config`. Deleted, without
  a deprecation path: `train_DreamerV3`, `DreamerV3AgentConfig` and
  `agent.agent_config` (its four fields are DreamerV3's) and
  `agent.train_kwargs`'s entries. The names moved: `TrainRatio`, `EnvSpec`,
  `env_spec` (now `measure_env`) and `DreamerV3State` to `DreamerV3.py`;
  `policy_step` (now `observe_and_act`), `PolicyCarry` and
  `initial_policy_carry` (now `make_initial_carry`) to `world_model.py`;
  `train_metric_keys` (now `learner.list_train_metrics`); `bytes_per_row`
  (now `replay.count_row_bytes`); `MetricsAccumulator` to `ajax.log`. Its
  extension context drops `agent_config` and `total_timesteps`, which no
  extension read. Training is unchanged, bitwise.
- **TD-MPC2 is a declared agent** on the own-replay family, read from
  `agents/TDMPC2/TDMPC2.py`: its keywords are fixed fields, keyword-only
  after `env_id`. The `gamma` and `seed_steps` fields keep the values
  passed (`None`: derived from the episode length); the values used are
  `agent.resolved_gamma` and `agent.resolved_seed_steps` (read
  `agent.gamma` for the derived discount no more). `agent.agent_config` is
  renamed `agent.model_config`, on `TDMPC2MultiTask` too, and
  `TDMPC2Config` no longer subclasses `BaseAgentConfig` (its
  `expose_recent_rollout` is gone). Deleted, without a deprecation path:
  `train_TDMPC2` and `agent.train_kwargs`'s entries. The names moved:
  `Schedule` (now `FixedLengthSchedule`), `EpisodicSchedule` and
  `TDMPC2State` to `TDMPC2.py`; `planner_policy` (now
  `planner.plan_for_envs`); `update_metrics_zeros` (now
  `core.make_zero_update_metrics`); `clip_grad_norm`, `make_world_model_tx`
  and `make_policy_tx` from `core` to `TDMPC2/optim.py`; the ring's creation
  to `buffer.make_episode_buffer`. `agents.TDMPC2` no longer re-exports
  the classes (import them from `ajax` or their modules). Its extensions
  are bound, to an empty context. Training is unchanged, bitwise.
- **UDRL runs the action stage.** `JSRLCurriculum` and EDGE's fixed gate
  hand its expert steps, and its segment keeps the choice executing the
  expert's action (the expert's own, or a residual of 0), which its actor
  fits; `StorePolicyAction` keeps the policy's own instead. The gates draw
  on a fourth split of the step's key, taken only with an action extension.
  Runs without one are unchanged, bitwise.
- **UDRL observes the observation features.** `ExpertActionInput`,
  `ExpertStateInput`, `TrainingProgressInput` and `PIDTermsInput` join each
  observation of its segments, before the command, in collection and
  evaluation; UDRL's collector calls the expert through the shared wrapper
  (the expert first, gain mode last). Runs without features are
  unchanged, bitwise.
- **The world models observe the training progress and PID terms.**
  `TrainingProgressInput` and `PIDTermsInput` join each observation DreamerV3
  and TD-MPC2 collect and evaluate: their encoders read them, and DreamerV3's
  decoder reconstructs them with the env's columns. `TDMPC2MultiTask`, which
  trains on logged observations, refuses them. Runs without features are
  unchanged, bitwise.
- **DQN and PQN take an expert.** `expert_policy=` (an index per row) and
  `eval_expert_policy=`: collection tracks the expert, evaluations log its
  return, and `JSRLCurriculum` and the expert's observation features run on
  both; DQN, which stores the expert's actions, also takes `ExpertPrefill`,
  `ExpertWarmup` and `ExpertValueMetrics` (Q at the stored index). PQN now
  fits Q at the actions its steps executed, the policy's own without an
  action extension. Runs without an expert are unchanged, bitwise.
- **IQL under a residual policy takes JSRL, EDGE and IBRL's acting.** Where
  one hands the agent's expert the step, IQL's replay keeps the residual
  that executes the expert's action, 0, beside the executed action, which
  its actor fits; IBRL acting with another expert is refused (a residual
  need not reach that expert's action). `StorePolicyAction` still stores
  the policy's choice. The action pipelines' result carries the new
  columns (`policy_action_for_expert`, `stored_policy_action`). Runs that
  were accepted before are unchanged, bitwise.
- **APG logs its expert's return.** Each evaluation also rolls out
  `eval_expert_policy`, else the agent's `expert_policy`, alone on the same
  systems, and logs `Eval/episodic mean expert reward` and `Eval/expert
  bias` (NaN without an expert), as every agent does; APG takes
  `eval_expert_policy`, which it refused before. Training is unchanged,
  bitwise; evaluations gain the two keys.
- **APG observes the observation features.** `ExpertActionInput`,
  `ExpertStateInput`, `TrainingProgressInput` and `PIDTermsInput` join the
  observation its controller reads in the differentiable rollout, their
  memory afresh at each episode start; the expert's features keep their
  gradient there (`ObserveInputs.differentiable`), as the expert a residual
  policy acts with does. `closed_loop_rollout` takes `observe` and its
  `Rollout` keeps `policy_observation`. Runs without features are
  unchanged, bitwise.
- **DQN takes StorePolicyAction.** Its replay, on the replay family's
  collector, stores the policy's index where the run picks it; DAgger
  refuses the ablation as missing a capability (`reward_learning`: it
  learns from its expert's labels alone, no stored action). Runs without
  it are unchanged, bitwise.
- **Fixed: EDGE scores the executed action.** Under `ResidualPolicy`,
  `EDGEExploration`'s scoring gates compared the expert's action with the
  policy's residual, while every critic is trained on the executed action
  (the residual through the expert). They now compare it with the action
  the step would execute, as `IBRL`'s acting does. Runs with EDGE and a
  residual policy train differently; other EDGE runs do not change.
- **Gain mode refuses `EDGEExploration`** when the agent is built, as it
  refuses `JSRLCurriculum` and `ValueBox`: EDGE executes the expert's env
  action where the policy's gains go. It ran unnoticed when the expert had
  as many gains as the env has action dimensions, and failed when training
  started otherwise.
- **APG's schedule steps its matrices alone**, as its reference does: with
  `lr_schedule="warmup_cosine"` (`contextual_controller`'s default) the
  biases, LayerNorm scales and PID gains keep `learning_rate`. Scheduled
  APG runs train differently from before. The shared optimiser takes the
  option as `OptimizerConfig.vector_learning_rate`.
- **DQN, DAgger, UDRL and APG are declared agents**, each read from
  `agents/<A>/<A>.py`: keyword-only after `env_id` (DAgger's
  `expert_policy` included), fixed fields, `<A>Config` a view of them.
  DQN and DAgger are on the replay family, UDRL and APG on a new one,
  `OwnIterationAgent` (`ajax.agents.families`): the agent writes its
  iteration, report and evaluation, the loop resumes and logs; a train
  call's options (APG's `reset_optimizer_on_resume`) go to its
  `configure_call`, and `train_offline` refuses it. Their old modules
  are deleted, without a deprecation path (`train_DQN`, `train_DAgger`,
  `train_UDRL`, `train_APG`, each agent's `state`, UDRL's `utils`): the 0.4.0 compatibility layer is removed in this release. Their names are in
  the agent files, some renamed: APG's `make_controller`,
  `make_agent_state`, `compute_rollout_returns` (its `key` and
  `n_systems`), `make_step_through_expert`; UDRL's `scale_command` and
  `compute_actor_loss`; DAgger's `compute_beta` and
  `choose_learner_action`; init, update and evaluation are methods. UDRL
  takes `cnn_extra_obs_dim` and `cnn_spec`; DAgger and UDRL take
  `eval_expert_policy`, which APG refuses (`NotWired`) until its evaluation
  rolls out an expert; APG refuses a bad `lr_schedule` when it is built.
  Training is unchanged, bitwise, but for DAgger's replay, which now
  stores the expert's next action (`next_a_expert`, unread): its pipeline
  reads the expert's action collection computes, as every pipeline does.
- **UDRL logs its eval_expert_policy's return.** UDRL takes
  `eval_expert_policy`, as every agent with an expert does: each evaluation
  logs that expert's return on its episodes (`Eval/episodic mean expert
  reward` and `Eval/expert bias`), the expert taking no other part in the
  run. Runs without one are unchanged, bitwise.
- **The row collector and evaluate_policy observe features.** With
  observation features (`env_args.observers`), the world models' row
  collector appends them to every row, fresh at each episode's start, and
  `evaluate_policy` takes `agent_state` for the frozen training progress, as
  `evaluate` does. Runs without features are unchanged, bitwise.
- **Discrete experts outside DAgger.** A discrete expert's action index, an
  int `(n, 1)` column, now steps the env in the expert's own rollouts (the
  replay prefill, the cloning and Monte-Carlo rollouts), enters
  `ExpertWarmup`'s mix as the policy's index, and enters `ExpertActionInput`
  one-hot (`ExpertInAgentUnits.action_count`): PPO and APO run with one on
  CartPole. Continuous runs are unchanged, bitwise.
- **A skipped actor step logs the last one that ran.** On the updates whose
  actor step is skipped (TD3's and CrossQ's `policy_delay`, any agent's
  `policy_update_start`), the actor's logged metrics are now those of its
  last real step, NaN before its first (`update_steps.run_actor_if`; the
  state keeps them in `last_actor_metrics`). TD3 logged zeros there,
  CrossQ and IQL NaN, and SAC, TQC, REDQ, ASAC and AVG the metrics of the
  step they computed and dropped before `policy_update_start`. Training
  is unchanged; only the logs move. A checkpoint saved without the field
  restores it as NaN. `run_if` lost its `fill` option, which TD3 alone
  used.
- **AVG is a declared agent**, `agents/AVG/AVG.py`, on a new family,
  `IncrementalAgent` (`ajax.agents.families`): one update on each step as
  it comes, no replay. Keyword-only after `env_id`, fixed fields,
  `AVGConfig` a view of them; `train_AVG`, `AVG.state` and `AVG.utils`
  are removed in this release, their names moved
  (`value_loss_function` and `policy_loss_function` are
  `compute_critic_loss` and `compute_policy_loss`; `init_AVG`,
  `update_AVG_values` (`update_step_statistics`), `update_agent`,
  `update_value_functions`, `update_policy` and `make_train` became
  methods). AVG claims the warm-up it always had before a positive
  `learning_starts`, so `ExpertWarmup` reaches it, and it takes
  `policy_update_start` and `eval_expert_policy`. Training is unchanged,
  bitwise.
- **ASAC is a declared agent**, `agents/ASAC/ASAC.py`, as SAC is:
  keyword-only after `env_id`, fixed fields, `ASACConfig` a view of them;
  `train_ASAC`, `ASAC.state` and `ASAC.utils` are removed in this release, their names moved (`value_loss_function` is `compute_critic_loss`;
  `init_ASAC`, `update_agent`, `update_value_functions`, `update_policy`
  and `make_train` became methods). ASAC now takes `policy_update_start`,
  `alpha_update_start`, `eval_expert_policy` and `StorePolicyAction`, and a
  scheduled `target_entropy_per_dim`. A recurrent ASAC given extensions is
  refused by the family's check, as every recurrent agent is, with its
  message. Training is unchanged, bitwise.
- **REDQ is a declared agent**, `agents/REDQ/REDQ.py`, as SAC is:
  keyword-only after `env_id`, fixed fields, `REDQConfig` a view of them
  (no longer a `SACConfig` subclass); `train_REDQ` and `REDQ.state` are removed in this release, their names moved (`value_loss_function` is
  `compute_critic_loss`; `init_REDQ`, `update_agent`,
  `update_value_functions`, `update_policy` and `make_train` became
  methods). REDQ now takes `policy_update_start`, `alpha_update_start`,
  `eval_expert_policy`, `BellmanPretrain` and `StorePolicyAction`, and
  `target_entropy_per_dim` takes a schedule besides a number and
  `"mbpo"`. Training is unchanged, bitwise.
- **TQC is a declared agent**, `agents/TQC/TQC.py`, as SAC is: keyword-only
  after `env_id`, fixed fields, `TQCConfig` a view of them (no longer a
  `SACConfig` subclass); `train_TQC` and `TQC.state` are removed in this release, their names moved (`init_TQC`, `update_agent`,
  `update_value_functions`, `update_policy` and `make_train` became
  methods). TQC now takes `policy_update_start`, `alpha_update_start`,
  `eval_expert_policy`, `BellmanPretrain` and `StorePolicyAction`, and
  a scheduled `target_entropy_per_dim`. Training is unchanged, bitwise.
- **SAC is a declared agent**, `agents/SAC/SAC.py` on the replay family, as
  IQL, CrossQ and TD3 are. What changes for a caller:
  - the constructor is keyword-only after `env_id`; its fields and
    `agent_config` are fixed once built; `SACConfig`, a view of the fields, is removed in this release;
  - `train_kwargs` is empty: read the fields (`agent.policy_update_start`);
    `expert_policy` holds the expert as passed, `agent.expert` the one in
    agent units;
  - SAC's equations are in `SAC.py`, renamed by their verb:
    `compute_soft_bellman_target`, `compute_soft_policy_loss`,
    `compute_soft_policy_objective`, `compute_temperature_loss`,
    `compute_alpha_temperature_loss` (`compute_td_target` and
    `sample_next_actions` keep their names); the temperature is in
    `ajax.agents.temperature`, the action pipeline in
    `ajax.agents.action_pipeline`;
  - the old modules (`train_SAC`, `SAC.state`, `SAC.core`,
    `SAC.action_pipeline`) are removed in this release, their names moved; the functions that became methods (`init_SAC`, `update_agent`,
    `update_value_functions`, `update_policy`, `make_train`) raise
    TypeError with the method's call form; `SAC.core` keeps
    `init_soft_actor_critic`, `soft_actor_step` and the 0.4.0
    `update_temperature`;
  - the deprecated keywords are fields of `SACDeprecatedKeywords`:
    `store_policy_action` builds `StorePolicyAction` where it acted (with
    an expert, outside gain mode), and `target_entropy_initial_per_dim`
    with `target_entropy_ramp_frac` builds the ramp `target_entropy_per_dim`
    now takes as a schedule; both warn.

  Training is unchanged: every final state is bitwise the same, and so is
  the training program's text.
- **StorePolicyAction** (`ajax.extensions.expert`), SAC's
  `store_policy_action` as an extension for every replay agent on the
  family: the replay stores the action the policy chose, not the one
  executed. It acts in the controller alone, through a new controller
  phase, `choose_replay_action`; TD3, CrossQ and IQL take it now, and the SAC family (SAC's `store_policy_action` keyword is removed in this release).
- **A soft actor-critic's target entropy may be a schedule**:
  `target_entropy_per_dim` takes a function of the timestep
  (`ajax.schedule`, as TD3's `exploration_noise`) on every agent with the
  shared entropy temperature (`EntropyTemperature`): CrossQ now, the SAC
  family as each is declared. SAC's `target_entropy_initial_per_dim` and `target_entropy_ramp_frac` are removed in this release: pass `target_entropy_per_dim=linear(...)`.
- **Every agent with an expert takes eval_expert_policy**, SAC's option:
  the expert whose return each evaluation logs, if not the training one
  (`ExpertGuided`). **Every agent on the shared loop reads
  LoggingConfig.sweep**, which only SAC read: a sweep evaluates only in the
  last fifth of training. Runs without either are unchanged.
- **BellmanPretrain runs on TD3**, as on SAC: a replay agent with a
  discounted Q critic and target critics gives it its critic step without
  extensions (`ReplayAgent.extension_values`); REDQ and TQC take it once
  declared. It now requires target critics, so CrossQ and DreamerV3 refuse
  it for that reason, as they refused it before for another.
- **Every replay actor-critic takes policy_update_start**, SAC's knob:
  TD3, CrossQ and IQL keep the actor's steps from that timestep on, and
  CrossQ, as every soft actor-critic, takes alpha_update_start for its
  temperature. Both default to 0, no wait: runs that leave them unset are
  bitwise the same.
- **IQL, CrossQ and TD3 are declared agents.** Each is one file,
  `agents/<AGENT>/<AGENT>.py`, on the replay family of the new
  `ajax.agents.families`: its hyperparameters are dataclass fields, declared
  once with the paper's defaults. What changes for a caller:
  - the constructor is keyword-only after `env_id`;
  - an agent's fields and `agent_config` are fixed once built
    (`dataclasses.replace(agent, gamma=0.9)` builds another), and
    `agent_config` is a view of the fields;
  - `TD3Config`'s `learning_starts` default (100) gives way to TD3's
    (25 000), which TD3 always used;
  - `IQLConfig`, `CrossQConfig` and `TD3Config` were views of the fields and are removed in this release;
  - `train_kwargs` is empty: read the agent's fields and attributes
    (`agent.buffer`, TD3's `agent.pipeline`, CrossQ's read-only
    `agent.alpha_args`); `make_train` takes only the keywords every agent's
    takes (no `buffer`, `expert_policy` or `action_pipeline`);
  - `expert_policy` holds the expert as passed, which the run config logs;
    `agent.expert` is the one read in agent units;
  - the old modules (`train_IQL`, `IQL.state`, `train_CrossQ`,
    `CrossQ.state`, `train_TD3`, `TD3.state`) are removed in this release, their names moved (`train_TD3.update_target_networks` is
    `TD3.update_targets`). Their functions that became methods (the update
    functions, `init_<AGENT>`, `make_train`) take other arguments: calling
    one raises TypeError with the method's call form.

  Training is unchanged: every final state is bitwise the same, and so is
  the compiled program.
- **PPO, APO and PQN are declared agents**, on the on-policy family
  (`OnPolicyAgent` in `ajax.agents.families`): each is one file,
  `agents/<AGENT>/<AGENT>.py`. What changes for a caller, as for IQL,
  CrossQ and TD3:
  - the constructor is keyword-only after `env_id`;
  - an agent's fields and `agent_config` are fixed once built, and
    `agent_config` is a view of the fields;
  - `PPOConfig`, `APOConfig` and `PQNConfig` were views of the fields and are removed in this release;
  - `train_kwargs` is empty: PQN's `epsilon_start`, `epsilon_end`,
    `epsilon_decay_frac` and `td_loss_fn` are its fields; `make_train`
    takes only the keywords every agent's takes;
  - PPO's and APO's `expert_policy` holds the expert as passed, which the
    run config logs; `agent.expert` is the one read in agent units;
  - PPO's `encoder_kernel_init` defaults to `"orthogonal(np.sqrt(2))"`,
    which None still means: `PPO(encoder_kernel_init=None)` trains as
    before but logs None in the run config;
  - the old modules (`train_PPO`, `PPO.state`, `PPO.utils`, `PPO.core`,
    `train_APO`, `APO.state`, `train_PQN`, `PQN.state`, `PQN.utils`) are removed in this release, their names moved.
    `policy_loss_function` and `value_loss_function` keep their
    parameters. The functions that became methods (`init_PPO`,
    `init_APO`, the `update_agent`s, APO's `update_networks`, `make_train`)
    take other arguments: calling one raises TypeError with the method's
    call form.

  Training is unchanged: every final state is bitwise the same, and so is
  the compiled program.
- **`RolloutSplit`.** `ajax.agents.minibatch.Geometry`, how an on-policy
  rollout is cut into minibatches, is now `RolloutSplit`, and
  `minibatch_geometry` is `choose_rollout_split`: same arguments and fields,
  `kind` still `"flat"`, `"time"` or `"recurrent"`. The split also says
  where the advantages are computed (`advantages_per_minibatch`) and cuts
  the rollout (`minibatches`). The old names are removed in this release.
- **Extension phases are applied.** `ExtensionStack.fold_reward`,
  `fold_on_target` and `fold_post_update` are now `apply_reward`,
  `apply_on_target` and `apply_post_update`, `fold_init`,
  `fold_init_states`, `fold_pretrain` and `fold_eval_metrics` are
  `apply_init`, `apply_init_states`, `apply_pretrain` and
  `apply_eval_metrics`, and the two loss terms, `fold_critic_loss` and
  `fold_actor_loss`, are computed: `compute_extensions_critic_loss` and
  `compute_extensions_actor_loss`. So are `ajax.agents.loop`'s
  `fold_on_target`, `fold_critic_loss` and `fold_post_update` (also in
  `ajax.agents.update_steps`): same arguments. The old names are removed in this release. `TrainContext.stack` is
  `TrainContext.extensions`, and so is `TrainLoop.stack`.
- `ajax.agents.minibatch.rollout_actions` (`ajax.agents.PPO.core`'s
  before) is `get_actions_and_log_probs`; the old names are removed in this release.
- `ajax.agents.SAC.SAC.augmentation_features` is removed in this release, with SAC's deprecated keywords.
- `ajax.agents.SAC.expert.collect_and_store_expert_transitions` lives in
  `ajax.extensions.pretrain`, for every replay agent, and writes its rows as
  the live collector does (`policy_action` and `next_action` too); the old path is removed in this release.
- The extension phases' `ExtensionContext` parameter is named `context`
  (was `ctx`). The stack passes it positionally, so an extension that
  still names it `ctx` keeps working.
- Writing a name on a module it moved out of (`monkeypatch.setattr` on an
  old path) raises AttributeError naming its new home, where it is read:
  the write would have changed nothing.
- `checkpoint.py` reads PPO's and APO's restore rules off their state
  classes (`joint_gradient_clip`, `restore_hint`); `PPOState` is a class of
  its own, no longer an alias of `BaseAgentState`.
- `BaseAgentState.get_keys_and_new_state(n=1)` draws `n` keys from the
  training key and returns them, then the new agent state:
  `shuffle_key, agent_state = agent_state.get_keys_and_new_state()`.
  `next_keys` returns the same, the state first, until the agents still
  calling it are converted.
- `ajax.agents.update_steps.compute_gradients(loss, params)` returns the gradients
  of a loss of the parameters alone, and its aux; `gradient_step` and PPO's
  and APO's minibatch steps take their gradients with it.
- `update_steps.joint_step` is now `apply_gradients_clipped_together`, which also
  returns each network's gradient norm before the clip. `joint_step` is removed in this release.
- The declared agents (PPO, APO, PQN, TD3, IQL, CrossQ) and the shared
  modules they use name their parameters and locals in full words: an
  agent's `state` parameter is `agent_state`; the on-policy `update`'s
  `start` (and `compute_values_from_rollout_sequence`') is
  `agent_state_at_rollout_start`; APO's `minibatch_step` takes
  `value_bias` (was `b`); `get_sequence_minibatches` takes `shuffle_key`
  (was `rng`); PPO's `advantages` method is `compute_advantages`. A caller
  passing them by position, as the loop does, sees no change.
- The functions added since 0.4.0 that these modules define are named by
  verbs: `steps.when` is `run_if`, `steps.extension_key` is
  `derive_extensions_key` (its tag `EXTENSIONS` is `EXTENSIONS_KEY_TAG`),
  TD3's and CrossQ's `critic_update` and `actor_update` are `update_critic`
  and `update_actor`, IQL's equations start with `compute_`,
  `RolloutSplit.minibatches` is `cut_into_minibatches`,
  `sequence_minibatches` is `get_sequence_minibatches`, `recurrent`'s
  `rollout_sequence_values` is `compute_values_from_rollout_sequence`,
  its `actor_dist_train` is `ajax.networks.networks`'
  `get_policy_updating_batch_statistics` (beside
  `predict_value_updating_batch_statistics`, was `predict_value_train`),
  and PQN's `epsilon_schedule` method is `make_epsilon_schedule`.
- `recurrent.py` is split into labelled sections, and the machinery that
  inserts the final observation of an episode a time limit cut is named
  for it: `stream_positions` is `row_positions_with_final_observations`
  (the old name is removed in this release), and `RecurrentCarries.positions` is
  `row_positions_with_final_observations`.
- **Verb names.** `ajax.agents.steps` is `ajax.agents.update_steps`. A
  function returning a loss or a target value starts with `compute_`, one
  building a function or a network with `make_`: `critics`'
  `critic_loss_fn`, `q_regression_loss`, `q_loss_fn`, `mse_td_loss` and
  `huber_1_td_loss` are `compute_mean_critic_loss`,
  `compute_q_regression_loss`, `compute_q_loss`, `compute_mse_td_loss` and
  `compute_huber_1_td_loss`; IQL's `expectile_loss` is
  `compute_expectile_loss`; PQN's `half_mse_td_loss` is
  `compute_half_mse_td_loss`; TD3's `critic_loss` and `policy_loss_function`
  are `compute_critic_loss` and `compute_policy_loss`, and
  `gaussian_exploration` is `make_gaussian_exploration`; CrossQ's
  `batch_renorm_mlp` is `make_batch_renorm_mlp`. The 0.4.0 paths
  (`train_DQN.huber_1_td_loss`, `train_DQN.mse_td_loss`,
  `train_DQN.q_loss_fn`, `train_IQL.expectile_loss`,
  `train_PQN.half_mse_td_loss`, `SAC.core.critic_loss_fn`,
  `train_TD3.policy_loss_function`) are removed in this release. A declared agent's hooks that build an object
  start with `make_`: `make_context(total_timesteps)` (was `context`),
  `make_collector` (was `collector`, also the `TrainContext` field),
  `make_replay_buffer` (was `replay_buffer`) and
  `TrainContext.make_actor_critic` (was `actor_critic`); `behaviour` is
  `choose_behaviour`. The hooks that declare settings keep their names.
- **PPO's memory handling lives in `recurrent.py`.** PPO's losses are
  `compute_value_loss` and `compute_policy_loss`: they take the minibatch
  and no `recurrent`, `resets` or `initial_hidden`, and their keywords are
  `critic_state`, `normalize_advantage`, `entropy_key` and
  `compute_extensions_loss` (were `critic_states`,
  `advantage_normalization`, `entropy_rng` and `extra_loss_fn`). The
  networks run through `ajax.agents.recurrent`'s `get_policy_on_minibatch`
  and `predict_values_on_minibatch`, and the values GAE reads come from
  `compute_rollout_values`; each serves a network with or without memory.
  `RolloutSplit.cut_into_minibatches` and `get_sequence_minibatches` take
  what a recurrent split's sequences replay from (the episode starts and
  each network's memory at every sequence's start) as one dict. APO's
  losses take the same names, with the keywords `critic_state` and
  `value_bias` (was `b`). The 0.4.0 forms (`train_PPO.value_loss_function` and `policy_loss_function`, `train_APO.value_loss_function` and `policy_loss_function`) are removed in this release: call `compute_value_loss` and `compute_policy_loss`. `PPO.py` and
  `APO.py` no longer define the old names. Training is unchanged: every
  final state is bitwise the same, and so is the program.

- **ASAC** now does what the authors' code does (`darer/ASAC.py`): a
  termination drops the next value in the critic's target (it bootstrapped
  through it); the termination penalty follows their rule, `p_0` times the
  larger reward of the batch's first two rows; `theta` averages the reward
  without the penalty, at the actions the actor step sampled, which the
  temperature step reads too; the entropy terms are measured from
  `log(1/nA)`; and the policy's log-probability takes stable-baselines3's
  `+1e-6` in the `tanh` correction. Runs with terminations learn other
  values; continuing tasks change less.
- **REDQ** now does what the authors' code does (`watchernyu/REDQ`): its
  first update's critic targets and actor loss read the temperature 0.2,
  which the code's constructor leaves until its first temperature step, and
  the policy's log-probability takes the code's `+1e-6` in the `tanh`
  correction. Later updates read `exp(log_alpha)` as before.
- **AVG** reads its log-std head as a log-variance, as the authors' code
  does (`gauthamvasan/avg`): the policy's standard deviation is
  `exp(out / 2)`, its clip bounding the log-variance. Runs start with a
  different spread and learn otherwise.
- **PQN** now does what purejaxql does: a time limit ends an episode in
  its returns (it bootstrapped there), epsilon is read once per update
  instead of at every step, and the rollout's second-to-last step reads
  the last step's bootstrap, as purejaxql's backward pass does. Its
  reproduction comparisons become version 2.
- **APO** ends an episode at a time limit, its next value dropped, and
  leaves that step out of the loss, as xtma/apo does (`bootstrap_timelimit`):
  it bootstrapped on the final observation and trained on the step. With
  `normalize_advantage`, the advantages use the other steps' mean and
  unbiased standard deviation, floored at `1e-6`.
- **IQL** sums its two critics' squared errors, as the reference does
  (`ikostrikov/implicit_q_learning`, `update_q`): it averaged them, which
  halved the critics' gradient against Adam's eps and `max_grad_norm`.
- **`ExpertWarmup(fraction)`** (`ajax.extensions.expert`): during the
  warm-up the agent's expert takes a share of the steps, uniform actions the
  others, through a new controller phase, `choose_warmup_action` (no state
  and no key in the learner). SAC, TD3, REDQ, ASAC, CrossQ and IQL (with
  `learning_starts` above 0) run it, under residual RL and gain mode too,
  where the expert's steps store the policy action that executes its own
  action. DQN (no expert yet) and TD-MPC2 (its own collector) refuse it as
  not wired yet; TQC and AVG, which have no uniform warm-up, refuse it, as
  does TD3 given its own `action_pipeline`. SAC's `expert_fraction` keyword is removed in this release, and SAC with an expert no longer builds `ExpertWarmup(fraction=0.7)` on its own: pass the extension.
- **`ExpertPrefill(n_steps)`** (`ajax.extensions.pretrain`): the agent's
  expert acts `n_steps` steps in every env before training and its
  transitions go to the replay as collection writes its own, on SAC, REDQ,
  ASAC, TQC, TD3, CrossQ and IQL. The rows count once in the observation
  and reward normalisers, as `PriorData`'s do (one shared function,
  `ajax.agents.loop.count_in_normalisers`), and in no timestep. The
  pretraining now runs the replay's seeders (`ExpertPrefill`,
  `PriorData`) first, in stack order; `train_offline` refuses a prefill
  that would overwrite the dataset's rows. SAC's `expert_buffer_n_steps` keyword is removed in this release, and SAC with an expert no longer builds `ExpertPrefill(n_steps=20_000)` on its own: pass the extension.
- **SAC's expert prefill runs in the pretraining**, as `ExpertPrefill`:
  `init_SAC` and SAC's `make_train` lose it and `expert_buffer_n_steps`.
  It is the same algorithm on other random numbers: the prefill draws the
  extension's key, and a run whose stack held no other learner extension
  now draws one more key per update. Under its old key the prefill's rows,
  statistics and timestep are bitwise the old ones. Under `train_offline`
  its rows now come after the dataset's, and a prefill that would overwrite
  them is refused. Its rows now count in the
  observation and reward normalisers, which they skipped: a run combining
  the prefill with normalisation starts from other statistics.
- **`BellmanPretrain` requires a seeded replay** (`ExpertPrefill` or
  `PriorData` in the stack) instead of the agent's expert: with an expert
  and `expert_buffer_n_steps=0` it ran on an empty replay, where it
  pre-trained on nothing, and now it is refused. Beside `PriorData` it
  runs without an expert.
- **Fixed: gain mode's expert columns.** Under `ExpertGains` the replay's
  `a_expert` and `next_a_expert` took the width of the gains, while they
  hold the expert's env action: an expert with fewer gains than action
  dimensions crashed collection, and one with more had its action copied
  into every column. They now take the env's action width. Gain mode
  refuses an extension that uses an expert's actions where the policy's go
  (`Extension.uses_expert_actions_as_policy_actions`: ImitationLoss cloning
  its expert, OnlineBC, IBRL, LCBGatedBootstrap, CriticBlend, PhiRefresh,
  ExpertValueMetrics, CloningPretrain, MCPretrain): those are env actions,
  the policy's are gains.
- **Fixed: the expert prefill under an action transform.** SAC's prefill
  (`expert_buffer_n_steps`, now `ExpertPrefill`) wrote the expert's env
  action into the action column, which gain mode keeps for the gains. A
  prefill row now stores what
  collection stores when the expert acts as itself, the policy action each
  transform names (`policy_action_for_expert`): the anchor gains (0) under
  `ExpertGains`, and under `ResidualPolicy` a residual of 0 as the policy's
  action (IQL fits those) beside the expert's executed action. SAC runs in
  gain mode with a prefill learn other values. A prefill row ending in a
  termination keeps the reset observation as its next one, as collection
  does (ASAC's differential target continues from it); it kept the final
  one.
- `NetworkConfig.squash_log_det_eps` sets the guard inside the `tanh`
  log-det, `log(1 - tanh(u)^2 + eps)`, for an agent whose reference uses
  one; 0, the exact log-det, by default. `NetworkConfig.log_variance_head`
  reads the log-std head as a log-variance, for the same reason.
- **Development**: pull requests run the fast tier alone: the tests not
  marked slow, each under 128 gradient steps, and the conformance checks.
  The probes and every other training run in the slow tier, daily on main,
  on a labelled pull request and before a release.

### Default changes

- **Runs log to TensorBoard by default.** A `LoggingConfig` that names no
  backends writes each run's TensorBoard events and `config.json` under
  `<folder>/tensorboard/<run id>/` (the working directory by default),
  where it logged to Weights & Biases before. W&B needs the `wandb` extra
  and an account; name it with `backends=(WandbBackend(project, group),)`.
- `use_wandb` and `use_tensorboard` are deprecated: set, they warn with a
  FutureWarning pointing to `backends`, and log as before (W&B on unless
  `use_wandb=False`).
- `uv sync` no longer installs wandb in a checkout: `uv sync --group wandb`
  does. `pip install ajax-rl` never did; `ajax-rl[wandb]` does.

### Removed

- **The 0.4.0 compatibility layer.** A project pinned to 0.4.0 moves to the
  new forms when it upgrades:
  - the modules that only served moved names: each agent's `train_<A>`,
    `state`, `utils` and `core`, DQN's and TD3's `networks`, SAC's `expert`
    and `action_pipeline`. Each name is in `ajax.agents.<A>.<A>` or in the
    shared module it moved to; `init_<A>`, `update_agent` and `make_train`
    are the agent's `init`, `update` and its family's `make_train`. SAC's
    `core.soft_actor_step` and `init_soft_actor_critic` and the 0.4.0 loss
    forms (`train_PPO.value_loss_function`, `policy_loss_function`,
    `train_APO.value_loss_function`) have no replacement: call
    `compute_value_loss` and `compute_policy_loss`;
  - the former names `Geometry`, `minibatch_geometry`, `rollout_actions`,
    `stream_positions`, `joint_step` and the `fold_<phase>` aliases (now
    `RolloutSplit`, `choose_rollout_split`, `get_actions_and_log_probs`,
    `row_positions_with_final_observations`,
    `apply_gradients_clipped_together` and `apply_<phase>`), and the step
    functions `ajax.agents.loop` re-exported (import them from
    `ajax.agents.update_steps`);
  - SAC's keywords `expert_buffer_n_steps`, `expert_fraction`,
    `use_pid_policy`, `use_train_frac`, `augment_obs_with_expert_action`,
    `augment_obs_with_expert_state`, `store_policy_action`,
    `normalize_obs_running` and `target_entropy_initial_per_dim` with
    `target_entropy_ramp_frac`: pass `ExpertPrefill`, `ExpertWarmup`,
    `ExpertGains`, `TrainingProgressInput`, `ExpertActionInput`,
    `ExpertStateInput.for_expert(expert)`, `StorePolicyAction`,
    `normalize_observations=True` and `target_entropy_per_dim=linear(...)`.
    `jsrl_curriculum` and `skip_critic_pretrain` had no effect. SAC with an
    expert no longer adds `ExpertWarmup(fraction=0.7)` and
    `ExpertPrefill(n_steps=20_000)` on its own: pass them to keep them;
  - each declared agent's `<A>Config` view and `agent.agent_config`, and
    the `agent_config` argument of their `make_train`: read the agent's
    fields. DreamerV3 and TD-MPC2 keep their configs;
  - the six-argument action pipeline TD3 adapted (a pipeline takes the
    step's `ActingState` second), `LoggingConfig.horizon`,
    `PIDTermsWrapper` (pass `PIDTermsInput`) and `ajax.deprecation`.

## 0.4.0

The first release since 0.3.1 (April 2025), which held SAC alone. Ajax has
since been reworked; the [documentation](https://yannberthelot.github.io/Ajax/)
describes the result. What a user of 0.3.1 meets:

- **Requirements**: Python 3.12 or newer; JAX 0.10 and flax 0.12.8 or newer,
  with no upper bounds; gymnax 1.0.1 from PyPI instead of a fork. Ajax
  declares only the packages it imports, so gymnasium, mujoco, mujoco-mjx,
  pandas, matplotlib, pydantic and scipy are no longer installed with it.
  pip installs Ajax from PyPI or from its repository.
- **Distribution name**: Ajax is on PyPI as `ajax-rl` (`pip install
  ajax-rl`); the import is unchanged, `import ajax`. A project that declares
  `ajax` from git or a path renames it `ajax-rl`.
- **Breaking**: Brax and MuJoCo Playground are no longer installed with
  Ajax. A project that uses their environments asks for `ajax-rl[playground]`
  (which brings Brax) or `ajax-rl[brax]`; without them, building one of their
  environments raises an error that names the extra.
- **Extras**: `ajax-rl[cuda]` (JAX with CUDA, Linux), `ajax-rl[brax]`,
  `ajax-rl[playground]`, `ajax-rl[compare]`, `ajax-rl[reproduction]` and
  `ajax-rl[wandb]`.
- **Agents**: sixteen, each from a published paper: SAC, ASAC, REDQ, TD3,
  AVG, DQN, PQN, PPO, APO, UDRL, APG, DreamerV3, TDMPC2, TDMPC2MultiTask,
  IQL and DAgger, on one training loop, with several seeds in one compiled
  program. Each starts from its reference code's initialisation and
  optimiser settings where its algorithm page says so. TD3 makes the update
  of sfujim/TD3, its critics reading actions in the environment's units, as
  REDQ's do.
- **Extensions**: research features passed as `extensions=(...)`; an agent
  refuses, when built, one it cannot run.
- **Learning from data**: `train_offline(dataset, n_updates)` trains a replay
  agent (SAC, TD3, REDQ, ASAC, DQN, IQL) on a transition dataset before it
  acts, then `train` fine-tunes it online. On it run TD3+BC
  (`ImitationLoss(None, target="replay", alpha=2.5)`, the paper's actor
  loss), ReBRAC (with `TargetBC`), CQL and Cal-QL (`ConservativeQ`, `CalQL`,
  for a policy with a density) and IQL. GAIL (`AdversarialReward` on PPO)
  and DAgger imitate with no reward, and the expert-guidance extensions
  learn from an existing controller.
- **New modules**: `ajax.compare` (AdaStop and confidence sequences),
  transition datasets (`ajax.buffers.dataset`), checkpoints
  (`ajax.checkpoint`), recurrent memory, and the reference comparisons
  under `benchmarks/reference`.
- **Development**: dependency floors without caps, tested weekly at the
  newest and the oldest versions allowed; `uv.lock` refreshed monthly.
  Conformance checks (`tests/conformance`) compare one update of an agent
  with its original implementation's: PQN, TD3, TD3+BC, REDQ and AVG so
  far. The tests come in
  two tiers (CONTRIBUTING.md, Testing): the slow tier, every test that
  trains, also runs daily on main, on a pull request labelled
  `run-slow-tier` and before each release; tags come only from the Release
  workflow, once the slow tier passed on main's head.

### Default changes

For projects that pin an Ajax commit: the merges since 2026-10-17 that move
default runs. Each pull request says how.

| Agent | What changed | Pull requests |
| --- | --- | --- |
| SAC, TD3, REDQ, ASAC, DQN, IQL, DAgger | the replay also draws each environment's newest row | #210 |
| SAC | Xavier-uniform layers, as softlearning; Adam eps 1e-8 | #193, #197 |
| ASAC | torch's layer init; temperature fixed at 0.2; learning rates 1e-4 and 5e-4, gradient clip 10; Adam eps 1e-8 | #193, #196, #197 |
| REDQ | Xavier-uniform layers; Adam eps 1e-8; critics read actions in the environment's units | #193, #197, #227 |
| TD3 | the 2019 code's settings (256-256, learning rate 3e-4, batch 256, 25,000 warm-up steps); torch's layer init; Adam eps 1e-8; summed critic losses, first actor step at the `policy_delay`-th update, critics in the environment's units | #193, #196, #197, #220, #224 |
| TD3+BC, ReBRAC | `ImitationLoss(alpha=...)` is the paper's actor loss, `λ` times the agent's own plus the cloning term, actions compared in the environment's units | #225 |
| AVG | orthogonal layers; Adam eps 1e-8 | #193, #197 |
| DQN | torch's layer init; centered RMSProp with a Huber loss, as Mnih et al. | #193, #197 |
| PQN | flax's `lecun_normal` layers; RAdam after a gradient clip of 10 | #193, #197 |
| PPO | flat minibatches, GAE once per rollout; ppo2's orthogonal layers; Adam eps 1e-5, one gradient clip over both networks, `vf_coef` 0.5 | #146, #159, #183 |
| PPO with memory | PureJaxRL's layer init; `num_minibatches` sets the sequence length | #170, #188 |
| PPO, APO, UDRL, discrete actions | the logits head starts at orthogonal(0.01) | #147 |
| APO | its official code's actor head, 64-64 tanh layers, joint optimiser step and entropy bonus 0.01 | #192 |
| APG | Adam eps 1e-8; `APG.contextual_controller` does not clip its gradient | #175 |
| twin and ensemble critics, with `max_grad_norm` | each critic clipped on its own | #196 |
