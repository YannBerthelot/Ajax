"""Upside-Down RL (Schmidhuber, 2019; Srivastava et al., 2019): RL as
supervised learning of a command-conditioned policy pi(a | s, c), the
command c = (d_r, d_h) a desired return and horizon.

Srivastava et al.'s Algorithm 1, as their LunarLander notebook runs it
(UpsideDownAgent), on the own-iteration family's loop (OwnIterationAgent),
each line a method or function below::

    the warm-up's n_warm_up_episodes episodes act at random
                                                    UDRL.make_acting_pipeline
    every n_episodes_per_iter episodes after them, a training phase:   UDRL.iterate
        n_updates_per_iter steps of the actor down -log pi(a | s, c)      train_phase
            on batch_size trailing segments of the replay: an episode, then
            a step in it, c the reward and steps from it to the end
                                       (best_episodes.sample_trailing_segments)
        M, S, H <- the best command_topk episodes' mean return, its
            spread and the floor of their mean length             refresh_commands
    an episode starts from d_r ~ U[M, M + S), d_h = H, and its command
    counts down: c <- (d_r - r, max(d_h - 1, 1))
                                             UDRL.next_commands, update_command
    the replay keeps the best replay_size episodes by return
                                                    (best_episodes.add_step)

Commands, statistics and training targets are undiscounted, as in the
paper; gamma discounts only the logged Train/mean_rtg. The actor reads the
command scaled (scale_command); the replay keeps it raw. No critic is
trained.

The network is the notebook's (ProductNetwork): the command enters through
a fast-weight layer (command_layer, Sec. 3 and App. C), the first hidden
layer of an MLP and the output layer after a CNN (ajax.networks.context).
Continuous actions follow App. C.1: a Normal per action, its mean through
tanh, its log standard deviation through a sigmoid onto [-6, 2], its
samples clipped to [-1, 1] (not squashed).

Deviations from the authors' code, which steps one env episode by episode:

- The shared loop steps n_envs envs n_steps at a time (a tick), and a
  training phase waits for the tick's end. With one env and n_steps=1 the
  phases fall where the authors' do; otherwise up to n_steps - 1 steps per
  env act with the earlier weights and command, and with several envs the
  episodes running at a phase straddle it. Every example is relabelled in
  hindsight, so the data stays exact.
- The notebook acts only on discrete actions. Here the warm-up's
  continuous actions are uniform in [-1, 1]; the paper's "Std. dev. for
  warmup" (Table 4) is not explained.

What UDRL shares with other agents (its declarations, settings hooks,
collector, evaluation, state and metrics) is in wiring.py;
docs/algorithms/udrl.md gives each default's source.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Optional

import distrax
import jax
import jax.numpy as jnp
from flax.core import FrozenDict

from ajax.agents.families import TrainContext

# Public names of UDRL, which users import from this module.
from ajax.agents.UDRL.wiring import SAMPLING as SAMPLING
from ajax.agents.UDRL.wiring import UDRL_HIDDEN_INIT as UDRL_HIDDEN_INIT
from ajax.agents.UDRL.wiring import (
    WARM_UP_COMMAND,
    UDRLAuxiliaries,
    UDRLState,
    UDRLWiring,
    extensions_actor_term,
)
from ajax.agents.update_steps import apply_post_update
from ajax.buffers.best_episodes import (
    BestEpisodes,
    add_step,
    best_episode_statistics,
    init_best_episodes,
    sample_trailing_segments,
)
from ajax.controller import (
    feature_width,
    find_expert_action_in_choice_space,
    policy_action_dim,
)
from ajax.environments.interaction import (
    ActionPipelineResult,
    executed_action,
    get_pi,
)
from ajax.evaluate import infer_episode_steps
from ajax.random_keys import derive_key
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture


@dataclass(kw_only=True, eq=False, repr=False)
class UDRL(UDRLWiring):
    """Upside-Down RL (Srivastava et al., 2019): command-conditioned
    supervised policy learning on a replay of the best episodes (the
    module's program). The defaults are the paper's LunarLander-v2 values,
    as the authors' notebook sets them (sources in docs/algorithms/udrl.md).

    With an image (cnn_image_shape), the (d_r, d_h) command joins the CNN's
    embedding after the convolutions, beside cnn_extra_obs_dim features. With
    an expert_policy, a residual policy or gain mode acts through it, and
    each evaluation logs its return.

    Args:
        actor_architecture: The hidden layers, the first of them the
            command's.
        command_layer: How the actor reads its command: "bilinear" or
            "gated", a fast-weight ContextLayer; "concat" joins it to the
            observation, which the paper found unreliable (Sec. 3).
        gamma: Discounts only the Train/mean_rtg diagnostic: commands,
            statistics and training targets are undiscounted, as in the
            paper.
        n_steps: The steps each env takes per tick of the shared loop; a
            training phase waits for the tick's end (the module's
            deviations).
        n_updates_per_iter: Each training phase's gradient steps.
        n_warm_up_episodes: The episodes of random actions before the first
            training phase.
        n_episodes_per_iter: The episodes between two training phases.
        replay_size: The best episodes the replay keeps, by return.
        command_topk: The best episodes the exploratory commands are read
            from (the paper's last_few).
        command_scale_r: The scale of d_r the actor reads; the replay and
            the command's decay stay in raw units.
        command_scale_h: The scale of d_h the actor reads.
        command_return_max: The most return the actor is ever commanded, in
            training, exploration and evaluation alike: the environment's
            maximum return (Sec. 2.2.2 names an estimate of it). None, no
            clip.
    """

    actor_learning_rate: float = 8.709635899560805e-4
    actor_architecture: Architecture = ("64", "relu", "128", "relu", "128", "relu")
    command_layer: str = "bilinear"
    gamma: float = 1.0
    n_steps: int = 16
    batch_size: int = 768
    n_updates_per_iter: int = 150
    n_warm_up_episodes: int = 50
    n_episodes_per_iter: int = 20
    replay_size: int = 600
    command_topk: int = 100
    command_scale_r: float = 0.015
    command_scale_h: float = 0.03
    command_return_max: Optional[float] = None

    def init(self, key: jax.Array, context: TrainContext) -> UDRLState:
        """The actor (its input the observation and the command), the
        collector, whose observations carry the warm-up's command, and the
        empty replay of episodes, each as long as the environment's time
        limit."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        env_args = context.env_args
        continuous = env_args.continuous
        actor_state, critic_state = context.make_actor_critic(
            init_key,
            continuous=continuous,
            action_value=False,
            squash=False,
            num_critics=1,
            extra_obs_dim=2,  # the (d_r, d_h) command is appended to obs
        )
        # Under normalize_observations the collector's statistics cover the
        # env's columns: the command appended to them stays raw, then scaled.
        collector_state = context.make_collector(collector_key)
        observation_width = collector_state.last_obs.shape[-1]
        initial_command = jnp.tile(
            jnp.array(WARM_UP_COMMAND, jnp.float32), (env_args.n_envs, 1)
        )
        last_obs = jnp.concatenate([collector_state.last_obs, initial_command], -1)
        collector_state = collector_state.replace(last_obs=last_obs)
        # The replay stores actions with a trailing axis: action_dim for
        # continuous actions (gain mode's gains), 1 for a discrete index.
        if continuous:
            action_dim, action_dtype = policy_action_dim(env_args), jnp.float32
        else:
            action_dim, action_dtype = 1, jnp.int32
        replay = init_best_episodes(
            capacity=self.replay_size,
            n_envs=env_args.n_envs,
            max_length=infer_episode_steps(env_args.env, env_args.env_params),
            observation_width=observation_width,
            action_width=action_dim,
            action_dtype=action_dtype,
        )
        return UDRLState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            collector_state=collector_state,
            n_updates=0,
            command_target_return=jnp.asarray(WARM_UP_COMMAND[0], jnp.float32),
            command_target_return_std=jnp.asarray(0.0, jnp.float32),
            command_target_horizon=jnp.asarray(WARM_UP_COMMAND[1], jnp.float32),
            replay=replay,
            training_phases=jnp.asarray(0, jnp.int32),
            actor_loss=jnp.asarray(jnp.nan, jnp.float32),
        )

    def make_acting_pipeline(
        self, context: TrainContext, keeps_choice: bool = False
    ) -> Any:
        """UDRL's action pipeline (interaction.ActionPipelineResult's): a
        sample of the actor on the observation with its command scaled,
        executed through the run's residual transform where it has one. With
        keeps_choice (an action extension in the stack), it gives the action
        stage the choice that executes the expert's action, in the
        replay's layout: the expert's own, or a residual of 0."""
        transform = next(iter(context.env_args.transforms), None)
        scale_r, scale_h = self.command_scale_r, self.command_scale_h
        return_max = self.command_return_max

        def pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
            del rng, mix_key
            # Scaled before the actor's forward pass (paper, appendix); the
            # replay keeps the raw command.
            obs_for_actor = scale_command(acting.obs, scale_r, scale_h, return_max)
            actor = agent_state.actor_state
            pi, _ = get_pi(
                actor_state=actor, actor_params=actor.params, obs=obs_for_actor
            )
            action, log_probs = pi.sample_and_log_prob(seed=action_key)
            if not isinstance(pi, distrax.Categorical):
                # The Normal's samples within the action box (App. C.1).
                action = jnp.clip(action, -1.0, 1.0)
            # The warm-up's episodes act at random (Algorithm 1, line 1; the
            # notebook's random_sample): a uniform action, or index.
            random_key = derive_key(action_key, "udrl_warm_up_action")
            if isinstance(pi, distrax.Categorical):
                n_actions = pi.logits.shape[-1]
                random_action = jax.random.randint(
                    random_key, action.shape, 0, n_actions
                )
            else:
                random_action = jax.random.uniform(
                    random_key, action.shape, minval=-1.0, maxval=1.0
                )
            action = jnp.where(uniform, random_action.astype(action.dtype), action)
            for_expert = None
            if keeps_choice:
                for_expert = find_expert_action_in_choice_space(
                    transform, True, acting.expert_action, action
                )
                for_expert = for_expert.reshape(action.shape).astype(action.dtype)
            return ActionPipelineResult(
                env_action=executed_action(transform, action, acting, raw_obs),
                policy_action=action,
                log_probs=log_probs,
                policy_action_for_expert=for_expert,
            )

        return pipeline

    def next_commands(
        self,
        agent_state: UDRLState,
        command: jax.Array,
        reward: jax.Array,
        done: jax.Array,
        key: jax.Array,
    ) -> jax.Array:
        """Each env's (d_r, d_h) command for its next step: its command
        counted down by the step (update_command), or, where its episode
        just ended, a fresh exploratory one (Sec. 2.2.4): d_r ~ U(R_target,
        R_target + R_std), d_h = H_target, a draw per env."""
        n_envs = command.shape[0]
        explore_noise = jax.random.uniform(key, shape=(n_envs,), minval=0.0, maxval=1.0)
        initial_return = (
            agent_state.command_target_return
            + explore_noise * agent_state.command_target_return_std
        )
        initial_horizon = jnp.broadcast_to(
            agent_state.command_target_horizon, (n_envs,)
        )
        desired_return, desired_horizon = update_command(
            command[:, 0], command[:, 1], reward, done, initial_return, initial_horizon
        )
        return jnp.stack([desired_return, desired_horizon], axis=-1)

    def iterate(
        self, agent_state: UDRLState, context: TrainContext
    ) -> tuple[UDRLState, UDRLAuxiliaries]:
        """A tick: n_steps per env, written into the replay; then the
        training phases now due, after which the commands are read from the
        replay's best episodes."""
        assert agent_state.replay is not None
        warming_up = agent_state.replay.n_ended < self.n_warm_up_episodes
        agent_state, rollout = jax.lax.scan(
            lambda agent_state, _: self.collect_step(agent_state, context, warming_up),
            agent_state,
            xs=None,
            length=self.n_steps,
        )
        dones = jnp.logical_or(
            rollout.terminated.astype(bool), rollout.truncated.astype(bool)
        ).astype(jnp.float32)
        assert agent_state.replay is not None
        replay = write_rollout(agent_state.replay, rollout, dones)
        due = count_due_phases(
            replay.n_ended, self.n_warm_up_episodes, self.n_episodes_per_iter
        )
        pending = due - agent_state.training_phases
        # The replay is read, not carried, by the phases' loop.
        agent_state, update_metrics = self.train_phases(
            agent_state.replace(replay=None), replay, pending, context
        )
        # Between phases the last phase's metrics are logged (the slot the
        # loop gives the state, update_metrics), NaN before the first.
        if agent_state.last_update_metrics is not None:
            update_metrics = jax.tree.map(
                lambda new, old: jnp.where(pending > 0, new, old),
                update_metrics,
                agent_state.last_update_metrics,
            )
            agent_state = agent_state.replace(last_update_metrics=update_metrics)
        agent_state = self.refresh_commands(
            agent_state.replace(replay=replay), pending > 0
        )
        # The realised return-to-go and horizon over the tick, logged only.
        returns_to_go, horizons = compute_returns_to_go_horizons(
            rollout.reward, dones, gamma=self.gamma
        )
        aux = UDRLAuxiliaries(
            actor_loss=jnp.asarray(agent_state.actor_loss),
            mean_rtg=returns_to_go.mean(),
            mean_horizon=horizons.mean(),
            episodic_return=agent_state.collector_state.episodic_mean_return,
            n_completed_episodes=dones.sum(),
            timestep=agent_state.collector_state.timestep,
            extensions=update_metrics,
        )
        return agent_state, aux

    def train_phases(
        self,
        agent_state: UDRLState,
        replay: BestEpisodes,
        pending: jax.Array,
        context: TrainContext,
    ) -> tuple[UDRLState, dict]:
        """pending training phases, one after another; the extensions' metrics
        of the last, NaN when none ran."""

        def run_phase(carry: tuple) -> tuple:
            agent_state, remaining, _ = carry
            agent_state, metrics = self.train_phase(agent_state, replay, context)
            return agent_state, remaining - 1, metrics

        shapes = jax.eval_shape(
            lambda state: self.train_phase(state, replay, context)[1], agent_state
        )
        no_metrics = jax.tree.map(lambda leaf: jnp.full(leaf.shape, jnp.nan), shapes)
        agent_state, _, metrics = jax.lax.while_loop(
            lambda carry: carry[1] > 0,
            run_phase,
            (agent_state, pending, no_metrics),
        )
        return agent_state, metrics

    def train_phase(
        self, agent_state: UDRLState, replay: BestEpisodes, context: TrainContext
    ) -> tuple[UDRLState, dict]:
        """n_updates_per_iter fits of the actor, each on batch_size trailing
        segments of the replay (Algorithm 1, line 4; Sec. 2.2.3), then the
        extensions' post_update; the extensions' metrics averaged."""
        # A second key for the extensions, after the agent's own, which it
        # leaves as it was.
        fit_key, extensions_key, agent_state = agent_state.get_keys_and_new_state(2)
        env_width = replay.observations.shape[-1] - feature_width(context.env_args)

        def fit_batch(
            agent_state: UDRLState, keys: tuple[jax.Array, jax.Array]
        ) -> tuple[UDRLState, tuple[jax.Array, dict]]:
            sample_key, extension_key = keys
            observations, actions, returns_to_go, steps_to_go = (
                sample_trailing_segments(replay, sample_key, self.batch_size)
            )
            # Each step's realised command, scaled as the actor reads it.
            command = jnp.stack([returns_to_go, steps_to_go], axis=-1)
            observations = jnp.concatenate([observations, command], axis=-1)
            observations = scale_command(
                observations,
                self.command_scale_r,
                self.command_scale_h,
                self.command_return_max,
            )
            actor = agent_state.actor_state

            def compute_loss(params: FrozenDict) -> tuple[jax.Array, dict]:
                loss = compute_actor_loss(params, actor, observations, actions)
                extra, metrics = extensions_actor_term(
                    agent_state,
                    params,
                    actor,
                    observations,
                    actions,
                    env_width,
                    extension_key,
                    context,
                )
                return loss + extra, metrics

            (loss, metrics), grads = jax.value_and_grad(compute_loss, has_aux=True)(
                actor.params
            )
            actor = actor.apply_gradients(grads=grads)
            return agent_state.replace(actor_state=actor), (loss, metrics)

        n_updates = self.n_updates_per_iter
        keys = (
            jax.random.split(fit_key, n_updates),
            jax.random.split(extensions_key, n_updates),
        )
        agent_state, (losses, update_metrics) = jax.lax.scan(
            fit_batch, agent_state, keys
        )
        agent_state = apply_post_update(
            context.extensions,
            agent_state,
            agent_state.collector_state.timestep,
            context.total_timesteps,
        )
        agent_state = agent_state.replace(
            n_updates=agent_state.n_updates + 1,
            training_phases=agent_state.training_phases + 1,
            actor_loss=losses.mean(),
        )
        return agent_state, jax.tree.map(jnp.mean, update_metrics)

    def refresh_commands(self, agent_state: UDRLState, trained: jax.Array) -> UDRLState:
        """After training, the exploratory commands from the replay's best
        command_topk episodes (Sec. 2.2.4; the notebook's train_step): the
        targets M and S, their returns' mean and spread, and H, the floor of
        their mean length; every env starting an episode takes d_r drawn in
        [M, M + S) and d_h = H. Unchanged when no phase ran."""
        replay = agent_state.replay
        assert replay is not None
        mean, spread, length = best_episode_statistics(replay, self.command_topk)
        target_return = jnp.where(trained, mean, agent_state.command_target_return)
        target_spread = jnp.where(
            trained, spread, agent_state.command_target_return_std
        )
        target_horizon = jnp.where(
            trained, jnp.floor(length), agent_state.command_target_horizon
        )
        collector = agent_state.collector_state
        starting = trained & (replay.length[replay.writing_slot] == 0)
        draw = jax.random.uniform(
            derive_key(collector.rng, "udrl_fresh_command"), starting.shape
        )
        fresh = jnp.stack(
            [
                target_return + draw * target_spread,
                jnp.broadcast_to(target_horizon, draw.shape),
            ],
            axis=-1,
        )
        last_obs = collector.last_obs
        command = jnp.where(starting[:, None], fresh, last_obs[:, -2:])
        last_obs = jnp.concatenate([last_obs[:, :-2], command], axis=-1)
        return agent_state.replace(
            collector_state=collector.replace(last_obs=last_obs),
            command_target_return=target_return,
            command_target_return_std=target_spread,
            command_target_horizon=target_horizon,
        )

    def evaluation_command(self) -> EvalCommand:
        return EvalCommand(
            self.command_scale_r, self.command_scale_h, self.command_return_max
        )


@dataclasses.dataclass(frozen=True)
class EvalCommand:
    """The command UDRL is evaluated with (ajax.evaluate.evaluate's
    command): each episode starts from the current target return and
    horizon, without the exploration noise collection adds, then decays as
    in collection (update_command; past an episode's end the evaluation
    counts nothing), the actor reading it scaled. Under reward
    normalisation the targets are in normalised units, as the rewards
    collection decays the command by: evaluate() hands update the rewards
    normalised with the training env's frozen statistics."""

    scale_r: float
    scale_h: float
    return_max: Optional[float] = None

    def initial(self, agent_state: UDRLState, n_envs: int) -> jax.Array:
        target = (agent_state.command_target_return, agent_state.command_target_horizon)
        return jnp.tile(jnp.stack(target), (n_envs, 1))

    def update(
        self, command: jax.Array, reward: jax.Array, done: jax.Array
    ) -> jax.Array:
        desired_return, desired_horizon = command[:, 0], command[:, 1]
        desired_return, desired_horizon = update_command(
            desired_return,
            desired_horizon,
            reward,
            done.astype(jnp.float32),
            desired_return,
            desired_horizon,
        )
        return jnp.stack([desired_return, desired_horizon], axis=-1)

    def actor_input(self, obs: jax.Array, command: jax.Array) -> jax.Array:
        obs = jnp.concatenate([obs, command.astype(obs.dtype)], axis=-1)
        return scale_command(obs, self.scale_r, self.scale_h, self.return_max)


# -- UDRL's equations, in the order an iteration calls them -------------------
def write_rollout(
    replay: BestEpisodes, rollout: Transition, dones: jax.Array
) -> BestEpisodes:
    """The tick's steps into the replay, in order: each env's observation
    without its command, the choice the actor fits (the transition's
    executed_action), the reward, and the episode's end."""

    def write(replay: BestEpisodes, step: tuple) -> tuple[BestEpisodes, None]:
        observations, actions, rewards, ended = step
        if actions.ndim == 1:  # a discrete action's index
            actions = actions[:, None]
        replay = add_step(
            replay, observations[:, :-2], actions, rewards[:, 0], ended[:, 0]
        )
        return replay, None

    steps = (rollout.obs, rollout.executed_action, rollout.reward, dones)
    replay, _ = jax.lax.scan(write, replay, steps)
    return replay


def count_due_phases(
    n_ended: jax.Array, n_warm_up_episodes: int, n_episodes_per_iter: int
) -> jax.Array:
    """The training phases due once n_ended episodes have ended: the first
    when the warm-up's episodes (at least one) have, then one per
    n_episodes_per_iter more (Algorithm 1)."""
    first = max(n_warm_up_episodes, 1)
    # Counted from the episode that started training: with no warm-up that
    # is the first episode, not episode 0.
    after = (n_ended - first) // n_episodes_per_iter + 1
    return jnp.where(n_ended >= first, after, 0)


def scale_command(
    obs: jax.Array,
    scale_r: float,
    scale_h: float,
    return_max: Optional[float] = None,
) -> jax.Array:
    """The observation with its last two columns, the (d_r, d_h) command, as
    the actor reads them: d_r at most return_max, d_h at least 1, then
    scaled (the notebook's ScaledIntent; Sec. 3)."""
    desired_return, desired_horizon = obs[..., -2], obs[..., -1]
    if return_max is not None:
        desired_return = jnp.minimum(desired_return, return_max)
    desired_horizon = jnp.maximum(desired_horizon, 1.0)
    command = jnp.stack([desired_return * scale_r, desired_horizon * scale_h], -1)
    return jnp.concatenate([obs[..., :-2], command.astype(obs.dtype)], axis=-1)


def update_command(
    prev_d_r: jax.Array,
    prev_d_h: jax.Array,
    reward: jax.Array,
    done: jax.Array,
    return_init: jax.Array,
    horizon_init: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """One step of the (desired_return, desired_horizon) command.

    Within an episode d_r decreases by the realised reward and d_h by 1,
    floored at 1 so an episode running past its desired horizon is not
    conditioned on 0 or less; at an episode's end (done 1) both restart from
    their initial values.
    """
    decayed_d_r = prev_d_r - reward
    decayed_d_h = jnp.maximum(prev_d_h - 1.0, 1.0)
    new_d_r = jnp.where(done > 0.0, return_init, decayed_d_r)
    new_d_h = jnp.where(done > 0.0, horizon_init, decayed_d_h)
    return new_d_r, new_d_h


def compute_actor_loss(
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    obs_with_realised_command: jax.Array,
    actions: jax.Array,
) -> jax.Array:
    """-log pi(a | s, c), on the realised command: the negative
    log-likelihood of the action under a categorical policy, or under the
    independent Normals of a continuous one (App. C.1)."""
    pi, _ = get_pi(
        actor_state=actor_state,
        actor_params=actor_params,
        obs=obs_with_realised_command,
    )
    if isinstance(pi, distrax.Categorical):
        # gymnax discrete actions arrive as (B,); other paths may carry a
        # trailing length-1 dim. Strip only that case so log_prob always
        # sees integer indices of shape (B,).
        if actions.ndim > 1 and actions.shape[-1] == 1:
            actions = actions.squeeze(-1)
        return -pi.log_prob(actions).mean()
    return -pi.log_prob(actions).sum(-1).mean()


def compute_returns_to_go_horizons(
    rewards: jax.Array,
    dones: jax.Array,
    gamma: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Each step's return-to-go and steps until done over a rollout.

    rewards, dones: time along the first axis (T, ...); dones[t] is 1 where
    the episode ended at step t. The reverse scan restarts at each end, so
    within each piece of an episode the return-to-go covers the rewards
    from t to the ending step, included.
    """

    def step_back(
        following: tuple[jax.Array, jax.Array], step: tuple[jax.Array, jax.Array]
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        next_return, next_horizon = following
        reward, done = step
        not_done = 1.0 - done
        return_to_go = reward + gamma * next_return * not_done
        horizon = 1.0 + next_horizon * not_done
        return (return_to_go, horizon), (return_to_go, horizon)

    last = (jnp.zeros_like(rewards[0]), jnp.zeros_like(rewards[0]))
    _, (returns_to_go, horizons) = jax.lax.scan(
        step_back, last, (rewards[::-1], dones[::-1])
    )
    return returns_to_go[::-1], horizons[::-1]
