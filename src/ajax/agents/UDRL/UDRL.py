"""Upside-Down RL (Schmidhuber, 2019; Srivastava et al., 2019): RL as
supervised learning of a command-conditioned policy pi(a | s, c), the
command c = (d_r, d_h) a desired return and horizon.

Srivastava et al.'s Algorithm 1, as their LunarLander notebook runs it
(UpsideDownAgent), on the own-iteration family's loop (OwnIterationAgent),
each line a method or function below::

    the warm-up's n_warm_up_episodes episodes act at random       UDRL.collect_step
    every n_episodes_per_iter episodes after them, a training phase:   UDRL.iterate
        n_updates_per_iter steps of the actor down -log pi(a | s, c)      train_phase
            on batch_size trailing segments of the replay: an episode, then
            a step in it, c the reward and steps from it to the end
                                       (best_episodes.sample_trailing_segments)
        M, S, H <- the best command_topk episodes' mean return, its
            spread and the floor of their mean length             refresh_commands
    an episode starts from d_r ~ U[M, M + S), d_h = H, and its command
    counts down: c <- (d_r - r, max(d_h - 1, 1))                   update_command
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
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, ClassVar, Optional, Union

import distrax
import jax
import jax.numpy as jnp
from flax import struct
from flax.core import FrozenDict

from ajax.agents.families import (
    ExpertGuided,
    GradientClipping,
    ImageObservations,
    NetworkHeads,
    ObservationNormalization,
    OwnIterationAgent,
    RewardNormalization,
    TrainContext,
)
from ajax.agents.loop import with_obs_norm
from ajax.agents.update_steps import apply_post_update
from ajax.buffers.best_episodes import (
    BestEpisodes,
    add_step,
    best_episode_statistics,
    init_best_episodes,
    sample_trailing_segments,
)
from ajax.controller import (
    ActingState,
    Controller,
    feature_width,
    find_expert_action_in_choice_space,
    make_run_controller,
    policy_action_dim,
)
from ajax.environments.interaction import (
    ActionPipelineResult,
    executed_action,
    expert_collect_kwargs,
    get_final_obs,
    get_pi,
    get_raw_final_obs,
    get_raw_obs,
    step,
    step_features,
    update_episodic_return,
)
from ajax.environments.obs_norm import update_obs_norm
from ajax.environments.utils import agent_action_to_env, env_keys, raw_obs_columns
from ajax.evaluate import evaluate, infer_episode_steps
from ajax.log import eval_norm_info
from ajax.networks.utils import TORCH_LINEAR
from ajax.policy import PolicyParts, evaluation_policy
from ajax.random_keys import derive_key, split_carry_first
from ajax.state import BaseAgentState, LoadedTrainState, Transition
from ajax.types import Architecture
from ajax.wrappers import RAW_REWARD_KEY

#: The notebook's initialisation (ProductNetwork.init_params): the hidden
#: layers after the command's orthogonal with ReLU's gain, sqrt 2, every bias
#: 0; the command's layer orthogonal with gain 1 (ajax.networks.context); the
#: output layer left at torch's default, which init_params does not reach.
UDRL_HIDDEN_INIT = "orthogonal(np.sqrt(2))"

#: UDRL's evaluation draws its discrete actions (Algorithm 2, which the
#: paper evaluates with, samples; the notebook's _eval acts "on_policy"),
#: and takes a continuous action's mean (Sec. 2.2.6).
SAMPLING = Controller(samples_discrete_actions=True)

#: The command the collector starts from, which only the warm-up's episodes,
#: acting at random, carry: the notebook's warmup_desired_return and
#: warmup_step_limit (its Config).
WARM_UP_COMMAND = (0.0, 100.0)


@dataclass(kw_only=True, eq=False, repr=False)
class UDRL(
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ImageObservations,
    NetworkHeads,
    ExpertGuided,
    OwnIterationAgent,
):
    """Upside-Down RL (Srivastava et al., 2019): command-conditioned
    supervised policy learning on a replay of the best episodes (the
    module's program).

    With an image (cnn_image_shape), the (d_r, d_h) command joins the CNN's
    embedding after the convolutions, beside cnn_extra_obs_dim features. With
    an expert_policy, a residual policy or gain mode acts through it, and
    each evaluation logs its return.
    """

    #: Srivastava et al.'s LunarLander-v2 values (Table 4), as the notebook's
    #: Config sets them: 64 units in the command's layer, then 128 and 128.
    actor_learning_rate: float = 8.709635899560805e-4
    actor_architecture: Architecture = ("64", "relu", "128", "relu", "128", "relu")
    #: How the actor reads its command (fast_net_option, Table 3): "bilinear"
    #: (LunarLander's and TakeCover's) or "gated", a ContextLayer; "concat"
    #: joins it to the observation, which the paper found unreliable (Sec. 3).
    command_layer: str = "bilinear"
    #: Discounts only the Train/mean_rtg diagnostic: commands, statistics and
    #: training targets are undiscounted, as in the paper.
    gamma: float = 1.0
    #: The steps each env takes per tick of the shared loop; a training phase
    #: waits for the tick's end (the module's deviations).
    n_steps: int = 16
    #: Each training phase's gradient steps and their batch (Srivastava et
    #: al., Table 4, LunarLander-v2).
    batch_size: int = 768
    n_updates_per_iter: int = 150
    #: The episodes of random actions before the first training phase, then
    #: the episodes between two phases (Algorithm 1; Table 4).
    n_warm_up_episodes: int = 50
    n_episodes_per_iter: int = 20
    #: The best episodes the replay keeps, by return (Sec. 2.2.1; Table 4).
    replay_size: int = 600
    #: The best episodes the exploratory commands are read from (last_few,
    #: Sec. 2.2.4; Table 4).
    command_topk: int = 100
    #: The scales of (d_r, d_h) the actor reads (return_scale and
    #: horizon_scale, Table 4, LunarLander-v2); the replay and the command's
    #: decay stay in raw units.
    command_scale_r: float = 0.015
    command_scale_h: float = 0.03
    #: The most return the actor is ever commanded: the notebook clips every
    #: command its behaviour function reads (ScaledIntent: in training,
    #: exploration and evaluation alike) at the environment's maximum return,
    #: 300 on LunarLander (Config.env_max_return; Sec. 2.2.2 names an
    #: estimate of it). None: no clip, the environment's maximum unknown.
    command_return_max: Optional[float] = None

    #: The numbers a sweep may vary in one program (ActorCritic.sweepable),
    #: each checked against separate runs by tests/agents/test_sweep_every_agent.py.
    sweepable: ClassVar[frozenset[str]] = frozenset(
        {"actor_learning_rate", "command_scale_h", "command_scale_r"}
    )
    #: The arguments 0.9.0 removed, each with what replaces it.
    removed_arguments: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "buffer_capacity": "the replay keeps whole episodes, replay_size of them",
            "command_return_boost": "the commands are the paper's, unscaled",
            "command_target_tau": "the commands are the paper's, new every phase",
            "command_return_init": "the warm-up's random episodes need no command",
            "command_horizon_init": "the warm-up's random episodes need no command",
        }
    )

    def check(self) -> None:
        if self.command_layer not in ("bilinear", "gated", "concat"):
            raise ValueError(
                "command_layer is 'bilinear', 'gated' or 'concat', got"
                f" {self.command_layer!r}."
            )

    def actor_critic_args(self) -> dict[str, Any]:
        # The critic built beside the actor is never trained. The output
        # layers start at torch's default, as the notebook's (UDRL_HIDDEN_INIT);
        # a continuous policy's mean goes through tanh (App. C.1).
        return {
            "critic_learning_rate": self.actor_learning_rate,
            "critic_architecture": self.actor_architecture,
            "encoder_kernel_init": UDRL_HIDDEN_INIT,
            "logits_kernel_init": TORCH_LINEAR,
            "mean_kernel_init": TORCH_LINEAR,
            "log_std_kernel_init": TORCH_LINEAR,
            "log_std_init": None,
            "tanh_mean": True,
        }

    def optimizer_settings(self) -> dict[str, Any]:
        # torch's Adam at its defaults but the learning rate (App. E).
        return {"eps": 1e-8}

    def network_settings(self) -> dict[str, Any]:
        """The command's layer (command_layer), unless joined to the
        observation or read by a PID policy, which has no layers. Joined on
        images, the command meets the CNN's features (CNNEncoder) and the
        actor's hidden layers come after it, so that it can move the action
        scores differently in different states: through a plain output layer
        alone it would move every state's scores alike."""
        # A continuous policy's log std through a sigmoid onto [-6, 2]
        # (App. C.1).
        settings: dict[str, Any] = {"log_std_sigmoid_range": (-6.0, 2.0)}
        architecture = self.actor_architecture
        if not isinstance(architecture, tuple):  # a PID policy: no hidden layers
            return settings
        if self.command_layer != "concat":
            settings["context_layer"] = self.command_layer
            return settings
        image = self.cnn_image_shape
        if image is not None and not isinstance(image, str):
            settings["head_architecture"] = architecture
        return settings

    def count_iteration_steps(self, context: TrainContext) -> tuple[int, str]:
        return context.env_args.n_envs * self.n_steps, "n_envs x n_steps"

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

    def collect_step(
        self,
        agent_state: UDRLState,
        context: TrainContext,
        warming_up: Union[bool, jax.Array] = False,
    ) -> tuple[UDRLState, Transition]:
        """One env step: the actor reads the observation and its command
        (the last two columns of last_obs) scaled, or acts at random while
        warming_up; the env steps, and the next observation carries the next
        command. With an expert, called
        first as every collector calls it (expert_collect_kwargs), the action
        is executed through the run's transform (residual RL, gain mode) and
        the tracked expert; the replay keeps the policy's own action, which
        the actor fits."""
        env_args, n_envs = context.env_args, context.env_args.n_envs
        mode = env_args.mode
        collector = agent_state.collector_state
        # An action extension (JSRL, EDGE) acts in the action stage, its gates
        # drawing on keys it derives from the collection's carry, as in
        # collect_experience.
        acts = any(
            "action" in extension.implemented_phases()
            for extension in context.extensions
        )
        collection_key, action_key, step_key = split_carry_first(collector.rng, 2)
        step_keys = env_keys(step_key, mode, n_envs)
        last_obs = collector.last_obs  # (n_envs, env's columns + 2)
        # The observation statistics take each observation once, when it is
        # collected and before the actor reads it (as collect_experience).
        if collector.obs_norm_info is not None:
            _, stats = update_obs_norm(
                last_obs[:, :-2], collector.obs_norm_info, raw_obs_columns(env_args.env)
            )
            collector = collector.replace(obs_norm_info=stats)
            agent_state = with_obs_norm(agent_state.replace(collector_state=collector))
        transform = next(iter(env_args.transforms), None)
        pipeline = expert_collect_kwargs(
            self.expert,
            self.make_acting_pipeline(context, keeps_choice=acts),
            False,
            n_envs,
            transform,
            extensions=context.extensions if acts else (),
            total_timesteps=context.total_timesteps,
        )["action_pipeline"]
        acting = ActingState(
            obs=last_obs,
            done=jnp.logical_or(collector.last_terminated, collector.last_truncated),
            timestep=jnp.asarray(collector.timestep),
            expert_state=collector.expert_state,
        )
        # The env's own observation, which only the expert reads.
        raw = None
        if self.expert is not None:
            raw = get_raw_obs(
                collector.env_state, env_args.env, mode, env_args.env_params
            )
        result = pipeline(
            agent_state, acting, raw, collection_key, warming_up, None, action_key
        )
        log_probs, env_action = result.log_probs, result.env_action
        # The replay keeps the choice the actor fits: the one executing the
        # expert's action where the stage handed it the step, unless the
        # run's replay chooser (StorePolicyAction) picks the policy's own.
        action = result.policy_action
        if result.stored_policy_action is not None:
            action = result.stored_policy_action
        for chooser in env_args.replay_action_choosers:
            action = chooser.choose_replay_action(action, result.policy_action)
        expert_state = collector.expert_state
        if result.new_expert_state is not None:
            expert_state = result.new_expert_state
        new_env_obs, new_env_state, reward, terminated, truncated, info = (
            jax.lax.stop_gradient(
                step(
                    step_keys,
                    collector.env_state,
                    agent_action_to_env(env_action, env_args.env, env_args.env_params),
                    env_args.env,
                    mode,
                    env_args.env_params,
                )
            )
        )
        done = jnp.logical_or(terminated.astype(bool), truncated.astype(bool))
        done = done.astype(jnp.float32)
        if env_args.observers:
            # The next observation's features (the reset one's where an
            # episode ended), from the expert's state after this step's call,
            # before the command joins them.
            final_obs = get_final_obs(info, new_env_obs).astype(new_env_obs.dtype)
            next_columns, _, observer_states = step_features(
                env_args,
                mode,
                self.expert,
                collector.observer_states,
                new_env_state,
                get_raw_final_obs(info, final_obs),
                expert_state,
                done > 0,
                env_action,
                reward,
                timestep=collector.timestep,
                horizon=collector.max_timesteps,
            )
            new_env_obs = jnp.concatenate([new_env_obs, next_columns], axis=-1)
            collector = collector.replace(observer_states=observer_states)
        # A fresh exploratory command per env at an episode's end
        # (Sec. 2.2.4): d_r ~ U(R_target, R_target + R_std), d_h = H_target.
        collection_key, explore_key = split_carry_first(collection_key, 1)
        explore_noise = jax.random.uniform(
            explore_key, shape=(n_envs,), minval=0.0, maxval=1.0
        )
        initial_return = (
            agent_state.command_target_return
            + explore_noise * agent_state.command_target_return_std
        )
        initial_horizon = jnp.broadcast_to(
            agent_state.command_target_horizon, (n_envs,)
        )
        # Envs that just ended restart from the drawn command; the others
        # decay theirs.
        desired_return, desired_horizon = update_command(
            last_obs[:, -2],
            last_obs[:, -1],
            reward,
            done,
            initial_return,
            initial_horizon,
        )
        new_command = jnp.stack([desired_return, desired_horizon], axis=-1)
        new_last_obs = jnp.concatenate([new_env_obs, new_command], axis=-1)
        transition = Transition(
            obs=last_obs,
            action=action,
            reward=reward[:, None],
            terminated=terminated[:, None],
            truncated=truncated[:, None],
            next_obs=new_last_obs,
            log_prob=log_probs,
        )
        # Episodes span ticks: their returns are summed across ticks,
        # in the env's own units (a reward normaliser keeps them in info), as
        # collect_experience does.
        paid = (
            info[RAW_REWARD_KEY].astype(jnp.float32)
            if RAW_REWARD_KEY in info
            else reward
        )
        episodic_return_state, episodic_mean_return = update_episodic_return(
            collector.episodic_return_state, paid, done > 0
        )
        collector = collector.replace(
            rng=collection_key,
            _env_state=new_env_state,
            last_obs=new_last_obs,
            timestep=collector.timestep + n_envs,
            last_terminated=terminated,
            last_truncated=truncated,
            episodic_return_state=episodic_return_state,
            episodic_mean_return=episodic_mean_return,
        )
        if expert_state is not None:
            collector = collector.replace(expert_state=expert_state)
        # Each env's step in its episode (JSRL's horizon), and the share of
        # envs the stage handed the expert, as collect_experience keeps them.
        if collector.step_in_episode is not None:
            steps = jnp.where(done > 0, 0, collector.step_in_episode + 1)
            collector = collector.replace(step_in_episode=steps)
        if result.is_expert_flag is not None:
            collector = collector.replace(
                last_expert_frac=jnp.mean(result.is_expert_flag)
            )
        agent_state = agent_state.replace(collector_state=collector)
        return agent_state, transition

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

    def update_metrics(self, context: TrainContext) -> Callable[[Any], Any]:
        """A training phase's metrics, the extensions', from a state."""

        def metrics(agent_state: UDRLState) -> dict:
            replay = agent_state.replay
            assert replay is not None
            phase = self.train_phase(agent_state.replace(replay=None), replay, context)
            return phase[1]

        return metrics

    def train_phase(
        self, agent_state: UDRLState, replay: BestEpisodes, context: TrainContext
    ) -> tuple[UDRLState, dict]:
        """n_updates_per_iter fits of the actor, each on batch_size trailing
        segments of the replay (Algorithm 1, line 4; Sec. 2.2.3), then the
        extensions' post_update; the extensions' metrics averaged."""
        extensions, total_timesteps = context.extensions, context.total_timesteps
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
                batch = {
                    "observations": observations,
                    "actions": actions,
                    "actor_params": params,
                    "actor_state": actor,
                }
                if extensions:
                    # For the extensions: the env's own observations at the
                    # batch's rows (the replay holds them raw, then their
                    # features), and the policy's mean action (None for a
                    # discrete policy).
                    pi, _ = get_pi(actor, params, observations)
                    discrete = isinstance(pi, distrax.Categorical)
                    batch["raw_observations"] = observations[..., :env_width]
                    batch["pi_mean"] = None if discrete else pi.mean()
                extra, metrics = extensions.compute_extensions_actor_loss(
                    agent_state,
                    batch,
                    agent_state.collector_state.timestep,
                    extension_key,
                    total_timesteps,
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
            extensions,
            agent_state,
            agent_state.collector_state.timestep,
            total_timesteps,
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

    def report(self, agent_state: UDRLState, aux: UDRLAuxiliaries) -> dict:
        """The tick's steps and the last training phase."""
        del agent_state
        metrics = {
            "timestep": aux.timestep,
            "Train/episodic mean reward": aux.episodic_return,
            "Train/actor_loss": aux.actor_loss,
            "Train/mean_rtg": aux.mean_rtg,
            "Train/mean_horizon": aux.mean_horizon,
            "Train/n_completed_episodes": aux.n_completed_episodes,
        }
        metrics.update(aux.extensions)
        return metrics

    def policy_parts(self) -> Callable[[Any], PolicyParts]:
        """As its evaluation acts (evaluate): commanded by EvalCommand, each
        reward counting the command down in the agent's units, through the
        run's transform and the expert."""
        env_args = self.env_args
        command = self.evaluation_command()

        def parts(agent_state: UDRLState) -> PolicyParts:
            return evaluation_policy(
                env_args,
                agent_state,
                expert_policy=self.expert,
                controller=make_run_controller(env_args, SAMPLING),
                command=command,
                norm_info=eval_norm_info(agent_state, env_args.mode),
            )

        return parts

    def evaluation_command(self) -> EvalCommand:
        return EvalCommand(
            self.command_scale_r, self.command_scale_h, self.command_return_max
        )

    def evaluation_metrics(
        self,
        agent_state: UDRLState,
        key: jax.Array,
        context: TrainContext,
        num_episode_test: int,
    ) -> dict:
        """The policy's return, entropy and length on num_episode_test
        episodes of the shared evaluation, commanded by EvalCommand (acting
        through the run's transform and the expert; discrete actions sampled,
        continuous ones the mean, Sec. 2.2.6, the notebook's _eval), and
        the return and horizon each episode is commanded with at its start;
        the expert's return on the same episodes, eval_expert_policy's when
        given (read in agent units, as the family evaluation reads it)."""
        env_args = context.env_args
        returns, entropy, _, _, length, expert_returns = evaluate(
            env_args.env,
            agent_state.actor_state,
            num_episode_test,
            key,
            env_args.env_params,
            norm_info=eval_norm_info(agent_state, env_args.mode),
            agent_state=agent_state,
            command=self.evaluation_command(),
            expert_policy=self.expert,
            eval_expert_policy=self._in_agent_units(self.eval_expert_policy),
            controller=make_run_controller(env_args, SAMPLING),
        )
        return {
            "Eval/episodic mean reward": returns,
            "Eval/episodic entropy": entropy,
            "Eval/mean episodic length": length,
            "Eval/episodic mean expert reward": expert_returns.mean(),
            "Eval/expert bias": jnp.mean(returns) - expert_returns.mean(),
            "Eval/commanded return": agent_state.command_target_return,
            "Eval/commanded horizon": agent_state.command_target_horizon,
        }

    # -- What extensions may rely on (ajax.extensions.capabilities) ----------
    name = "UDRL"
    action_space = "any"
    capabilities = frozenset(
        {
            "actor",
            "obs_networks",
            "off_policy",
            "policy_density",
            "replay",
            "reward_learning",
        }
    )
    # Its collector runs the action stage (action), acts through the run's
    # transform (transform_action, actuate), observes the features (observe)
    # and stores what the run's chooser picks (choose_replay_action) itself.
    supported_extension_phases = OwnIterationAgent.supported_extension_phases.union(
        {
            "actor_loss",
            "transform_action",
            "actuate",
            "observe",
            "action",
            "choose_replay_action",
        }
    )
    # Unannotated, as the whole contract, so the dataclass makes it no field.
    phase_batch_keys = {  # noqa: RUF012
        "actor_loss": frozenset(
            {"actor_state", "observations", "raw_observations", "pi_mean", "actions"}
        ),
    }
    # It learns from the best replay_size episodes it has run.
    replays_transitions = True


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
    without its command, the action taken, the reward, and the episode's
    end."""

    def write(replay: BestEpisodes, step: tuple) -> tuple[BestEpisodes, None]:
        observations, actions, rewards, ended = step
        if actions.ndim == 1:  # a discrete action's index
            actions = actions[:, None]
        replay = add_step(
            replay, observations[:, :-2], actions, rewards[:, 0], ended[:, 0]
        )
        return replay, None

    steps = (rollout.obs, rollout.action, rollout.reward, dones)
    replay, _ = jax.lax.scan(write, replay, steps)
    return replay


def count_due_phases(
    n_ended: jax.Array, n_warm_up_episodes: int, n_episodes_per_iter: int
) -> jax.Array:
    """The training phases due once n_ended episodes have ended: the first
    when the warm-up's episodes (at least one) have, then one per
    n_episodes_per_iter more (Algorithm 1)."""
    first = max(n_warm_up_episodes, 1)
    after = (n_ended - n_warm_up_episodes) // n_episodes_per_iter + 1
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


# -- State and logged metrics -------------------------------------------------
@struct.dataclass
class UDRLState(BaseAgentState):
    """UDRL's state adds the commands' targets, read from the replay's best
    episodes after each training phase (Sec. 2.2.4), the replay itself, the
    phases run so far and the last phase's mean loss.

    UDRL bootstraps only while the rollout command (d_r, d_h) stays near
    what the current policy achieves; an initial command too far from the
    policy's returns leaves the (s, c) -> a mapping untrained at c, so
    rollouts commanded by c act at random.
    """

    command_target_return: Union[float, jax.Array] = WARM_UP_COMMAND[0]
    command_target_return_std: Union[float, jax.Array] = 0.0
    command_target_horizon: Union[float, jax.Array] = WARM_UP_COMMAND[1]
    replay: Optional[BestEpisodes] = None
    training_phases: Union[int, jax.Array] = 0
    actor_loss: Union[float, jax.Array] = float("nan")


@struct.dataclass
class UDRLAuxiliaries:
    # The last training phase's mean loss, NaN before the first.
    actor_loss: jax.Array
    mean_rtg: jax.Array
    mean_horizon: jax.Array
    # The house training return (update_episodic_return): each env's
    # rolling mean of whole-episode returns, averaged over envs.
    episodic_return: Union[float, jax.Array]
    # Episodes that ended in the tick.
    n_completed_episodes: jax.Array
    # The env steps collected up to and including this iteration.
    timestep: Union[int, jax.Array]
    # The extensions' training metrics, averaged over the tick's last
    # training phase; NaN when none ran.
    extensions: dict
