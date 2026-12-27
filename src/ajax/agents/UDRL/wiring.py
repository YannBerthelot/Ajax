"""What UDRL needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, how its
settings reach the network and optimiser, its collector, evaluation and
report, and its state and metrics.

UDRL.py holds the algorithm and its hyperparameters; docs/algorithms/udrl.md
gives each default's source.
"""

from __future__ import annotations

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
    AdamEpsilon,
    ExpertGuided,
    GradientClipping,
    ImageObservations,
    NetworkHeads,
    ObservationNormalization,
    OwnIterationAgent,
    RewardNormalization,
    TorchLinearInit,
    TrainContext,
    refuse_counts_below,
)
from ajax.agents.loop import with_obs_norm
from ajax.buffers.best_episodes import BestEpisodes
from ajax.controller import ActingState, Controller, make_run_controller
from ajax.environments.interaction import (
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
from ajax.evaluate import evaluate
from ajax.log import eval_norm_info
from ajax.networks.utils import TORCH_LINEAR
from ajax.policy import PolicyParts, evaluation_policy
from ajax.random_keys import split_carry_first
from ajax.state import BaseAgentState, LoadedTrainState, Transition
from ajax.wrappers import RAW_REWARD_KEY

#: The notebook's initialisation: the hidden layers after the command's
#: orthogonal with ReLU's gain, sqrt 2, every bias 0; the command's layer
#: orthogonal with gain 1 (ajax.networks.context); the output layer left at
#: torch's default, which the notebook's init does not reach.
UDRL_HIDDEN_INIT = "orthogonal(np.sqrt(2))"

#: UDRL's evaluation draws its discrete actions (Algorithm 2, which the
#: paper evaluates with, samples, as the notebook does), and takes a
#: continuous action's mean (Sec. 2.2.6).
SAMPLING = Controller(samples_discrete_actions=True)

#: The command the collector starts from, which only the warm-up's episodes,
#: acting at random, carry: the notebook's warm-up return and step limit.
WARM_UP_COMMAND = (0.0, 100.0)


@dataclass(kw_only=True, eq=False, repr=False)
class UDRLWiring(
    AdamEpsilon,
    TorchLinearInit,
    GradientClipping,
    ObservationNormalization,
    RewardNormalization,
    ImageObservations,
    NetworkHeads,
    ExpertGuided,
    OwnIterationAgent,
):
    """UDRL's base: the families it belongs to, its declarations, its
    collector, evaluation and report."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "UDRL"
    action_space = "any"
    unsweepable: ClassVar[Mapping[str, str]] = MappingProxyType(
        {"gamma": "construction keeps it; a member's training never reads its own."}
    )
    #: The arguments 0.8.0 removed, each with what replaces it.
    removed_arguments: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "buffer_capacity": "the replay keeps whole episodes, replay_size of them",
            "command_return_boost": "the commands are the paper's, unscaled",
            "command_target_tau": "the commands are the paper's, new every phase",
            "command_return_init": "the warm-up's random episodes need no command",
            "command_horizon_init": "the warm-up's random episodes need no command",
        }
    )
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

    # -- How the options reach the network and optimiser ---------------------
    # These methods read UDRL's own fields (actor_architecture, ...).
    def actor_critic_args(self: Any) -> dict[str, Any]:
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

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # torch's Adam at its defaults but the learning rate.
        return {"eps": self.adam_eps}

    def network_settings(self: Any) -> dict[str, Any]:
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

    def count_iteration_steps(self: Any, context: TrainContext) -> tuple[int, str]:
        return context.env_args.n_envs * self.n_steps, "n_envs x n_steps"

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        refuse_counts_below(
            "UDRL",
            1,
            n_episodes_per_iter=self.n_episodes_per_iter,
            n_updates_per_iter=self.n_updates_per_iter,
            batch_size=self.batch_size,
            replay_size=self.replay_size,
            command_topk=self.command_topk,
        )
        refuse_counts_below("UDRL", 0, n_warm_up_episodes=self.n_warm_up_episodes)
        if self.command_layer not in ("bilinear", "gated", "concat"):
            raise ValueError(
                "command_layer is 'bilinear', 'gated' or 'concat', got"
                f" {self.command_layer!r}."
            )

    # -- Collection: the shared collector's work, for one step ---------------
    def collect_step(
        self: Any,
        agent_state: UDRLState,
        context: TrainContext,
        warming_up: Union[bool, jax.Array] = False,
    ) -> tuple[UDRLState, Transition]:
        """One env step, the own-iteration family's collect_experience: the
        acting pipeline (make_acting_pipeline) reads the observation and its
        command (the last two columns of last_obs), or acts at random while
        warming_up; the env steps, and the next observation carries the next
        command (next_commands). With an expert, called first as every
        collector calls it (expert_collect_kwargs), the action is executed
        through the run's transform (residual RL, gain mode) and the tracked
        expert; the replay keeps the policy's own action, which the actor
        fits."""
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
        normalizes_rewards = collector.swept_reward_normalization
        if normalizes_rewards is not None:  # a sweep member's (collect_experience)
            reward = jnp.where(normalizes_rewards, reward, info[RAW_REWARD_KEY])
        if env_args.observers:
            # The next observation's features (the reset one's where an
            # episode ended), from the expert's state after this step's call,
            # before the command joins them. They read the env's own reward,
            # as evaluation and a deployed policy do (collect_experience).
            own_reward = info.get(RAW_REWARD_KEY, reward).astype(reward.dtype)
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
                own_reward,
                timestep=collector.timestep,
                horizon=collector.max_timesteps,
            )
            new_env_obs = jnp.concatenate([new_env_obs, next_columns], axis=-1)
            collector = collector.replace(observer_states=observer_states)
        # The command each env reads next: its own decayed, or a fresh one
        # where its episode just ended.
        collection_key, explore_key = split_carry_first(collection_key, 1)
        new_command = self.next_commands(
            agent_state, last_obs[:, -2:], reward, done, explore_key
        )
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

    # -- What the loop, the logs and the evaluation read --------------------
    def update_metrics(self: Any, context: TrainContext) -> Callable[[Any], Any]:
        """A training phase's metrics, the extensions', from a state."""

        def metrics(agent_state: UDRLState) -> dict:
            replay = agent_state.replay
            assert replay is not None
            phase = self.train_phase(agent_state.replace(replay=None), replay, context)
            return phase[1]

        return metrics

    def report(self: Any, agent_state: UDRLState, aux: UDRLAuxiliaries) -> dict:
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

    def policy_parts(self: Any) -> Callable[[Any], PolicyParts]:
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

    def evaluation_metrics(
        self: Any,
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
        outputs = evaluate(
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
            "Eval/episodic mean reward": outputs.mean_return,
            "Eval/episodic entropy": outputs.entropy,
            "Eval/mean episodic length": outputs.episode_length,
            "Eval/episodic mean expert reward": outputs.expert_return.mean(),
            "Eval/expert bias": (
                jnp.mean(outputs.mean_return) - outputs.expert_return.mean()
            ),
            "Eval/commanded return": agent_state.command_target_return,
            "Eval/commanded horizon": agent_state.command_target_horizon,
        }


# -- The extensions' term, in the shape UDRL's fit calls it -------------------
def extensions_actor_term(
    agent_state: Any,
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    observations: jax.Array,
    actions: jax.Array,
    env_width: int,
    key: jax.Array,
    context: TrainContext,
) -> tuple[jax.Array | float, dict]:
    """The extensions' additive actor-loss term for the actor at
    actor_params on the batch, observations with their command scaled, and
    their metrics."""
    extensions = context.extensions
    batch = {
        "observations": observations,
        "actions": actions,
        "actor_params": actor_params,
        "actor_state": actor_state,
    }
    if extensions:
        # The env's own observations at the batch's rows (the replay holds
        # them raw, then their features), and the policy's mean action (None
        # for a discrete policy).
        pi, _ = get_pi(actor_state, actor_params, observations)
        discrete = isinstance(pi, distrax.Categorical)
        batch["raw_observations"] = observations[..., :env_width]
        batch["pi_mean"] = None if discrete else pi.mean()
    return extensions.compute_extensions_actor_loss(
        agent_state,
        batch,
        agent_state.collector_state.timestep,
        key,
        context.total_timesteps,
    )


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
