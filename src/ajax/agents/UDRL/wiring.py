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
from functools import partial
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
from ajax.buffers.best_episodes import BestEpisodes
from ajax.controller import Controller, make_run_controller
from ajax.environments.acting import ActionPipelineResult
from ajax.environments.interaction import (
    ObservationTail,
    collect_experience,
    expert_collect_kwargs,
    get_pi,
)
from ajax.evaluate import evaluate
from ajax.log import eval_norm_info
from ajax.networks.utils import TORCH_LINEAR
from ajax.policy import PolicyParts, evaluation_policy
from ajax.state import BaseAgentState, LoadedTrainState, Transition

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

    # -- Collection: the shared collector, the command appended ------------
    def collect_step(
        self: Any,
        agent_state: UDRLState,
        context: TrainContext,
        warming_up: Union[bool, jax.Array] = False,
    ) -> tuple[UDRLState, Transition]:
        """One env step of the shared collector (collect_experience): the
        acting pipeline (make_acting_pipeline) reads the observation and its
        command, the last two columns, or acts at random while warming_up,
        and the next observation carries the next command (next_commands).
        With an expert, the action is executed through the run's transform
        (residual RL, gain mode); the transition's executed_action is the
        choice the actor fits, which the replay keeps."""
        env_args = context.env_args
        # An action extension (JSRL, EDGE) acts in the action stage, as in
        # every collector.
        acts = any(
            "action" in extension.implemented_phases()
            for extension in context.extensions
        )
        pipeline = expert_collect_kwargs(
            self.expert,
            self.make_acting_pipeline(context, keeps_choice=acts),
            False,
            env_args.n_envs,
            next(iter(env_args.transforms), None),
            extensions=context.extensions if acts else (),
            total_timesteps=context.total_timesteps,
        )["action_pipeline"]
        expert_frac = agent_state.collector_state.last_expert_frac
        agent_state, transition = collect_experience(
            agent_state,
            None,
            recurrent=False,
            mode=env_args.mode,
            env_args=env_args,
            uniform=warming_up,
            action_pipeline=partial(keep_the_choice, pipeline),
            store_executed_action=True,
            expert=self.expert,
            observation_tail=ObservationTail(2, self.next_commands),
        )
        if not acts:
            # A deliberate workaround, kept until the owner decides: the shared
            # collector writes a share of 0 where no action extension hands the
            # expert a step, and UDRL's own collector left its initial NaN.
            # Only an acting extension reads it.
            collector = agent_state.collector_state.replace(
                last_expert_frac=expert_frac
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


# -- The extensions' term, in the shape UDRL's fit calls it -------------------
def keep_the_choice(pipeline: Callable, *args: Any) -> ActionPipelineResult:
    """pipeline's result with the choice the actor fits as its buffer action:
    the one executing the expert's action where the action stage handed it
    the step, else the policy's own; the run's replay chooser
    (StorePolicyAction) may still pick the policy's own."""
    result = pipeline(*args)
    choice = result.stored_policy_action
    if choice is None:
        choice = result.policy_action
    return result._replace(buffer_action=choice)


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
