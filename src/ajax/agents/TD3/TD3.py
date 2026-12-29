"""Twin Delayed DDPG (Fujimoto, van Hoof and Meger, ICML 2018), Algorithm 1:
DDPG with three changes against the critics' overestimation, for continuous
actions.

One update on a replay batch, in the order of the authors' code; each line
is a function below::

    a' = clip(mu_target(s') + clip(N(0, sigma), -c, c), -1, 1)
    y = scale r + gamma (1 - d) min_i Q_target_i(s', a')     compute_td3_td_target
    Q_i <- argmin sum_i E[(Q_i(s, a) - y)^2]                   compute_critic_loss
    every policy_delay-th update:
        mu <- argmax E[Q_1(s, mu(s))]                          compute_policy_loss
        Q_target, mu_target <- tau (Q, mu) + (1 - tau) (Q_target, mu_target)
                                                                    update_targets

The actor is deterministic (ajax.networks.deterministic: tanh(mu));
collection explores around it (make_gaussian_exploration), with uniform
actions during the warm-up.

With memory, TD3 is Ni et al. (2022)'s recurrent TD3: its actor maximises
min_i Q_i(h, mu(h)), not Q_1, and steps, with both targets' Polyak update,
at every update: no policy delay.

What TD3 shares with other agents (its options, declarations, state and
metrics) is in wiring.py; docs/algorithms/td3.md gives each default's
source.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
from flax.core import FrozenDict

from ajax.agents import update_steps
from ajax.agents.critics import compute_summed_critic_loss, ensemble_members
from ajax.agents.families import TrainContext
from ajax.agents.recurrent import (
    RecurrentCarries,
    actor_dist,
    q_values,
    sample_replay,
)
from ajax.agents.TD3.presets import PRESETS as PRESETS  # read by TD3.preset
from ajax.agents.TD3.wiring import (
    AuxiliaryLogs,
    PolicyAuxiliaries,
    TD3State,
    TD3Wiring,
    ValueAuxiliaries,
)
from ajax.controller import critic_action_units, leave_unchanged
from ajax.environments.interaction import Explore, explore_pipeline
from ajax.extensions.base import merge_metrics
from ajax.networks.deterministic import get_initialized_td3_actor_critic
from ajax.networks.sharing import use_critic_encoder
from ajax.schedule import Schedule, schedule_value_at
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture


@dataclass(kw_only=True, eq=False, repr=False)
class TD3(TD3Wiring):
    """Twin Delayed DDPG: twin critics, a smoothed target action and a
    delayed actor. The defaults are the authors' code as updated in 2019,
    not the paper's (sources in docs/algorithms/td3.md).

    Args:
        reward_scale: Multiplies the rewards in the target.
        num_critics: Critics; the target takes their minimum.
        policy_delay: Critic steps per actor and target step. None: 2, or 1
            with memory.
        target_policy_noise: Standard deviation of the target action's
            smoothing noise.
        target_noise_clip: The clip of that noise.
        exploration_noise: Standard deviation of the behaviour noise, a
            float or a function of the timestep.
        batch_size: None: 256 rows, or 64 windows with memory.
        learning_starts: Steps of uniform random actions before the first
            update.
    """

    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    actor_architecture: Architecture = ("256", "relu", "256", "relu")
    critic_architecture: Architecture = ("256", "relu", "256", "relu")
    gamma: float = 0.99
    tau: float = 0.005
    reward_scale: float = 1.0
    num_critics: int = 2
    policy_delay: Optional[int] = None
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    exploration_noise: Schedule = 0.1
    buffer_size: int = int(1e6)
    batch_size: Optional[int] = None  # type: ignore[assignment]
    learning_starts: int = int(25e3)

    def __post_init__(self) -> None:
        # Resolved before the run config records it. Recurrent TD3 steps its
        # actor at every update, as its reference does.
        if self.policy_delay is None:
            self.policy_delay = 1 if self.memory is not None else 2
        super().__post_init__()

    def choose_behaviour(self, context: TrainContext) -> Optional[Callable]:
        """Collection's actions: make_gaussian_exploration, unless the run
        passed its own action_pipeline."""
        if self.action_pipeline is not None:
            return self.action_pipeline
        transform = next(iter(context.env_args.transforms), None)
        return make_default_action_pipeline(
            context.recurrent,
            self.exploration_noise,
            transform,
            context.env_args.warmups,
        )

    def init(self, key: jax.Array, context: TrainContext) -> TD3State:
        """A deterministic actor and num_critics Q critics, with targets."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        actor_state, critic_state = context.make_actor_critic(
            init_key,
            build=get_initialized_td3_actor_critic,
            num_critics=self.num_critics,
        )
        # The reference's critics read max_action * tanh, the env's units,
        # so TD3's do too (static, from the concrete env params). Recurrent
        # TD3's reference reads the [-1, 1] actions of its normalised action
        # space, so with memory TD3's critics read those.
        units = (
            None if self.memory is not None else critic_action_units(context.env_args)
        )
        return TD3State(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state.replace(action_units=units),
            collector_state=context.make_collector(collector_key),
        )

    def update(
        self, agent_state: TD3State, context: TrainContext
    ) -> tuple[TD3State, AuxiliaryLogs]:
        """A critic step on a replay batch and, every policy_delay
        updates, an actor step and the targets' Polyak update."""
        sample_key, agent_state = agent_state.get_keys_and_new_state()
        # Sequence replay burns the TARGET actor's carry in as well: TD3's
        # bootstrap action comes from it.
        batch, carries = sample_replay(
            agent_state,
            context.buffer,
            sample_key,
            context.recurrent,
            self.burn_in,
            self.stored_state,
            burn_target_actor=True,
        )
        # A prioritised replay's rows weigh by their importance weights.
        batch = update_steps.weigh_rows(
            context.extensions, agent_state, batch, sample_key, context.total_timesteps
        )
        agent_state, value_aux, value_metrics = self.update_critic(
            agent_state, batch, carries, context
        )
        # The reference counts the update first, then steps the actor when
        # the count is a multiple of the delay: its first actor step is the
        # policy_delay-th update, not the first.
        do_policy = update_steps.all_of(
            ((agent_state.n_updates + 1) % self._policy_delay()) == 0,
            self.policy_update_due(agent_state.collector_state.timestep),
        )
        update_actor_on_batch = partial(
            self.update_actor, batch=batch, carries=carries, context=context
        )
        agent_state, (policy_aux, policy_metrics) = update_steps.run_actor_if(
            do_policy, update_actor_on_batch, agent_state
        )
        agent_state = agent_state.replace(n_updates=agent_state.n_updates + 1)
        return agent_state, AuxiliaryLogs(
            policy=policy_aux,
            value=value_aux,
            extensions=merge_metrics(value_metrics, policy_metrics),
        )

    def update_critic(
        self,
        agent_state: TD3State,
        batch: Transition,
        carries: Any,
        context: TrainContext,
    ) -> tuple[TD3State, ValueAuxiliaries, dict]:
        """The critics' step on the smoothed, clipped double-Q target."""
        critic_key, agent_state = agent_state.get_keys_and_new_state()
        # A truncated row bootstraps on its final observation (bootstrap_obs).
        dones = update_steps.bootstrap_cuts(batch.terminated, context.extensions)
        target_q, clip_fraction, next_actions, next_values = compute_td3_td_target(
            agent_state.actor_state,
            agent_state.critic_state,
            critic_key,
            batch.next_obs,
            dones,
            batch.reward,
            self.gamma,
            self.target_policy_noise,
            self.target_noise_clip,
            self.reward_scale,
            carries,
            context.executed_action_maps(batch).at_next_obs,
        )
        objective = update_steps.bind_critic_objective(
            context.extensions,
            agent_state,
            critic_key,
            context.total_timesteps,
            batch.importance_weight,
        )
        compute_critic_loss_on_batch = partial(
            compute_critic_loss,
            agent_state.critic_state,
            batch,
            carries,
            self.num_critics,
            clip_fraction,
            objective,
        )
        agent_state, aux, grad_norm, metrics = update_steps.critic_step(
            agent_state,
            batch,
            target_q,
            compute_critic_loss_on_batch,
            context.extensions,
            critic_key,
            context.total_timesteps,
            rewards=batch.reward,
            dones=dones,
            gamma=self.gamma,
            reward_scale=self.reward_scale,
            next_actions=next_actions,
            next_values=next_values,
        )
        aux = aux.replace(grad_norm=grad_norm)
        return agent_state, aux, metrics

    def update_actor(
        self,
        agent_state: TD3State,
        batch: Transition,
        carries: Any,
        context: TrainContext,
    ) -> tuple[TD3State, tuple[PolicyAuxiliaries, dict]]:
        """The deterministic policy-gradient step on -Q1(s, mu(s)), then
        both targets' Polyak update."""
        actor_key = update_steps.derive_actor_key(agent_state)
        to_executed = context.executed_action_maps(batch)

        def policy_loss(params: FrozenDict) -> tuple[jax.Array, Any, jax.Array]:
            loss, (aux, pi_mean) = compute_policy_loss(
                params,
                agent_state.actor_state,
                agent_state.critic_state,
                batch.obs,
                carries,
                to_executed.at_obs,
                critics_minimum=self.memory is not None,
            )
            return loss, aux, pi_mean

        agent_state, aux, grad_norm, metrics = update_steps.policy_step(
            agent_state,
            policy_loss,
            context.extensions,
            actor_key,
            context.total_timesteps,
            batch,
            agent_state.critic_state,
        )
        aux = aux.replace(grad_norm=grad_norm)
        agent_state = update_targets(agent_state, self.tau)
        return agent_state, (aux, metrics)


# -- TD3's equations, in the order update calls them -------------------------
def compute_td3_td_target(
    actor_state: LoadedTrainState,
    critic_state: LoadedTrainState,
    key: jax.Array,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    gamma: float,
    target_policy_noise: float,
    target_noise_clip: float,
    reward_scale: float,
    carries: Optional[RecurrentCarries] = None,
    map_next_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """y = scale r + gamma (1 - d) min_i Q_target_i(s', a'), with
    a' = clip(mu_target(s') + clip(N(0, sigma), -c, c), -1, 1).

    Returns: the target; the fraction of noise samples the clip to [-c, c]
    changed; the next actions the critics scored (map_next_actions: a
    residual policy's executed ones, from the expert's stored next actions);
    the bootstrapped value min_i Q_target_i(s', a')."""
    rewards = rewards * reward_scale
    # A target actor sharing the critic's encoder reads the target critic's,
    # its lagged copy, as targets read only target networks.
    target_actor = use_critic_encoder(actor_state, critic_state.target_params)
    next_action = actor_dist(
        target_actor,
        target_actor.target_params,
        next_observations,
        carries,
        bootstrap=True,
        target_actor=True,
    ).mean()
    noise = jax.random.normal(key, next_action.shape) * target_policy_noise
    clip_fraction = (jnp.abs(noise) > target_noise_clip).mean()
    noise = jnp.clip(noise, -target_noise_clip, target_noise_clip)
    next_action = jnp.clip(next_action + noise, -1.0, 1.0)
    next_action = map_next_actions(next_action)
    q_targets = q_values(
        critic_state,
        critic_state.target_params,
        next_observations,
        next_action,
        carries,
        bootstrap=True,
    )
    target = rewards + gamma * (1.0 - dones) * jnp.min(q_targets, axis=0)
    next_values = jax.lax.stop_gradient(jnp.min(q_targets, axis=0))
    return jax.lax.stop_gradient(target), clip_fraction, next_action, next_values


def compute_critic_loss(
    critic: LoadedTrainState,
    batch: Transition,
    carries: Optional[RecurrentCarries],
    num_critics: int,
    clip_fraction: jax.Array,
    objective: Optional[Callable[[jax.Array, jax.Array], jax.Array]],
    params: FrozenDict,
    target_q: jax.Array,
) -> tuple[jax.Array, ValueAuxiliaries]:
    """Every critic regresses on the one target; their squared errors are
    summed, as the reference sums its two critics' MSEs
    (compute_summed_critic_loss). objective, an extension's, replaces each
    critic's mean squared error (None keeps it)."""
    loss, aux = compute_summed_critic_loss(
        params,
        critic,
        batch.obs,
        batch.action,
        target_q,
        num_critics,
        carries,
        objective,
    )
    return loss, ValueAuxiliaries(
        critic_loss=loss,
        target_q=target_q.mean().flatten(),
        q_pred_min=aux.q_pred_min,
        q_gap=aux.q_gap,
        residual_mean=aux.residual_mean,
        residual_var=aux.residual_var,
        target_noise_clip_frac=clip_fraction,
    )


def compute_policy_loss(
    actor_params: FrozenDict,
    actor_state: LoadedTrainState,
    critic_state: LoadedTrainState,
    observations: jax.Array,
    carries: Optional[RecurrentCarries] = None,
    map_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
    critics_minimum: bool = False,
) -> tuple[jax.Array, tuple[PolicyAuxiliaries, jax.Array]]:
    """TD3 actor loss -Q1(s, mu(s)), or -min_i Q_i(s, mu(s)) with
    critics_minimum (Ni et al.'s recurrent TD3), at the action the critics
    score (map_actions: a residual policy's executed one); also returns
    mu(s) for extensions.

    -Q1 applies critic 0 alone, as the reference applies Critic.Q1 alone:
    the whole ensemble's pass would also run every other critic forward and
    backward to the action, for values the loss never reads. A critic with
    memory keeps the whole pass, its members' memories stacked with it."""
    actions = actor_dist(actor_state, actor_params, observations, carries).mean()
    scored = map_actions(actions)
    if critics_minimum or carries is not None:
        q_all = q_values(
            critic_state, critic_state.params, observations, scored, carries
        )
        q_read = jnp.min(q_all, axis=0) if critics_minimum else q_all[0]
    else:
        first = ensemble_members(critic_state, jnp.arange(1))
        q_read = q_values(first, first.params, observations, scored)[0]
    loss = -q_read.mean()
    return loss, (PolicyAuxiliaries(policy_loss=loss, q_mean=q_read.mean()), actions)


def update_targets(agent_state: TD3State, tau: float) -> TD3State:
    """Polyak-average both target networks, the actor's and the critics'
    (update_steps.update_target_networks averages the critics' only)."""
    return agent_state.replace(
        critic_state=agent_state.critic_state.soft_update(tau=tau),
        actor_state=agent_state.actor_state.soft_update(tau=tau),
    )


# -- TD3's exploration, which collection runs ---------------------------------
def make_gaussian_exploration(exploration_noise: Schedule) -> Explore:
    """TD3's behaviour policy: clip(mu(s) + N(0, exploration_noise), -1, 1),
    the noise's scale a schedule of the timestep."""

    def explore(policy: Any, key: jax.Array, step: jax.Array) -> jax.Array:
        mean_action = policy.mean()
        sigma = schedule_value_at(exploration_noise, step)
        noise = jax.random.normal(key, mean_action.shape) * sigma
        return jnp.clip(mean_action + noise, -1.0, 1.0)

    return explore


def make_default_action_pipeline(
    recurrent: bool,
    exploration_noise: Schedule,
    transform: Any = None,
    warmups: tuple = (),
) -> Callable:
    """TD3's action pipeline: make_gaussian_exploration, through the run's
    residual transform where it has one, uniform actions during the
    warm-up, or its chooser's (warmups: ExpertWarmup)."""
    return explore_pipeline(
        make_gaussian_exploration(exploration_noise),
        recurrent,
        transform=transform,
        warmups=warmups,
    )
