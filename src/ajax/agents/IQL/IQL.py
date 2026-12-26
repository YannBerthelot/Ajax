"""Implicit Q-Learning (Kostrikov, Nair and Levine, ICLR 2022): offline RL
that never queries the critic at actions outside the data.

One update on a replay batch, in the order of the authors' code; each line
is a function below::

    q = min_i Q_target_i(s, a)                              compute_min_target_q
    V <- argmin E[|expectile - 1(q - V(s) < 0)| (q - V(s))^2]  compute_value_loss
    actor <- argmax E[w log pi(a | s)]          compute_weighted_regression_loss
        w = min(exp(temperature (q - V(s))), 100)      compute_advantage_weights
    Q_i <- argmin sum_i E[(Q_i(s, a) - y)^2]          compute_summed_critic_loss
        y = scale r + gamma (1 - d) V(s')                 compute_bellman_target
    Q_target <- tau Q + (1 - tau) Q_target

The actor's weights w and the critics' target y read V after its step.

What IQL shares with other agents (its declarations, the actor's
learning-rate schedule, state and metrics) is in wiring.py;
docs/algorithms/iql.md gives each default's source.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, Optional

import jax
import jax.numpy as jnp

from ajax.agents import update_steps
from ajax.agents.critics import compute_mean_critic_loss
from ajax.agents.families import TrainContext
from ajax.agents.IQL.presets import PRESETS as PRESETS  # read by IQL.preset
from ajax.agents.IQL.wiring import ORTHOGONAL_SQRT2 as ORTHOGONAL_SQRT2  # public
from ajax.agents.IQL.wiring import (
    Auxiliaries,
    AuxiliaryLogs,
    IQLState,
    IQLWiring,
)
from ajax.agents.recurrent import q_values, sample_replay
from ajax.environments.interaction import get_pi
from ajax.extensions.base import merge_metrics
from ajax.networks.networks import predict_value
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture, FloatOrCallable

#: Twin critics, whose losses are summed.
NUM_CRITICS = 2


@dataclass(kw_only=True, eq=False, repr=False)
class IQL(IQLWiring):
    """Implicit Q-Learning: a state value fitted as an expectile of the
    critic over the data's actions, and an actor fitted by
    advantage-weighted regression (the module's equations). Train it on a
    dataset with train_offline (the paper's setting), then fine-tune
    online with train: the same update, the offline rows kept in its
    replay (Sec. 5.3).

    The defaults are the authors' locomotion configuration (sources in
    docs/algorithms/iql.md); AntMaze takes expectile 0.9 and temperature
    10 (PRESETS). The actor's samples act clipped to [-1, 1] and are stored
    clipped, as the reference's are. The reference scales its locomotion
    rewards by 1000 over the dataset's range of returns: pass that as
    reward_scale. normalize_rewards, off by default, is Ajax's, not the
    reference's: it divides them by a running standard deviation that
    counts a dataset's rows and each step collected, as on the other agents.

    Args:
        expectile: The expectile V fits: 0.5 the mean, towards 1 the best
            action in the data.
        temperature: The advantage weights' inverse temperature.
        actor_learning_rate_decay: "cosine" decays the actor's learning
            rate to 0 over the run's updates, spanning train's
            total_timesteps (so a run split into calls passes its whole
            horizon to each); None keeps it constant, as fine-tuning does.
            An offline run's decayed rate carries into a
            train(initial_state=...) that fine-tunes it: train both with
            None. A schedule given as actor_learning_rate runs as given.
    """

    actor_learning_rate: FloatOrCallable = 3e-4
    critic_learning_rate: FloatOrCallable = 3e-4
    value_learning_rate: FloatOrCallable = 3e-4
    actor_architecture: Architecture = ("256", "relu", "256", "relu")
    critic_architecture: Architecture = ("256", "relu", "256", "relu")
    expectile: float = 0.7
    temperature: float = 3.0
    gamma: float = 0.99
    tau: float = 0.005
    reward_scale: float = 1.0
    buffer_size: int = int(1e6)
    batch_size: int = 256
    learning_starts: int = 0
    actor_learning_rate_decay: Optional[Literal["cosine"]] = "cosine"

    def init(self, key: jax.Array, context: TrainContext) -> IQLState:
        """A Gaussian actor, two Q critics with their targets, and V(s)."""
        training_key, init_key, value_key, collector_key, evaluation_key = (
            jax.random.split(key, 5)
        )
        actor_state, critic_state = self.with_decayed_actor_rate(
            context
        ).make_actor_critic(
            init_key, continuous=True, action_value=True, num_critics=NUM_CRITICS
        )
        # V(s) keeps an encoder of its own: the shared one is the actor's
        # and the Q critics' (share_encoder).
        separate = context.network_args.replace(share_encoder=False)
        _, value_state = dataclasses.replace(
            context, network_args=separate
        ).make_actor_critic(
            value_key,
            critic_optimizer_args=self.value_optimizer_args,
            continuous=True,
            num_critics=1,
        )
        return IQLState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            value_state=value_state,
            collector_state=context.make_collector(
                collector_key, include_policy_action=context.executed is not None
            ),
        )

    def update(
        self, agent_state: IQLState, context: TrainContext
    ) -> tuple[IQLState, AuxiliaryLogs]:
        """One IQL update (the module docstring): V's step, then the actor's
        and the critics' steps, both from the state before either and both
        reading V after its step."""
        sample_key, critic_key, actor_key, agent_state = (
            agent_state.get_keys_and_new_state(3)
        )
        batch, _ = sample_replay(agent_state, context.buffer, sample_key)
        min_q_values = compute_min_target_q(agent_state.critic_state, batch)
        value_state, value_loss = self.update_value(agent_state, batch, min_q_values)
        state_values = predict_value(value_state, value_state.params, batch.obs)[0]
        advantage_weights = compute_advantage_weights(
            min_q_values, state_values, self.temperature
        )
        stepped, (actor_loss, actor_metrics) = self.update_actor(
            agent_state, batch, advantage_weights, actor_key, context
        )
        critic_stepped, critic_loss, critic_metrics = self.update_critic(
            agent_state, batch, value_state, critic_key, context
        )
        # The critic's step read the state from before the actor's.
        agent_state = stepped.replace(
            critic_state=critic_stepped.critic_state.soft_update(tau=self.tau),
            ext_state=critic_stepped.ext_state,
            value_state=value_state,
            n_updates=agent_state.n_updates + 1,
        )
        return agent_state, AuxiliaryLogs(
            value=Auxiliaries(
                value_loss=value_loss,
                actor_loss=actor_loss,
                critic_loss=critic_loss,
                advantage=jnp.mean(min_q_values - state_values),
                weight=jnp.mean(advantage_weights),
            ),
            extensions=merge_metrics(critic_metrics, actor_metrics),
        )

    def update_value(
        self, agent_state: IQLState, batch: Transition, min_q_values: jax.Array
    ) -> tuple[LoadedTrainState, jax.Array]:
        """V's expectile step towards the target critics' minimum at the rows'
        actions; returns V and its loss before the step, as the reference
        logs it."""
        compute_value_loss_on_batch = partial(
            compute_value_loss,
            agent_state.value_state,
            batch.obs,
            min_q_values,
            self.expectile,
        )
        value_state, value_loss, _ = update_steps.gradient_step(
            agent_state.value_state, compute_value_loss_on_batch
        )
        return value_state, value_loss

    def update_actor(
        self,
        agent_state: IQLState,
        batch: Transition,
        advantage_weights: jax.Array,
        key: jax.Array,
        context: TrainContext,
    ) -> tuple[IQLState, tuple]:
        """The actor's advantage-weighted regression, kept from
        policy_update_start; returns the state and the step's loss and
        metrics."""
        # The actor fits the actions it chose: a residual policy's residuals,
        # which the replay keeps apart from the executed actions.
        chosen = batch.action if batch.policy_action is None else batch.policy_action

        def step_actor(state: IQLState) -> tuple[IQLState, tuple]:
            actor_state, actor_loss, _, actor_metrics = update_steps.actor_step(
                state,
                partial(
                    compute_weighted_regression_loss,
                    agent_state.actor_state,
                    batch.obs,
                    chosen,
                    advantage_weights,
                ),
                context.extensions,
                key,
                context.total_timesteps,
                batch,
                agent_state.critic_state,
            )
            return state.replace(actor_state=actor_state), (actor_loss, actor_metrics)

        return update_steps.run_actor_if(
            self.policy_update_due(agent_state.collector_state.timestep),
            step_actor,
            agent_state,
            keep=self.keeps_actor_metrics(),
        )

    def update_critic(
        self,
        agent_state: IQLState,
        batch: Transition,
        value_state: LoadedTrainState,
        key: jax.Array,
        context: TrainContext,
    ) -> tuple[IQLState, jax.Array, dict]:
        """The critics' step on scale r + gamma (1 - d) V(s'), V after its
        step; returns the state with the stepped critics and the extensions'
        states, the loss and the extensions' metrics."""
        target, next_values = compute_bellman_target(
            value_state, batch, self.gamma, self.reward_scale
        )
        critic = agent_state.critic_state
        stepped, critic_loss, _, metrics = update_steps.critic_step(
            agent_state,
            batch,
            target,
            partial(compute_summed_critic_loss, critic, batch),
            context.extensions,
            key,
            context.total_timesteps,
            rewards=batch.reward,
            dones=batch.terminated,
            gamma=self.gamma,
            reward_scale=self.reward_scale,
            next_values=next_values,
        )
        return stepped, critic_loss, metrics


# -- IQL's equations, in the order update calls them -------------------------
def compute_min_target_q(critic: LoadedTrainState, batch: Transition) -> jax.Array:
    """min_i Q_target_i(s, a) at the rows' actions."""
    per_critic_q_values = q_values(
        critic, critic.target_params, batch.obs, batch.action
    )
    return jnp.min(per_critic_q_values, axis=0)


def compute_expectile_loss(diff: jax.Array, expectile: float) -> jax.Array:
    """|expectile - 1(diff < 0)| diff^2."""
    weight = jnp.where(diff > 0, expectile, 1.0 - expectile)
    return weight * diff**2


def compute_value_loss(
    value_state: LoadedTrainState,
    obs: jax.Array,
    q_values: jax.Array,
    expectile: float,
    params: Any,
) -> tuple[jax.Array, jax.Array]:
    """V's expectile regression on q_values: the loss, twice (the second
    is the step's aux, which update_value logs)."""
    state_values = predict_value(value_state, params, obs)[0]
    loss = jnp.mean(compute_expectile_loss(q_values - state_values, expectile))
    return loss, loss


def compute_advantage_weights(
    q_values: jax.Array, state_values: jax.Array, temperature: float
) -> jax.Array:
    """min(exp(temperature (q - V(s))), 100)."""
    return jnp.minimum(jnp.exp(temperature * (q_values - state_values)), 100.0)


def compute_weighted_regression_loss(
    actor_state: LoadedTrainState,
    obs: jax.Array,
    actions: jax.Array,
    weight: jax.Array,
    params: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """-E[weight log pi(a | s)], and pi's mean for the extensions."""
    policy, _ = get_pi(actor_state, params, obs)
    log_probs = policy.log_prob(actions).sum(-1, keepdims=True)
    loss = -jnp.mean(weight * log_probs)
    return loss, loss, policy.mean()


def compute_bellman_target(
    value_state: LoadedTrainState, batch: Transition, gamma: float, scale: float
) -> tuple[jax.Array, jax.Array]:
    """scale r + gamma (1 - d) V(s') on the new V, and the value it
    bootstrapped, V(s')."""
    next_state_values = predict_value(value_state, value_state.params, batch.next_obs)[
        0
    ]
    target = scale * batch.reward + gamma * (1.0 - batch.terminated) * next_state_values
    return target, jax.lax.stop_gradient(next_state_values)


def compute_summed_critic_loss(
    critic: LoadedTrainState, batch: Transition, params: Any, target: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """The critics' squared errors to the target, summed over the critics as
    the reference sums them: compute_mean_critic_loss averages them, and averaging
    would halve the gradient that Adam's eps and the clip weigh."""
    loss, _ = compute_mean_critic_loss(params, critic, batch.obs, batch.action, target)
    loss = loss * NUM_CRITICS
    return loss, loss
