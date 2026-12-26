"""Randomized Ensembled Double Q-learning (Chen et al., 2021), for continuous
actions: SAC with an ensemble of critics updated several times per env step,
each target the minimum over a random subset of them.

One update, Algorithm 1 in the order of REDQ's official code, each line one
method below or one of the equations under it::

    num_critic_updates times, each on a fresh replay batch:
        a' ~ pi(. | s'), log pi(a' | s')              sample_next_actions (SAC's)
        y = scale r + gamma (1 - d) (min over subset_size random target
            critics of Q_i(s', a') - alpha log pi(a' | s'))  compute_redq_td_target,
                                            compute_soft_bellman_target (SAC's)
        Q_i <- argmin sum_i E[(Q_i(s, a) - y)^2]   update_critic, compute_critic_loss
        Q_target <- tau Q + (1 - tau) Q_target
    actor <- argmin E[alpha log pi(a | s) - mean_i Q_i(s, a)] on the last batch
                                       update_actor, compute_soft_policy_loss (SAC's)
    alpha <- argmin log alpha sg(-log pi(a | s) - H_target)
                                                 compute_temperature_loss (SAC's)

The actor reads the critics from before the last critic step, and the
critic and actor steps read the temperature REDQ's code reads (0.2 at the
first update, read_temperature). The SVGD variant's kernel repulsion
between the critics is the KernelRepulsion extension.

What REDQ shares with other agents (its families, declarations, state and
metrics) is in wiring.py, its presets in presets.py; docs/algorithms/redq.md
gives each default's source.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Union

import jax
import jax.numpy as jnp
from flax.core import FrozenDict
from flax.serialization import to_state_dict

from ajax.agents import update_steps
from ajax.agents.critics import ensemble_members
from ajax.agents.families import TrainContext
from ajax.agents.recurrent import RecurrentCarries, q_values, sample_replay
from ajax.agents.REDQ.presets import MBPO_TARGET_ENTROPY as MBPO_TARGET_ENTROPY
from ajax.agents.REDQ.presets import PRESETS as PRESETS  # read by REDQ.preset
from ajax.agents.REDQ.wiring import GLOROT as GLOROT
from ajax.agents.REDQ.wiring import (
    AuxiliaryLogs,
    PolicyAuxiliaries,
    REDQState,
    REDQWiring,
    ValueAuxiliaries,
)
from ajax.agents.REDQ.wiring import resolve_target_entropy as resolve_target_entropy
from ajax.agents.SAC.SAC import (
    compute_soft_bellman_target,
    compute_soft_policy_loss,
    compute_temperature_loss,
    sample_next_actions,
)
from ajax.agents.temperature import (
    apply_actor_step_when_due_then_update_temperature,
    create_alpha_train_state,
    get_alpha,
    update_soft_actor,
)
from ajax.controller import critic_action_units, leave_unchanged
from ajax.extensions.base import merge_metrics
from ajax.schedule import Schedule
from ajax.state import LoadedTrainState, Transition
from ajax.types import Architecture

#: The temperature REDQ's code reads until its first temperature step: its
#: constructor sets the temperature from log_alpha, then overwrites it with
#: its unused alpha argument's 0.2. Likely a slip, kept as the original runs.
FIRST_ALPHA = 0.2


@dataclass(kw_only=True, eq=False, repr=False)
class REDQ(REDQWiring):
    """REDQ: an ensemble of num_critics SAC critics, each target the minimum
    over subset_size of them drawn at random, num_critic_updates critic
    steps per env step. The defaults are REDQ's official code's (sources in
    docs/algorithms/redq.md), except the target entropy: its default,
    "mbpo", is a table of five tasks that raises on any other env, so it is
    an option and the presets here.

    Args:
        alpha_init: The temperature's initial value: 1.0 as in REDQ's
            official code, which learns log_alpha from 0. That code then
            reads 0.2 until its first temperature step, on the last of the
            20 critic updates of the first env step that trains: those
            updates' targets and the first actor loss read 0.2, and so do
            Ajax's (FIRST_ALPHA). Later updates read alpha_init until the
            temperature's first step, should alpha_update_start delay it.
        target_entropy_per_dim: The target entropy per action dimension
            (-1, the official code's "auto"), a schedule of the timestep,
            or "mbpo" for MBPO's per-task target entropy
            (MBPO_TARGET_ENTROPY), the default of REDQ's official code; an
            env id outside that table raises.
        num_critic_updates: The critic steps of each update, each on a fresh
            replay batch (SAC's same-named steps share one).
        subset_size: The random target critics whose minimum each target
            reads.
        batch_size: Rows per update; None is 256, or 64 windows with
            memory.
        learning_starts: The uniform random steps before the first update;
            the updates wait as long.
    """

    actor_learning_rate: float = 3e-4
    critic_learning_rate: float = 3e-4
    actor_architecture: Architecture = ("256", "relu", "256", "relu")
    critic_architecture: Architecture = ("256", "relu", "256", "relu")
    gamma: float = 0.99
    tau: float = 0.005
    reward_scale: float = 1.0
    # Wider than the shared temperature's Schedule: REDQ's also takes "mbpo".
    target_entropy_per_dim: Union[Schedule, Literal["mbpo"]] = -1.0  # type: ignore[assignment]
    num_critic_updates: int = 20
    num_critics: int = 10
    subset_size: int = 2
    buffer_size: int = int(1e6)
    batch_size: Optional[int] = None  # type: ignore[assignment]
    learning_starts: int = 5_000

    def init(self, key: jax.Array, context: TrainContext) -> REDQState:
        """A squashed Gaussian actor, num_critics Q critics with their
        targets, and the temperature."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        actor_state, critic_state = context.make_actor_critic(
            init_key,
            continuous=True,
            action_value=True,
            squash=True,
            num_critics=self.num_critics,
        )
        collector_state = context.make_collector(collector_key)
        # REDQ's official critics read act_limit * tanh, the env's units:
        # so do Ajax's. With memory, REDQ follows Ni et al.'s recurrent SAC,
        # whose critics read the [-1, 1] actions of its normalised action
        # space.
        units = (
            None if self.memory is not None else critic_action_units(context.env_args)
        )
        return REDQState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state.replace(action_units=units),
            alpha=create_alpha_train_state(**to_state_dict(self.alpha_args)),
            collector_state=collector_state,
        )

    def update(
        self, agent_state: REDQState, context: TrainContext
    ) -> tuple[REDQState, AuxiliaryLogs]:
        """num_critic_updates critic and target steps, each on a fresh replay
        batch, then one actor step and one temperature step on the last
        batch (Chen et al., 2021, Algorithm 1). The actor's step applies only
        from policy_update_start on, the temperature's only from
        alpha_update_start on.

        The actor step reads the critics from before the last critic step,
        as REDQ's official code, which computes the actor loss before the
        critics' optimizers step; Algorithm 1 reads them after. The critic
        and actor steps read read_temperature's temperature; the temperature
        step updates the learned one."""
        learned = agent_state.alpha

        def update_critic_on_a_fresh_batch(
            agent_state: REDQState, _: Any
        ) -> tuple[REDQState, Any]:
            sample_key, agent_state = agent_state.get_keys_and_new_state()
            critics_before = agent_state.critic_state.params
            batch, carries = sample_replay(
                agent_state,
                context.buffer,
                sample_key,
                context.recurrent,
                self.burn_in,
                self.stored_state,
            )
            agent_state, value_aux, value_metrics = self.update_critic(
                agent_state, batch, carries, context
            )
            agent_state = update_steps.update_target_networks(agent_state, self.tau)
            return agent_state, (
                value_aux,
                value_metrics,
                batch,
                carries,
                critics_before,
            )

        # A carry-only scan: only the last critic step's metrics, batch and
        # critics before it are kept, each step on a key of its index
        # (update_steps.scan_on_indexed_keys).
        agent_state, last = update_steps.scan_on_indexed_keys(
            update_critic_on_a_fresh_batch,
            read_temperature(agent_state),
            self.num_critic_updates,
        )
        value_aux, value_metrics, batch, carries, critics_before = last
        critic_state = agent_state.critic_state
        stepped, policy_aux, log_probs, policy_metrics = self.update_actor(
            agent_state.replace(
                critic_state=critic_state.replace(params=critics_before)
            ),
            batch,
            carries,
            context,
        )
        stepped = stepped.replace(critic_state=critic_state, alpha=learned)
        agent_state, (policy_aux, policy_metrics), temperature_aux = (
            apply_actor_step_when_due_then_update_temperature(
                self,
                agent_state.replace(alpha=learned),
                stepped,
                (policy_aux, policy_metrics),
                log_probs,
                context.extensions,
                compute_temperature_loss,
            )
        )
        return agent_state, AuxiliaryLogs(
            temperature=temperature_aux,
            policy=policy_aux,
            value=value_aux,
            extensions=merge_metrics(value_metrics, policy_metrics),
        )

    def update_critic(
        self,
        agent_state: REDQState,
        batch: Transition,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[REDQState, ValueAuxiliaries, dict]:
        """One step of the ensemble on the random-subset target."""
        critic_key, agent_state = agent_state.get_keys_and_new_state()
        alpha = get_alpha(agent_state)
        # A truncated row bootstraps on its final observation (bootstrap_obs).
        dones = update_steps.bootstrap_cuts(batch.terminated, context.extensions)
        (
            target_q,
            next_log_probs,
            next_actions,
            critic_subset,
            next_values,
        ) = compute_redq_td_target(
            agent_state.actor_state,
            agent_state.critic_state,
            critic_key,
            batch.next_obs,
            dones,
            batch.reward,
            self.gamma,
            alpha,
            self.subset_size,
            self.reward_scale,
            carries,
            context.executed_action_maps(batch).at_next_obs,
        )

        def critic_loss(
            params: FrozenDict, target_q: jax.Array
        ) -> tuple[jax.Array, Any]:
            return compute_critic_loss(
                params,
                agent_state.critic_state,
                batch.obs,
                batch.action,
                target_q,
                next_log_probs,
                carries,
            )

        agent_state, aux, _, metrics = update_steps.critic_step(
            agent_state,
            batch,
            target_q,
            critic_loss,
            context.extensions,
            critic_key,
            context.total_timesteps,
            rewards=batch.reward,
            dones=dones,
            gamma=self.gamma,
            reward_scale=self.reward_scale,
            next_actions=next_actions,
            critic_subset=critic_subset,
            next_values=next_values,
        )
        return agent_state, aux, metrics

    def update_actor(
        self,
        agent_state: REDQState,
        batch: Transition,
        carries: Optional[RecurrentCarries],
        context: TrainContext,
    ) -> tuple[REDQState, PolicyAuxiliaries, jax.Array, dict]:
        """The actor step on alpha log pi(a|s) - mean_i Q_i(s, a), the
        critics scoring a residual policy's executed actions; also returns
        its sample's log-probs, which the temperature step reads."""
        agent_state, loss, log_probs, q_mean, metrics = update_soft_actor(
            agent_state, batch, carries, context, compute_soft_policy_loss, jnp.mean
        )
        aux = PolicyAuxiliaries(
            policy_loss=loss, log_pi=log_probs.mean(), q_mean=q_mean.mean()
        )
        return agent_state, aux, log_probs, metrics


# -- REDQ's equations, in the order update calls them ------------------------
def read_temperature(agent_state: REDQState) -> REDQState:
    """agent_state with the temperature REDQ's code reads: FIRST_ALPHA at the
    first update, exp(log_alpha) from the second on.

    The code's first temperature step falls on its first update, so the
    first update is the one its 0.2 reaches. Keying on the update rather
    than on the temperature's step count keeps alpha_init when the
    temperature is held past the first update (a late alpha_update_start):
    the code has no such delay, and 0.2 is not a value the user chose."""
    log_alpha = agent_state.alpha.params["log_alpha"]
    first_update = agent_state.critic_state.step == 0
    read = jnp.where(first_update, jnp.log(FIRST_ALPHA), log_alpha)
    alpha = agent_state.alpha.replace(params=FrozenDict({"log_alpha": read}))
    return agent_state.replace(alpha=alpha)


def compute_redq_td_target(
    actor_state: LoadedTrainState,
    critic_states: LoadedTrainState,
    key: jax.Array,
    next_observations: jax.Array,
    dones: jax.Array,
    rewards: jax.Array,
    gamma: float,
    alpha: jax.Array,
    subset_size: int,
    reward_scale: float,
    carries: Optional[RecurrentCarries] = None,
    map_next_actions: Callable[[jax.Array], jax.Array] = leave_unchanged,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """REDQ's Bellman target: the minimum over a random subset of the target
    critics, at the next actions the critics score (map_next_actions: a
    residual policy's executed ones). Returns the target, no gradient
    flowing back through it, the next actions' log-probs, the next actions,
    the subset's indices and the value bootstrapped before gamma and the
    cut."""
    sample_key, subset_key = jax.random.split(key)
    next_actions, log_probs = sample_next_actions(
        actor_state, next_observations, sample_key, carries, map_next_actions
    )
    num_critics = jax.tree.leaves(critic_states.target_params)[0].shape[0]
    sampled_indexes = jax.random.choice(
        subset_key, num_critics, shape=(subset_size,), replace=False
    )
    # Only the subset's target critics are evaluated, as REDQ's official
    # code does. A critic with memory replays from
    # its members' warmed-up memories, the ensemble axis leading.
    subset = ensemble_members(critic_states, sampled_indexes)
    if carries is not None:
        carries = dataclasses.replace(
            carries,
            target_critic_hidden=jax.tree.map(
                lambda hidden: hidden[sampled_indexes], carries.target_critic_hidden
            ),
        )
    q_targets = q_values(
        subset,
        subset.target_params,
        next_observations,
        next_actions,
        carries,
        bootstrap=True,
    )
    min_q_target = jnp.min(q_targets, axis=0)
    target = compute_soft_bellman_target(
        min_q_target, log_probs, rewards, dones, gamma, alpha, reward_scale
    )
    next_values = jax.lax.stop_gradient(min_q_target - alpha * log_probs)
    return (
        jax.lax.stop_gradient(target),
        log_probs,
        next_actions,
        sampled_indexes,
        next_values,
    )


def compute_critic_loss(
    critic_params: FrozenDict,
    critic_states: LoadedTrainState,
    observations: jax.Array,
    actions: jax.Array,
    target_q: jax.Array,
    next_log_probs: jax.Array,
    carries: Optional[RecurrentCarries] = None,
) -> tuple[jax.Array, ValueAuxiliaries]:
    """Every critic regresses on the one target: the sum over the critics
    of each one's mean squared error, as REDQ's official
    mse_criterion(q_prediction_cat, y_q) * self.num_Q, whose per-critic
    Adam optimizers each see their critic's own error. A recurrent critic's
    error is its mean over time and batch."""
    q_preds = q_values(critic_states, critic_params, observations, actions, carries)
    loss = jnp.sum(
        jnp.mean((q_preds - target_q) ** 2, axis=tuple(range(1, q_preds.ndim)))
    )
    q_std, mean_pairwise_q_dist = q_ensemble_divergence(q_preds)
    return loss, ValueAuxiliaries(
        critic_loss=loss,
        target_q=target_q.mean().flatten(),
        log_probs=next_log_probs.mean().flatten(),
        ensemble_q_std=q_std.flatten(),
        mean_pairwise_q_dist=mean_pairwise_q_dist.flatten(),
    )


def q_ensemble_divergence(q_preds: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Diagnostics, in Q's units, for how spread out the critic ensemble is,
    computed with no gradient (telemetry only): the std across the critics of
    each (s, a) value, averaged over the batch (ensemble_q_std), and the mean
    L2 distance between the critics' flattened values over all off-diagonal
    pairs (mean_pairwise_q_dist). The pairwise distance also grows with the
    square root of the batch size."""
    ensemble_values = jax.lax.stop_gradient(q_preds)
    ensemble_size = ensemble_values.shape[0]
    ensemble_std = jnp.std(ensemble_values, axis=0).mean()

    flat_values = ensemble_values.reshape(ensemble_size, -1)
    differences = flat_values[:, None, :] - flat_values[None, :, :]
    distances = jnp.sqrt(jnp.sum(differences**2, axis=-1) + 1e-12)
    off_diagonal_sum = distances.sum() - jnp.trace(distances)
    mean_pairwise = off_diagonal_sum / (ensemble_size * (ensemble_size - 1))
    return ensemble_std, mean_pairwise
