"""DAgger (Ross, Gordon and Bagnell, AISTATS 2011, Alg. 3.1): imitation of
an expert by dataset aggregation, with a supervised loss only::

    D = {}
    for i = 1, 2, ...:
        roll out pi_i = beta_i pi* + (1 - beta_i) pi_hat_i
        D <- D + {(s, pi*(s)) for every state s pi_i visits}
        pi_hat_{i+1} = the policy fitted to D (supervised)

On the replay family's loop (ReplayAgent), at each step every env executes
the expert's action with probability beta_i (beta_schedule), else the
actor's (DAgger.choose_behaviour), mixed per env and per step as the
authors' code does. The replay, which keeps every visited state with the
expert's action there, is D. Neither a reward nor a critic is used.

How the actor fits D is the fit option. IterationFit, the default, is the
reference code's: at the end of each iteration, behaviour cloning over the
whole replay for 4 epochs, a Gaussian actor fitted by likelihood with an
entropy bonus, which acts by sampling. OnlineFit is Ajax's earlier fit, an
online learner: one gradient step on a replay batch per collection step
of all envs, a deterministic actor regressed onto the expert's action. The
paper's guarantee holds for any no-regret online learner (Sec. 4).

What DAgger shares with other agents (its declarations, state and metrics)
is in wiring.py; docs/algorithms/dagger.md gives each default's source and
how Ajax's iterations differ from the reference's.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Callable, Union

import jax
import jax.numpy as jnp

from ajax.agents.DAgger.wiring import (
    REFERENCE_HIDDEN_INIT as REFERENCE_HIDDEN_INIT,  # a public name
)
from ajax.agents.DAgger.wiring import (
    AuxiliaryLogs,
    DAggerAuxiliaries,
    DAggerState,
    DAggerWiring,
    PolicyAuxiliaries,
)
from ajax.agents.families import TrainContext
from ajax.agents.update_steps import actor_step
from ajax.buffers.utils import (
    as_read,
    as_replay_batch,
    get_batch_from_buffer,
    whole_rows,
    written_rows,
)
from ajax.environments.interaction import ActionPipelineResult, get_pi
from ajax.environments.utils import flatten_action_column
from ajax.log import unevaluated
from ajax.networks.deterministic import get_initialized_td3_actor_critic
from ajax.networks.networks import get_initialized_actor_critic
from ajax.random_keys import fold_index, split_carry_first
from ajax.types import Architecture


@dataclass(frozen=True)
class LinearBetaSchedule:
    """beta falls linearly from 1 in the first iteration to 0 after
    rampdown_rounds iterations: the reference code's default,
    LinearBetaSchedule(15)."""

    rampdown_rounds: int = 15

    def __post_init__(self) -> None:
        if self.rampdown_rounds < 1:
            raise ValueError(
                f"rampdown_rounds is at least 1, got {self.rampdown_rounds}."
            )

    def __call__(self, iteration: jax.Array) -> jax.Array:
        rounds = jnp.float32(self.rampdown_rounds)
        return jnp.clip((rounds - iteration) / rounds, 0.0, 1.0)


@dataclass(frozen=True)
class ExponentialBetaSchedule:
    """beta_i = decay ** (i - 1), as the reference's ExponentialBetaSchedule;
    decay 0 is the paper's parameter-free beta_i = I(i = 1) (its Sec. 3),
    which the reference's range (0, 1] leaves out."""

    decay: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.decay <= 1.0:
            raise ValueError(f"The beta decay is in [0, 1], got {self.decay}.")

    def __call__(self, iteration: jax.Array) -> jax.Array:
        return jnp.power(jnp.float32(self.decay), iteration)  # 0 ** 0 = 1


@dataclass(frozen=True)
class IterationFit:
    """The reference code's fit: behaviour cloning on the whole replay at
    the end of each iteration. Each fit makes epochs passes over every row
    the replay holds, each in a fresh random order, one step per minibatch
    of the agent's batch_size, a short last one dropped. The optimiser's
    state carries over from one fit to the next, as the reference's
    behaviour cloning keeps one optimiser.

    The actor is the reference's policy, SB3's ActorCriticPolicy: a
    Gaussian with one learned log-std per action dimension, or a
    categorical for discrete actions. It is fitted by its negative
    log-likelihood of the expert's action minus entropy_weight times its
    entropy, with no L2 term. It acts by sampling, as the reference's does,
    and is evaluated at its mean or most likely action, as every Ajax
    actor."""

    epochs: int = 4
    entropy_weight: float = 1e-3

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError(f"IterationFit takes at least 1 epoch, got {self.epochs}.")


@dataclass(frozen=True)
class OnlineFit:
    """Ajax's fit before the reference's became the default: one gradient
    step on a replay batch per collection step of all envs once the replay
    holds a batch. The actor
    is deterministic (TD3's, tanh-squashed), fitted by the squared error to
    the expert's action, or categorical for discrete actions, fitted by
    cross-entropy; it acts with its mean or most likely action."""


@dataclass(kw_only=True, eq=False, repr=False)
class DAgger(DAggerWiring):
    """DAgger (Ross, Gordon and Bagnell, AISTATS 2011): imitation of an
    expert by dataset aggregation (the module's program).

    At iteration i the expert acts with probability beta_i (beta_schedule)
    at each step, the actor otherwise; every visited state joins the replay
    with the expert's action there, and the actor fits those actions (fit).
    It needs no reward and has no critic. The expert follows the
    conventions of the expert guide: it may be stateful; a discrete expert
    returns its action index as an integer (n, 1) column.

    The defaults are the reference code's (sources in
    docs/algorithms/dagger.md). Its beta ramps down over 15 iterations,
    where the paper prefers beta_i = I(i = 1), ExponentialBetaSchedule(0.0),
    as "often performs best in practice" (Sec. 3); the code that made the
    reference's numbers ramps.

    Args:
        expert_policy: The expert DAgger imitates (required).
        beta_schedule: beta_i, the expert's share of iteration i's actions.
        fit: How the actor fits the replay: the reference's IterationFit,
            or OnlineFit.
        iteration_steps: The timesteps of one iteration, over all envs.
    """

    expert_policy: Callable
    beta_schedule: Union[LinearBetaSchedule, ExponentialBetaSchedule] = (
        dataclasses.field(default_factory=LinearBetaSchedule)
    )
    fit: Union[IterationFit, OnlineFit] = dataclasses.field(
        default_factory=IterationFit
    )
    iteration_steps: int = 500
    actor_learning_rate: float = 1e-3
    actor_architecture: Architecture = ("32", "tanh", "32", "tanh")
    buffer_size: int = int(1e6)
    batch_size: int = 32

    def fits_whole_replay(self) -> bool:
        """Whether the actor fits the whole replay once per iteration (an
        IterationFit), which sets its networks and its update's frequency."""
        return isinstance(self.fit, IterationFit)

    def compute_beta(self, timestep: Union[int, jax.Array]) -> jax.Array:
        """beta_i at iteration i = timestep // iteration_steps + 1, the
        schedules counting iterations from 0 as the reference's rounds."""
        iteration = jnp.asarray(timestep // self.iteration_steps, jnp.float32)
        return self.beta_schedule(iteration)

    def choose_behaviour(self, context: TrainContext) -> Callable:
        """Per env, the expert's action with probability beta_i, else the
        actor's (sampled under an IterationFit, its deterministic one under
        an OnlineFit); the expert's action at every state is stored
        (a_expert): the one collection computes before the choice, from the
        expert's state along the trajectory (expert_collect_kwargs)."""
        continuous, n_envs = context.env_args.continuous, context.env_args.n_envs
        samples = isinstance(self.fit, IterationFit)

        def pipeline(
            agent_state, acting, raw_obs, collector_key, uniform, mix_key, action_key
        ):
            del raw_obs, collector_key, uniform
            actor = agent_state.actor_state
            policy = get_pi(actor, actor.params, acting.obs)[0]
            if samples:
                own = sample_learner_action(policy, continuous, action_key)
            else:
                own = choose_learner_action(policy, continuous)
            # The label in the replay's action layout (a discrete index's column).
            a_expert = acting.expert_action.reshape(own.shape).astype(own.dtype)
            draw = jax.random.uniform(mix_key, (n_envs, 1))
            use_expert = draw < self.compute_beta(acting.timestep)
            action = jnp.where(use_expert, a_expert, own)
            zeros = jnp.zeros((n_envs, 1))
            return ActionPipelineResult(
                env_action=flatten_action_column(action, continuous),
                policy_action=own,
                log_probs=zeros,
                is_expert_flag=use_expert.astype(jnp.float32),
                in_value_box=zeros,
                entry_bonus=zeros,
                buffer_action=action,
                a_expert=a_expert,
            )

        return pipeline

    def init(self, key: jax.Array, context: TrainContext) -> DAggerState:
        """A Gaussian actor (an IterationFit's) or a deterministic one (TD3's,
        tanh-squashed, an OnlineFit's) for continuous actions, a categorical
        one for discrete; the critic built beside it is unused."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        continuous = context.env_args.continuous
        if continuous and isinstance(self.fit, OnlineFit):
            actor_state, critic_state = context.make_actor_critic(
                init_key, get_initialized_td3_actor_critic, num_critics=1
            )
        else:
            actor_state, critic_state = context.make_actor_critic(
                init_key, get_initialized_actor_critic, continuous=continuous
            )
        return DAggerState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            collector_state=context.make_collector(collector_key),
        )

    def update(
        self, agent_state: DAggerState, context: TrainContext
    ) -> tuple[DAggerState, AuxiliaryLogs]:
        """The fit: an IterationFit's passes over the whole replay at the end
        of an iteration, or an OnlineFit's one step on a replay batch."""
        collector = agent_state.collector_state
        if isinstance(self.fit, IterationFit):
            agent_state, policy_aux, metrics = self.fit_replay(
                agent_state, context, self.fit
            )
        else:
            agent_state, policy_aux, metrics = self.fit_batch(agent_state, context)
        agent_state = agent_state.replace(n_updates=agent_state.n_updates + 1)
        return agent_state, AuxiliaryLogs(
            policy=policy_aux,
            dagger=DAggerAuxiliaries(
                beta=self.compute_beta(collector.timestep),
                expert_frac=collector.last_expert_frac,
            ),
            extensions=metrics,
        )

    def fit_batch(
        self, agent_state: DAggerState, context: TrainContext
    ) -> tuple[DAggerState, PolicyAuxiliaries, dict]:
        """An OnlineFit's supervised step towards the expert's actions on a
        replay batch."""
        sample_key, actor_key, agent_state = agent_state.get_keys_and_new_state(2)
        collector = agent_state.collector_state
        batch = get_batch_from_buffer(self.buffer, collector.buffer_state, sample_key)
        continuous = context.env_args.continuous

        def compute_imitation_loss(params: Any) -> tuple[jax.Array, jax.Array, Any]:
            policy, _ = get_pi(agent_state.actor_state, params, batch.obs)
            if continuous:
                policy_mean = policy.mean()
                loss = jnp.mean(jnp.square(policy_mean - batch.a_expert))
            else:
                policy_mean = None
                loss = -jnp.mean(policy.log_prob(batch.a_expert[..., 0]))
            return loss, loss, policy_mean

        actor_state, loss, grad_norm, metrics = actor_step(
            agent_state,
            compute_imitation_loss,
            context.extensions,
            actor_key,
            context.total_timesteps,
            batch,
        )
        policy_aux = PolicyAuxiliaries(imitation_loss=loss, grad_norm=grad_norm)
        return agent_state.replace(actor_state=actor_state), policy_aux, metrics

    def fit_replay(
        self, agent_state: DAggerState, context: TrainContext, fit: IterationFit
    ) -> tuple[DAggerState, PolicyAuxiliaries, dict]:
        """An IterationFit's behaviour cloning on every row the replay holds:
        fit.epochs passes, each over the rows in a fresh random order, one
        step per minibatch of batch_size, a short last one dropped. Logs the
        mean loss over its steps, and the last step's gradient norm and
        extension metrics (NaN while the replay holds less than a batch).

        Its loops carry the actor alone, never the replay they read: under
        the seed vmap each seed's count of minibatches drives a loop that
        selects every carried value at every step."""
        fit_key, agent_state = agent_state.get_keys_and_new_state()
        buffer_state = agent_state.collector_state.buffer_state
        assert buffer_state is not None  # a replay agent's collector keeps one
        n_envs, ring = jax.tree.leaves(buffer_state.experience)[0].shape[:2]
        slots = n_envs * ring
        # Slot e * ring + r holds env e's row r; each env holds its rows
        # before the write position, or its whole ring once it has wrapped.
        rows = jax.tree.map(
            lambda values: values.reshape((slots, *values.shape[2:])),
            whole_rows(buffer_state),
        )
        held = written_rows(buffer_state)
        row_of_slot, env_of_slot = jnp.arange(slots) % ring, jnp.arange(slots) // ring
        stored = row_of_slot < held
        # A row's draw is keyed by the row (its env and its index in that
        # env's ring), not by its slot: the slots' count is the ring's
        # length, which a replay sized to its call sets, so a resumed run's
        # shorter first-leg ring would otherwise shuffle the same rows into
        # another order than one call does.
        row_identity = row_of_slot * n_envs + env_of_slot
        n_batches = n_envs * held // self.batch_size
        continuous = context.env_args.continuous

        def cloning_step(actor_state: Any, picked: jax.Array, key: jax.Array) -> tuple:
            picked_rows = as_read(jax.tree.map(lambda values: values[picked], rows))
            batch = as_replay_batch(picked_rows)
            labels = picked_rows["a_expert"]  # the expert's action at each row
            stepping = agent_state.replace(actor_state=actor_state)

            def compute_cloning_loss(params: Any) -> tuple[jax.Array, jax.Array, Any]:
                policy, _ = get_pi(actor_state, params, batch.obs)
                if continuous:
                    # Normal is per dimension; the Gaussian's are their sums.
                    log_likelihood = policy.log_prob(labels).sum(-1)
                    entropy = policy.entropy().sum(-1)
                    policy_mean = policy.mean()
                else:
                    log_likelihood = policy.log_prob(labels[..., 0])
                    entropy = policy.entropy()
                    policy_mean = None
                bonus = fit.entropy_weight * jnp.mean(entropy)
                loss = -jnp.mean(log_likelihood) - bonus
                return loss, loss, policy_mean

            actor_state, loss, grad_norm, metrics = actor_step(
                stepping,
                compute_cloning_loss,
                context.extensions,
                key,
                context.total_timesteps,
                batch,
            )
            return actor_state, loss, (grad_norm, metrics)

        def run_epoch(epoch: jax.Array, carry: tuple) -> tuple:
            shuffle_key, batches_key = split_carry_first(fold_index(fit_key, epoch), 1)
            draws = jax.vmap(
                lambda identity: jax.random.uniform(fold_index(shuffle_key, identity))
            )(row_identity)
            # The stored rows first, in the order of their draws: a uniform
            # shuffle of exactly those rows.
            order = jnp.argsort(jnp.where(stored, draws, jnp.inf))

            def run_batch(index: jax.Array, carry: tuple) -> tuple:
                actor_state, loss_sum, _ = carry
                start = index * self.batch_size
                picked = jax.lax.dynamic_slice_in_dim(order, start, self.batch_size)
                key = fold_index(batches_key, index)
                actor_state, loss, last = cloning_step(actor_state, picked, key)
                return actor_state, loss_sum + loss, last

            return jax.lax.fori_loop(0, n_batches, run_batch, carry)

        no_step = jax.eval_shape(
            lambda actor_state: cloning_step(
                actor_state, jnp.zeros(self.batch_size, jnp.int32), fit_key
            )[2],
            agent_state.actor_state,
        )
        initial = (agent_state.actor_state, jnp.zeros(()), unevaluated(no_step))
        actor_state, loss_sum, (grad_norm, metrics) = jax.lax.fori_loop(
            0, fit.epochs, run_epoch, initial
        )
        steps = fit.epochs * n_batches
        mean_loss = jnp.where(steps > 0, loss_sum / jnp.maximum(steps, 1), jnp.nan)
        policy_aux = PolicyAuxiliaries(imitation_loss=mean_loss, grad_norm=grad_norm)
        return agent_state.replace(actor_state=actor_state), policy_aux, metrics


def choose_learner_action(policy: Any, continuous: bool) -> jax.Array:
    """The actor's deterministic action: the squashed mean, or the most
    likely action as an int (n, 1) column, as a discrete replay keeps it."""
    if continuous:
        return policy.mean()
    return policy.mode()[..., None].astype(jnp.int32)


def sample_learner_action(policy: Any, continuous: bool, key: jax.Array) -> jax.Array:
    """The actor's sampled action: a Gaussian sample, which the env clips to
    its bounds as the reference's policy.predict does, or a sampled index
    as an int (n, 1) column."""
    action = policy.sample(seed=key)
    if continuous:
        return action
    return action[..., None].astype(jnp.int32)
