"""TD-JEPA (Bagatella, Pirotta, Touati, Lazaric and Tirinzoni, arXiv
2510.00739): zero-shot RL from reward-free transitions by temporal-difference
latent prediction.

A state encoder phi, a task encoder psi, predictors T_phi and T_psi and a
policy pi(phi(s), z) for every task vector z on the sphere are learned from
(s, a, s') alone. T_phi(phi(s), a, z) learns the successor features of psi
under pi_z, so T_phi(phi(s), a, z)^T z is pi_z's value for the reward
psi(s)^T z; at test time a reward's z is inferred by least squares on psi
(ajax.zero_shot). One update on a replay batch, in the order of the authors'
code (the paper's Alg. 1), each line one function below::

    z = sphere(N(0, I)), or with prob. p_goal sphere(psi(s'_perm))   sample_tasks
    a' = clip_noise(pi(phi-(s'), z))                                  bootstrap
    T_phi <- argmin |T_phi(phi(s), a, z) - psi-(s') - g T_phi-(phi-(s'), a', z)|^2
             + lambda_phi orthonormality(phi(s))                     step_predictor
    T_psi <- argmin |T_psi(psi(s), a, z) - phi-(s') - g T_psi-(psi-(s'), a', z)|^2
             + lambda_psi orthonormality(psi(s))
    pi    <- argmax T_phi(phi(s), clip_noise(pi(phi(s), z)), z)^T z   compute_actor_loss
    phi-, psi-, T- <- EMA                                             update_targets

phi and psi are trained by their own losses only; the actor reads phi after
its step and trains nothing else. Without a task encoder (psi_architecture
=None) phi is both, with one predictor: the paper's symmetric variant
(Sec. 3.1, Alg. 2). TD-JEPA trains offline only (train_offline): acting
needs a task vector, which the replay's rewards give an evaluation.

The networks are in networks.py; what TD-JEPA shares with other agents (its
declarations, checks, state and metrics) is in wiring.py;
docs/algorithms/tdjepa.md gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import optax
from flax.core import FrozenDict
from flax.traverse_util import path_aware_map

from ajax.agents import update_steps
from ajax.agents.families import TrainContext
from ajax.agents.recurrent import sample_replay
from ajax.agents.TDJEPA.networks import (  # noqa: F401 (the networks import from here too)
    TORCH_LAYER_NORM,
    EncoderAndPredictor,
    SuccessorFeatures,
    TaskConditionedActor,
    output_width,
)
from ajax.agents.TDJEPA.wiring import (
    AuxiliaryLogs,
    PolicyAuxiliaries,
    RepresentationAuxiliaries,
    TDJEPAState,
    TDJEPAWiring,
    task_encoder_state,
)
from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.base import merge_metrics
from ajax.latent import orthonormality_loss
from ajax.latent.losses import latent_regression_loss, latent_td_target
from ajax.networks.distributions import clipped_noise_action
from ajax.networks.ensembles import pessimistic_mean
from ajax.networks.sharing import borrow_encoder
from ajax.networks.utils import get_adam_tx
from ajax.random_keys import derive_key
from ajax.state import LoadedTrainState, Transition
from ajax.zero_shot import sample_task_vectors


@dataclass(kw_only=True, eq=False, repr=False)
class TDJEPA(TDJEPAWiring):
    """TD-JEPA: latent predictors of each task policy's successor features,
    and the policies, trained from reward-free transitions (the module's
    equations). The defaults are the authors' DeepMind Control
    configuration from proprioception (sources in docs/algorithms/tdjepa.md).

    Args:
        phi_architecture: The state encoder phi; it ends on the sphere.
        psi_architecture: The task encoder psi, whose width is the task
            vectors'; it ends on the sphere. None: phi is both (the
            symmetric variant).
        embedding_architecture: Each predictor's and the policy's two input
            embeddings, of the latent with the action and with the task.
        predictor_architecture: The predictors' layers after the embeddings.
        actor_architecture: The policy's layers after the embeddings.
        n_predictors: Predictors per encoder, their predictions averaged.
        phi_learning_rate: Adam step size of phi.
        psi_learning_rate: Adam step size of psi.
        predictor_learning_rate: Adam step size of the predictors.
        actor_learning_rate: Adam step size of the policy.
        phi_orthonormality: Weight of phi's orthonormality term.
        psi_orthonormality: Weight of psi's orthonormality term.
        encoder_tau: EMA rate of the target encoders.
        predictor_tau: EMA rate of the target predictors.
        goal_ratio: Share of the training task vectors taken from the
            batch's next states through psi; the rest are uniform on the
            sphere.
        whiten_goals: Whiten those goals by the inverse of psi's running
            covariance.
        action_noise: Scale of the Gaussian noise on the policy's actions in
            training.
        action_noise_clip: Clip of that noise.
        predictor_pessimism: How far the bootstrap's ensemble mean falls
            below the members' mean, per unit of their spread.
        actor_pessimism: The same for the actor's value.
        inference_samples: Replay rows an evaluation infers its task vector
            from.
    """

    phi_architecture: tuple[str, ...] = ("256", "sphere")
    psi_architecture: Optional[tuple[str, ...]] = (
        *("256", TORCH_LAYER_NORM, "tanh", "256", "relu"),
        *("50", "sphere"),
    )
    embedding_architecture: tuple[str, ...] = (
        "1024",
        TORCH_LAYER_NORM,
        "tanh",
        "512",
        "relu",
    )
    predictor_architecture: tuple[str, ...] = ("1024", "relu")
    actor_architecture: tuple[str, ...] = ("1024", "relu")
    n_predictors: int = 2
    phi_learning_rate: float = 1e-4
    psi_learning_rate: float = 1e-4
    predictor_learning_rate: float = 1e-4
    actor_learning_rate: float = 1e-4
    gamma: float = 0.98
    phi_orthonormality: float = 0.1
    psi_orthonormality: float = 0.1
    encoder_tau: float = 0.001
    predictor_tau: float = 0.001
    goal_ratio: float = 0.5
    whiten_goals: bool = False
    action_noise: float = 0.2
    action_noise_clip: float = 0.3
    predictor_pessimism: float = 0.0
    actor_pessimism: float = 0.0
    inference_samples: int = 10_000
    buffer_size: int = int(1e7)
    batch_size: int = 1024
    learning_starts: int = 0

    def init(self, key: jax.Array, context: TrainContext) -> TDJEPAState:
        """phi with T_phi, psi with T_psi (none in the symmetric variant),
        each with its EMA target, and the policy, which reads phi's copy. The
        extensions' optimiser settings reach the predictors' optimisers
        ("critic") and the policy's ("actor"); the encoders keep their own."""
        training_key, networks_key = (
            derive_key(key, "updates"),
            derive_key(key, "networks"),
        )
        collector_key = derive_key(key, "collection")
        evaluation_key = derive_key(key, "evaluation")
        phi_key = derive_key(networks_key, "state_encoder")
        psi_key = derive_key(networks_key, "task_encoder")
        actor_key = derive_key(networks_key, "task_policy")
        obs_shape, action_shape = get_state_action_shapes(context.env_args.env)
        obs = jnp.zeros((1, *obs_shape))
        action = jnp.zeros((1, *action_shape))
        task_dim = output_width(self.task_architecture())
        task = jnp.zeros((1, task_dim))
        symmetric = self.psi_architecture is None
        settings = context.extensions.optimizer_settings()
        predictor_settings = settings.get("critic", {})
        phi_state = self.make_encoder_and_predictor(
            phi_key,
            (obs, action, task),
            self.phi_architecture,
            task_dim,
            self.phi_learning_rate,
            predictor_settings,
            context.members_at_once,
        )
        psi_state = None
        if not symmetric:
            psi_state = self.make_encoder_and_predictor(
                psi_key,
                (obs, action, task),
                self.task_architecture(),
                output_width(self.phi_architecture),
                self.psi_learning_rate,
                predictor_settings,
                context.members_at_once,
            )
        actor = TaskConditionedActor(
            self.phi_architecture,
            self.embedding_architecture,
            self.actor_architecture,
            action_shape[-1],
            task_dim,
        )
        variables = actor.init(actor_key, jnp.concatenate([obs, task], -1))
        params: FrozenDict[str, Any] = FrozenDict(variables)
        actor_state = borrow_encoder(
            LoadedTrainState.create(
                params=params,
                tx=get_adam_tx(
                    **{
                        "learning_rate": self.actor_learning_rate,
                        "max_grad_norm": self.max_grad_norm,
                        "eps": self.adam_eps,
                        **settings.get("actor", {}),
                    }
                ),
                apply_fn=actor.apply,
                target_params=params,
            ),
            FrozenDict({"encoder": phi_state.params["params"]["encoder"]}),
        )
        return TDJEPAState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=phi_state,
            task_state=psi_state,
            task_covariance=jnp.eye(task_dim),
            collector_state=context.make_collector(collector_key),
        )

    def update(
        self, agent_state: TDJEPAState, context: TrainContext
    ) -> tuple[TDJEPAState, AuxiliaryLogs]:
        """One TD-JEPA update (the module's equations)."""
        step_key, agent_state = agent_state.get_keys_and_new_state()
        sample_key = derive_key(step_key, "replay_batch")
        task_key = derive_key(step_key, "training_tasks")
        actor_key = derive_key(step_key, "policy_noise")
        batch, _ = sample_replay(agent_state, context.buffer, sample_key)
        tasks = sample_tasks(
            agent_state, batch, task_key, self.goal_ratio, self.whiten_goals
        )
        agent_state, representation, target_metrics = self.update_representations(
            agent_state, batch, tasks, step_key, context
        )
        agent_state, policy, _, metrics = update_steps.policy_step(
            agent_state,
            partial(
                compute_actor_loss,
                agent_state,
                batch,
                tasks,
                actor_key,
                self.action_noise,
                self.action_noise_clip,
                self.actor_pessimism,
            ),
            context.extensions,
            actor_key,
            context.total_timesteps,
            batch,
            agent_state.critic_state,
        )
        agent_state = update_targets(
            agent_state.replace(n_updates=agent_state.n_updates + 1),
            self.encoder_tau,
            self.predictor_tau,
        )
        return agent_state, AuxiliaryLogs(
            representation=representation,
            policy=policy,
            extensions=merge_metrics(target_metrics, metrics),
        )

    def update_representations(
        self,
        agent_state: TDJEPAState,
        batch: Transition,
        tasks: jax.Array,
        key: jax.Array,
        context: TrainContext,
    ) -> tuple[TDJEPAState, RepresentationAuxiliaries, dict]:
        """phi and T_phi's step and psi and T_psi's, each on its own loss,
        from the state before either; then psi's covariance, on the batch's
        task features before the step. key is the update's; returns the
        state, the losses and the extensions' on_target metrics."""
        discount = self.gamma * (1.0 - batch.terminated)
        next_actions = bootstrap_actions(
            agent_state,
            batch,
            tasks,
            derive_key(key, "next_actions"),
            self.action_noise,
            self.action_noise_clip,
        )
        # One objective for both predictors, bound at the extension's state
        # as the previous update left it (SAC's order).
        objective = update_steps.bind_critic_objective(
            context.extensions, agent_state, key, context.total_timesteps
        )
        step = partial(
            self.step_predictor,
            context,
            key,
            batch,
            tasks,
            next_actions,
            discount,
            objective,
        )
        # Each predictor regresses on the other encoder's next latent.
        agent_state, phi_state, (phi_loss, phi_ortho, phi_latents), metrics = step(
            agent_state,
            "phi",
            agent_state.critic_state,
            task_encoder_state(agent_state),
            self.phi_orthonormality,
        )
        psi_loss, psi_ortho, psi_latents = phi_loss * 0.0, phi_ortho * 0.0, phi_latents
        if agent_state.task_state is not None:
            agent_state, psi_state, (psi_loss, psi_ortho, psi_latents), psi_metrics = (
                step(
                    agent_state,
                    "psi",
                    agent_state.task_state,
                    agent_state.critic_state,
                    self.psi_orthonormality,
                )
            )
            metrics = merge_predictor_metrics(metrics, psi_metrics)
            agent_state = agent_state.replace(task_state=psi_state)
        # Whitening inverts this covariance: at a GPU's default matmul
        # precision (about 10 bits) its small eigenvalues, the directions
        # whitening scales up most, would be mostly rounding error.
        with jax.default_matmul_precision("highest"):
            second_moment = psi_latents.T @ psi_latents / psi_latents.shape[0]
        covariance = 0.995 * agent_state.task_covariance + 0.005 * second_moment
        agent_state = agent_state.replace(
            critic_state=phi_state, task_covariance=covariance
        )
        return (
            agent_state,
            RepresentationAuxiliaries(
                phi_loss=phi_loss,
                psi_loss=psi_loss,
                phi_orthonormality=phi_ortho,
                psi_orthonormality=psi_ortho,
                phi_norm=jnp.mean(jnp.linalg.norm(phi_latents, axis=-1)),
                task_norm=jnp.mean(jnp.linalg.norm(tasks, axis=-1)),
            ),
            metrics,
        )

    def step_predictor(
        self,
        context: TrainContext,
        key: jax.Array,
        batch: Transition,
        tasks: jax.Array,
        next_actions: jax.Array,
        discount: jax.Array,
        objective: Optional[Callable[[jax.Array, jax.Array], jax.Array]],
        agent_state: TDJEPAState,
        predictor: str,
        state: LoadedTrainState,
        other: LoadedTrainState,
        orthonormality_weight: float,
    ) -> tuple[
        TDJEPAState, LoadedTrainState, tuple[jax.Array, jax.Array, jax.Array], dict
    ]:
        """One encoder and its predictor's step (state; predictor "phi" or
        "psi"), regressed on the other encoder's next latent plus the
        predictor's own bootstrap, as the extensions' on_target adjusts that
        target (adjust_predictor_targets), by their objective where one
        replaces the regression loss, with the encoder's orthonormality term.
        key is the update's. Returns agent_state with the extensions' states
        as on_target left them, the stepped state, (TD loss, orthonormality,
        the latents enc(s)) and on_target's metrics."""
        target_latent, bootstrap = compute_bootstrap(
            state, other, batch, next_actions, tasks, self.predictor_pessimism
        )
        targets = latent_td_target(target_latent, bootstrap, discount)
        targets, metrics, agent_state = adjust_predictor_targets(
            context,
            agent_state,
            predictor,
            state,
            batch,
            tasks,
            next_actions,
            (target_latent, bootstrap),
            targets,
            self.gamma,
            key,
        )
        loss = partial(
            compute_representation_losses,
            state,
            batch,
            tasks,
            targets,
            orthonormality_weight,
            objective,
        )
        state, aux = update_steps.gradient_step(state, loss)[:2]
        return agent_state, state, aux, metrics


# -- TD-JEPA's equations, in the order update calls them ---------------------
def sample_tasks(
    agent_state: TDJEPAState,
    batch: Transition,
    key: jax.Array,
    goal_ratio: float,
    whiten_goals: bool,
) -> jax.Array:
    """The batch's task vectors: uniform on the sphere or, with probability
    goal_ratio, another row's next state through the online task encoder,
    whitened by the inverse of its running covariance when whiten_goals."""
    state = task_encoder_state(agent_state)
    goals = jax.lax.stop_gradient(
        state.apply_fn(state.params, batch.next_obs, method="encode")
    )
    if not whiten_goals:
        return sample_task_vectors(key, goals, goal_ratio)
    # The inverse of a near-singular covariance has large entries, so the
    # inverse and the goals' product with it keep full float32 precision
    # on a GPU too, as on a CPU.
    with jax.default_matmul_precision("highest"):
        covariance = agent_state.task_covariance
        precision = jnp.linalg.inv(covariance + 1e-6 * jnp.eye(covariance.shape[0]))
        return sample_task_vectors(key, goals, goal_ratio, precision)


def bootstrap_actions(
    agent_state: TDJEPAState,
    batch: Transition,
    tasks: jax.Array,
    key: jax.Array,
    noise: float,
    noise_clip: float,
) -> jax.Array:
    """a' = clip_noise(pi(phi-(s'), z)): the policy, as it is now, at the
    target state encoder's next latent."""
    phi_state = agent_state.critic_state
    next_latent = phi_state.apply_fn(
        phi_state.target_params, batch.next_obs, method="encode"
    )
    actor = agent_state.actor_state
    mean = actor.apply(actor.params, next_latent, tasks, method="from_latent").mean()
    standard = jax.random.normal(key, mean.shape)
    return jax.lax.stop_gradient(
        clipped_noise_action(mean, standard, noise, noise_clip)
    )


def compute_bootstrap(
    state: LoadedTrainState,
    other: LoadedTrainState,
    batch: Transition,
    next_actions: jax.Array,
    tasks: jax.Array,
    pessimism: float,
) -> tuple[jax.Array, jax.Array]:
    """(other-(s'), T-(enc-(s'), a', z)): the other encoder's next latent the
    predictor regresses on, and its own target's prediction at the next
    state, the ensemble's pessimistic mean."""
    target_latent = other.apply_fn(other.target_params, batch.next_obs, method="encode")
    next_latent = state.apply_fn(state.target_params, batch.next_obs, method="encode")
    predictions = state.apply_fn(
        state.target_params, next_latent, next_actions, tasks, method="predict"
    )
    return target_latent, pessimistic_mean(predictions, pessimism)


def adjust_predictor_targets(
    context: TrainContext,
    agent_state: TDJEPAState,
    predictor: str,
    state: LoadedTrainState,
    batch: Transition,
    tasks: jax.Array,
    next_actions: jax.Array,
    bootstrap: tuple[jax.Array, jax.Array],
    targets: jax.Array,
    gamma: float,
    key: jax.Array,
) -> tuple[jax.Array, dict, TDJEPAState]:
    """targets [B, D] of predictor ("phi": T_phi, on state = critic_state;
    "psi": T_psi, on task_state) as the extensions' on_target adjusts them,
    no gradient flowing back, their metrics, and agent_state with their
    states as on_target left them. Their batch holds
    wiring.PREDICTOR_TARGET_KEYS: bootstrap is compute_bootstrap's
    (target_latents, next_values), and the readers run the predictor at
    state's parameters, those its step starts from, only where an extension
    calls them. The phase draws on a key derived from key, the update's,
    and the predictor's name."""
    target_latents, next_values = bootstrap

    def reader(method: str) -> Callable[[], jax.Array]:
        def read() -> jax.Array:
            latents = state.apply_fn(state.params, batch.obs, method="encode")
            out = state.apply_fn(
                state.params, latents, batch.action, tasks, method=method
            )
            return jax.lax.stop_gradient(out)

        return read

    target_batch = {
        "observations": batch.obs,
        "next_observations": batch.next_obs,
        "rewards": None,  # no target reads a reward
        "gamma": gamma,
        "actions": batch.action,
        "dones": batch.terminated,
        "terminated": batch.terminated,
        "tasks": tasks,
        "next_actions": next_actions,
        "target_latents": target_latents,
        "next_values": next_values,
        "member_predictions": reader("predict"),
        "member_features": reader("head_features"),
        "predictor": predictor,
    }
    phase_key = derive_key(
        update_steps.derive_extensions_key(key), f"{predictor}_target"
    )
    targets, metrics, ext_state = context.extensions.adjust_value_targets(
        agent_state,
        target_batch,
        targets,
        agent_state.collector_state.timestep,
        phase_key,
        context.total_timesteps,
    )
    agent_state = agent_state.replace(ext_state=ext_state)
    return jax.lax.stop_gradient(targets), metrics, agent_state


def merge_predictor_metrics(phi: dict, psi: dict) -> dict:
    """The on_target metrics of both predictors' folds in one dict. A name
    both log is their mean, as an update logs its minibatches' folds (PPO);
    an extension naming a metric by its batch's "predictor" logs each."""
    shared = {name: (phi[name] + psi[name]) / 2 for name in set(phi).intersection(psi)}
    return {**phi, **psi, **shared}


def compute_representation_losses(
    state: LoadedTrainState,
    batch: Transition,
    tasks: jax.Array,
    targets: jax.Array,
    orthonormality_weight: float,
    objective: Optional[Callable[[jax.Array, jax.Array], jax.Array]],
    params: FrozenDict,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """The latent TD loss of the predictor at (enc(s), a, z) against targets,
    held constant, or objective(predictions, targets) in its place (an
    extension's critic_objective; predictions [members, B, D]), and the
    encoder's orthonormality term; returns the loss and (TD loss,
    orthonormality, the latents enc(s))."""
    latents = state.apply_fn(params, batch.obs, method="encode")
    predictions = state.apply_fn(params, latents, batch.action, tasks, method="predict")
    if objective is None:
        td_loss = latent_regression_loss(predictions, targets)
    else:
        td_loss = objective(predictions, targets)
    orthonormality = orthonormality_loss(latents)[0]
    total = td_loss + orthonormality_weight * orthonormality
    return total, (td_loss, orthonormality, jax.lax.stop_gradient(latents))


def compute_actor_loss(
    agent_state: TDJEPAState,
    batch: Transition,
    tasks: jax.Array,
    key: jax.Array,
    noise: float,
    noise_clip: float,
    pessimism: float,
    params: FrozenDict,
) -> tuple[jax.Array, PolicyAuxiliaries, jax.Array]:
    """-mean T_phi(phi(s), a, z)^T z at a = clip_noise(pi(phi(s), z)), phi and
    T_phi after their step and held constant; returns the loss, its metrics
    and the policy's mean action."""
    phi_state, actor = agent_state.critic_state, agent_state.actor_state
    latents = jax.lax.stop_gradient(
        phi_state.apply_fn(phi_state.params, batch.obs, method="encode")
    )
    mean = actor.apply(params, latents, tasks, method="from_latent").mean()
    actions = clipped_noise_action(
        mean, jax.random.normal(key, mean.shape), noise, noise_clip
    )
    predictions = phi_state.apply_fn(
        jax.lax.stop_gradient(phi_state.params),
        latents,
        actions,
        tasks,
        method="predict",
    )
    values = pessimistic_mean(jnp.sum(predictions * tasks, axis=-1), pessimism)
    loss = -jnp.mean(values)
    return loss, PolicyAuxiliaries(actor_loss=loss, value=jnp.mean(values)), mean


def update_targets(
    agent_state: TDJEPAState, encoder_tau: float, predictor_tau: float
) -> TDJEPAState:
    """Each encoder's and predictor's EMA target, at their own rates."""
    rates = {"encoder": encoder_tau, "predictor": predictor_tau}

    def soft_update(state: Optional[LoadedTrainState]) -> Optional[LoadedTrainState]:
        if state is None:
            return None
        target: FrozenDict[str, Any] = FrozenDict(
            path_aware_map(lambda path, _: rates[str(path[1])], state.params)
        )
        updated = jax.tree.map(
            lambda online, old, tau: optax.incremental_update(online, old, tau),
            state.params,
            state.target_params,
            target,
        )
        return state.replace(target_params=updated)

    return agent_state.replace(
        critic_state=soft_update(agent_state.critic_state),
        task_state=soft_update(agent_state.task_state),
    )
