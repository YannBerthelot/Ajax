"""TD-JEPA (Bagatella, Pirotta, Touati, Lazaric and Tirinzoni, arXiv
2510.00739): zero-shot RL from reward-free transitions by temporal-difference
latent prediction.

A state encoder phi, a task encoder psi, predictors T_phi and T_psi and a
policy pi(phi(s), z) for every task vector z on the sphere are learned from
(s, a, s') alone. T_phi(phi(s), a, z) learns the successor features of psi
under pi_z, so T_phi(phi(s), a, z)^T z is pi_z's value for the reward
psi(s)^T z; at test time a reward's z is inferred by least squares on psi
(ajax.zero_shot). One update on a replay batch, in the order of the authors'
code (facebookresearch/td_jepa@840a745, agents/td_jepa/agent.py:191-256;
paper Alg. 1), each line one function below::

    z = sphere(N(0, I)), or with prob. p_goal sphere(psi(s'_perm))   sample_tasks
    a' = clip_noise(pi(phi-(s'), z))                                  bootstrap
    T_phi <- argmin |T_phi(phi(s), a, z) - psi-(s') - g T_phi-(phi-(s'), a', z)|^2
             + lambda_phi orthonormality(phi(s))          compute_representation_losses
    T_psi <- argmin |T_psi(psi(s), a, z) - phi-(s') - g T_psi-(psi-(s'), a', z)|^2
             + lambda_psi orthonormality(psi(s))
    pi    <- argmax T_phi(phi(s), clip_noise(pi(phi(s), z)), z)^T z   compute_actor_loss
    phi-, psi-, T- <- EMA                                             update_targets

phi and psi are trained by their own losses only; the actor reads phi after
its step and trains nothing else. Without a task encoder (``psi_architecture
=None``) phi is both, with one predictor: the paper's symmetric variant
(Sec. 3.1, Alg. 2). TD-JEPA trains offline only (train_offline): acting
needs a task vector, which the replay's rewards give an evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Any, ClassVar, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.core import FrozenDict
from flax.linen.initializers import orthogonal
from flax.traverse_util import path_aware_map

from ajax.agents import update_steps
from ajax.agents.families import GradientClipping, ReplayAgent, TrainContext
from ajax.agents.loop import LOOP_PHASES
from ajax.agents.recurrent import sample_replay
from ajax.environments.utils import get_state_action_shapes
from ajax.latent import BranchedPredictor, latent_td_loss, orthonormality_loss
from ajax.networks.distributions import Deterministic, clipped_noise_action
from ajax.networks.ensembles import pessimistic_mean, stacked
from ajax.networks.networks import Encoder
from ajax.networks.sharing import _borrow_encoder
from ajax.networks.utils import get_adam_tx
from ajax.random_keys import derive_key
from ajax.state import BaseAgentState, LoadedTrainState, Transition
from ajax.zero_shot import ReplayRewardTask, sample_task_vectors

#: torch's LayerNorm (epsilon 1e-5, two-pass variance), the reference's.
TORCH_LAYER_NORM = "layernorm(1e-5, two_pass=True)"


@dataclass(kw_only=True, eq=False, repr=False)
class TDJEPA(GradientClipping, ReplayAgent):
    """TD-JEPA: latent predictors of each task policy's successor features,
    and the policies, trained from reward-free transitions (the module's
    equations).

    Defaults are the authors' DeepMind Control configuration from
    proprioception (td_jepa@840a745, scripts/train/proprio/
    launch_td_jepa_dmc.py:14-59, agents/td_jepa/agent.py:22-40,
    nn_models.py): phi a linear map to 256 units on the sqrt(256) sphere;
    psi two 256-unit layers to 50 on the sqrt(50) sphere; each predictor
    two embeddings of 1024 then 512 units, a 1024-unit layer and a linear
    output, two of them averaged; the policy alike on phi(s), its mean tanh,
    acting with clipped noise of 0.2 (clip 0.3); Adam at 1e-4 (torch's eps
    1e-8); gamma 0.98, batch 1024, both orthonormality weights 0.1, EMA
    0.001, half the task vectors goals, no gradient clipping. Where the
    paper's Table 4 differs
    (2M steps, a 256-unit actor) the code is followed. Layers start
    orthogonal (gain 1, sqrt 2 in the predictors' ensemble), biases 0.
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

    def check(self) -> None:
        if not 0.0 <= self.goal_ratio <= 1.0:
            raise ValueError(
                f"TD-JEPA's goal_ratio is in [0, 1], got {self.goal_ratio}."
            )
        if self.n_predictors < 1:
            raise ValueError(
                f"TD-JEPA needs a predictor, got n_predictors={self.n_predictors}."
            )
        architectures = (self.phi_architecture, self.task_architecture())
        if any(a[-1] != "sphere" for a in architectures):
            raise ValueError(
                "TD-JEPA's encoders end on the sphere (the forward-backward"
                " networks'): end phi_architecture and psi_architecture with"
                f" 'sphere', got {architectures}."
            )

    def evaluation_options(self) -> dict[str, Any]:
        # The evaluation's task is the one whose rewards the replay holds.
        return {
            "command": ReplayRewardTask(
                self.buffer, self.task_features, self.inference_samples
            )
        }

    def task_architecture(self) -> tuple[str, ...]:
        """psi's layers: phi's in the symmetric variant."""
        return (
            self.phi_architecture
            if self.psi_architecture is None
            else self.psi_architecture
        )

    def init(self, key: jax.Array, context: TrainContext) -> TDJEPAState:
        """phi with T_phi, psi with T_psi (none in the symmetric variant),
        each with its EMA target, and the policy, which reads phi's copy."""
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
        phi_state = self.make_encoder_and_predictor(
            phi_key,
            (obs, action, task),
            self.phi_architecture,
            task_dim,
            self.phi_learning_rate,
        )
        psi_state = None
        if not symmetric:
            psi_state = self.make_encoder_and_predictor(
                psi_key,
                (obs, action, task),
                self.task_architecture(),
                output_width(self.phi_architecture),
                self.psi_learning_rate,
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
        actor_state = _borrow_encoder(
            LoadedTrainState.create(
                params=params,
                tx=get_adam_tx(self.actor_learning_rate, self.max_grad_norm, eps=1e-8),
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

    def make_encoder_and_predictor(
        self,
        key: jax.Array,
        inputs: tuple[jax.Array, ...],
        encoder_architecture: tuple[str, ...],
        prediction_dim: int,
        encoder_learning_rate: float,
    ) -> LoadedTrainState:
        """An encoder and its ensemble of predictors, each part on its own
        Adam (the reference's optimisers), with an EMA target."""
        network = EncoderAndPredictor(
            encoder_architecture,
            self.embedding_architecture,
            self.predictor_architecture,
            prediction_dim,
            self.n_predictors,
        )
        params: FrozenDict[str, Any] = FrozenDict(network.init(key, *inputs))
        rates = {
            "encoder": encoder_learning_rate,
            "predictor": self.predictor_learning_rate,
        }
        tx = optax.multi_transform(
            {
                part: get_adam_tx(rate, self.max_grad_norm, eps=1e-8)
                for part, rate in rates.items()
            },
            FrozenDict(path_aware_map(lambda path, _: path[1], params)),
        )
        return LoadedTrainState.create(
            params=params, tx=tx, apply_fn=network.apply, target_params=params
        )

    def task_features(
        self, agent_state: TDJEPAState, observations: jax.Array
    ) -> jax.Array:
        """psi(s), the task encoder a reward is regressed on."""
        state = task_encoder_state(agent_state)
        return state.apply_fn(state.params, observations, method="encode")

    def update(
        self, agent_state: TDJEPAState, context: TrainContext
    ) -> tuple[TDJEPAState, AuxiliaryLogs]:
        """One TD-JEPA update (the module's equations)."""
        step_key, agent_state = agent_state.get_keys_and_new_state()
        sample_key = derive_key(step_key, "replay_batch")
        task_key = derive_key(step_key, "training_tasks")
        next_key = derive_key(step_key, "next_actions")
        actor_key = derive_key(step_key, "policy_noise")
        batch, _ = sample_replay(agent_state, context.buffer, sample_key)
        tasks = sample_tasks(
            agent_state, batch, task_key, self.goal_ratio, self.whiten_goals
        )
        agent_state, representation = self.update_representations(
            agent_state, batch, tasks, next_key
        )
        actor_state, policy, _, metrics = update_steps.actor_step(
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
            agent_state.replace(
                actor_state=actor_state, n_updates=agent_state.n_updates + 1
            ),
            self.encoder_tau,
            self.predictor_tau,
        )
        return agent_state, AuxiliaryLogs(
            representation=representation, policy=policy, extensions=metrics
        )

    def update_representations(
        self,
        agent_state: TDJEPAState,
        batch: Transition,
        tasks: jax.Array,
        key: jax.Array,
    ) -> tuple[TDJEPAState, RepresentationAuxiliaries]:
        """phi and T_phi's step and psi and T_psi's, each on its own loss,
        from the state before either; then psi's covariance, on the batch's
        task features before the step."""
        discount = self.gamma * (1.0 - batch.terminated)
        next_actions = bootstrap_actions(
            agent_state, batch, tasks, key, self.action_noise, self.action_noise_clip
        )
        phi_state = agent_state.critic_state
        psi_state = task_encoder_state(agent_state)
        # Each predictor regresses on the other encoder's next latent.
        phi_target = compute_bootstrap(
            phi_state, psi_state, batch, next_actions, tasks, self.predictor_pessimism
        )
        phi_state, (phi_loss, phi_ortho, phi_latents) = update_steps.gradient_step(
            phi_state,
            partial(
                compute_representation_losses,
                phi_state,
                batch,
                tasks,
                phi_target,
                discount,
                self.phi_orthonormality,
            ),
        )[:2]
        psi_loss, psi_ortho, psi_latents = phi_loss * 0.0, phi_ortho * 0.0, phi_latents
        if agent_state.task_state is not None:
            psi_target = compute_bootstrap(
                psi_state,
                agent_state.critic_state,
                batch,
                next_actions,
                tasks,
                self.predictor_pessimism,
            )
            psi_state, (psi_loss, psi_ortho, psi_latents) = update_steps.gradient_step(
                psi_state,
                partial(
                    compute_representation_losses,
                    psi_state,
                    batch,
                    tasks,
                    psi_target,
                    discount,
                    self.psi_orthonormality,
                ),
            )[:2]
            agent_state = agent_state.replace(task_state=psi_state)
        covariance = 0.995 * agent_state.task_covariance + 0.005 * (
            psi_latents.T @ psi_latents / psi_latents.shape[0]
        )
        agent_state = agent_state.replace(
            critic_state=phi_state, task_covariance=covariance
        )
        return agent_state, RepresentationAuxiliaries(
            phi_loss=phi_loss,
            psi_loss=psi_loss,
            phi_orthonormality=phi_ortho,
            psi_orthonormality=psi_ortho,
            phi_norm=jnp.mean(jnp.linalg.norm(phi_latents, axis=-1)),
            task_norm=jnp.mean(jnp.linalg.norm(tasks, axis=-1)),
        )

    # The contract, unannotated (an annotation would make it a field).
    name = "TDJEPA"
    capabilities = frozenset({"actor", "discounted", "off_policy", "replay"})
    trains_online = False
    # psi-(s') is the predictor's target on every row, a termination's too.
    keeps_terminal_obs = True
    # Its losses are no critic's Bellman regression: the extensions' actor
    # terms reach it, the critic's do not.
    supported_extension_phases = LOOP_PHASES.union({"actor_loss"})
    sweepable: ClassVar[frozenset[str]] = frozenset()


# -- TD-JEPA's equations, in the order update calls them ---------------------
def task_encoder_state(agent_state: TDJEPAState) -> LoadedTrainState:
    """psi's train state: phi's in the symmetric variant."""
    task_state = agent_state.task_state
    return agent_state.critic_state if task_state is None else task_state


def sample_tasks(
    agent_state: TDJEPAState,
    batch: Transition,
    key: jax.Array,
    goal_ratio: float,
    whiten_goals: bool,
) -> jax.Array:
    """The batch's task vectors: uniform on the sphere or, with probability
    goal_ratio, another row's next state through the online task encoder
    (agent.py:156-171), whitened by the inverse of its running covariance
    when whiten_goals (the reference's scale_train_goals)."""
    state = task_encoder_state(agent_state)
    goals = jax.lax.stop_gradient(
        state.apply_fn(state.params, batch.next_obs, method="encode")
    )
    precision = None
    if whiten_goals:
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
    target state encoder's next latent (agent.py:300-304)."""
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
    state, the ensemble's pessimistic mean (agent.py:300-316)."""
    target_latent = other.apply_fn(other.target_params, batch.next_obs, method="encode")
    next_latent = state.apply_fn(state.target_params, batch.next_obs, method="encode")
    predictions = state.apply_fn(
        state.target_params, next_latent, next_actions, tasks, method="predict"
    )
    return target_latent, pessimistic_mean(predictions, pessimism)


def compute_representation_losses(
    state: LoadedTrainState,
    batch: Transition,
    tasks: jax.Array,
    target: tuple[jax.Array, jax.Array],
    discount: jax.Array,
    orthonormality_weight: float,
    params: FrozenDict,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """The latent TD loss of the predictor at (enc(s), a, z) and the
    encoder's orthonormality term (agent.py:318-334); returns the loss and
    (TD loss, orthonormality, the latents enc(s))."""
    latents = state.apply_fn(params, batch.obs, method="encode")
    predictions = state.apply_fn(params, latents, batch.action, tasks, method="predict")
    target_latent, bootstrap = target
    td_loss = latent_td_loss(predictions, target_latent, bootstrap, discount)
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
    T_phi after their step and held constant (agent.py:426-454); returns the
    loss, its metrics and the policy's mean action."""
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
    """Each encoder's and predictor's EMA target, at their own rates
    (agent.py:245-254)."""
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


def output_width(architecture: tuple[str, ...]) -> int:
    """The width of an architecture's last Dense layer."""
    return int(
        next(str(layer) for layer in reversed(architecture) if str(layer).isnumeric())
    )


# -- Networks ----------------------------------------------------------------
class SuccessorFeatures(nn.Module):
    """One member of a predictor: the latent read with the action and with
    the task vector (ajax.latent.BranchedPredictor), a hidden layer and a
    linear output, orthogonal at gain sqrt 2 as the reference's parallel
    layers (nn_models.py:60-76)."""

    embedding: tuple[str, ...]
    hidden: tuple[str, ...]
    features: int

    def setup(self) -> None:
        init = orthogonal(math.sqrt(2.0))
        self.net = BranchedPredictor(
            condition_embedding=Encoder(self.embedding, kernel_init=init),
            action_embedding=Encoder(self.embedding, kernel_init=init),
            trunk=Encoder(self.hidden, kernel_init=init),
            head=nn.Dense(self.features, kernel_init=init),
        )

    def __call__(
        self, latent: jax.Array, action: jax.Array, task: jax.Array
    ) -> jax.Array:
        return self.net(latent, action, task)


class EncoderAndPredictor(nn.Module):
    """An encoder (phi or psi) and its ensemble of predictors, which read
    its latent; parameters under ``encoder`` and ``predictor``."""

    encoder_architecture: tuple[str, ...]
    embedding: tuple[str, ...]
    hidden: tuple[str, ...]
    features: int
    members: int

    def setup(self) -> None:
        self.encoder = Encoder(self.encoder_architecture, kernel_init=orthogonal(1.0))
        self.predictor = stacked(SuccessorFeatures, self.members)(
            self.embedding, self.hidden, self.features
        )

    def encode(self, obs: jax.Array) -> jax.Array:
        return self.encoder(obs)

    def predict(
        self, latent: jax.Array, action: jax.Array, task: jax.Array
    ) -> jax.Array:
        return self.predictor(latent, action, task)

    def __call__(self, obs: jax.Array, action: jax.Array, task: jax.Array) -> jax.Array:
        return self.predict(self.encode(obs), action, task)


class TaskConditionedActor(nn.Module):
    """pi(phi(s), z): the policy on the state encoder's latent with the task
    vector, a tanh mean (nn_models.py:253-277). It reads an observation with
    the task vector appended, phi held constant: phi's parameters are the
    state encoder's, which the training loop copies here
    (LoadedTrainState.shared_params)."""

    encoder_architecture: tuple[str, ...]
    embedding: tuple[str, ...]
    hidden: tuple[str, ...]
    action_dim: int
    task_dim: int

    def setup(self) -> None:
        init = orthogonal(1.0)
        self.encoder = Encoder(self.encoder_architecture, kernel_init=init)
        self.policy = BranchedPredictor(
            condition_embedding=Encoder(self.embedding, kernel_init=init),
            action_embedding=Encoder(self.embedding, kernel_init=init),
            trunk=Encoder(self.hidden, kernel_init=init),
            head=nn.Dense(self.action_dim, kernel_init=init),
        )

    def from_latent(self, latent: jax.Array, task: jax.Array) -> Deterministic:
        return Deterministic(jnp.tanh(self.policy(latent, condition=task)))

    def __call__(self, obs_and_task: jax.Array) -> Deterministic:
        obs, task = (
            obs_and_task[..., : -self.task_dim],
            obs_and_task[..., -self.task_dim :],
        )
        return self.from_latent(jax.lax.stop_gradient(self.encoder(obs)), task)


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class TDJEPAState(BaseAgentState):
    """critic_state is phi with T_phi, task_state psi with T_psi (None in
    the symmetric variant), task_covariance psi's running second moment."""

    task_state: Optional[LoadedTrainState] = None
    task_covariance: jax.Array = struct.field(default_factory=lambda: jnp.eye(1))


@struct.dataclass
class RepresentationAuxiliaries:
    phi_loss: jax.Array
    psi_loss: jax.Array
    phi_orthonormality: jax.Array
    psi_orthonormality: jax.Array
    phi_norm: jax.Array
    task_norm: jax.Array


@struct.dataclass
class PolicyAuxiliaries:
    actor_loss: jax.Array
    value: jax.Array


@struct.dataclass
class AuxiliaryLogs:
    representation: RepresentationAuxiliaries
    policy: PolicyAuxiliaries
    extensions: dict
