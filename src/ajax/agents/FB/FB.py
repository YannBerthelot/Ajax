"""Forward-backward representations (Touati and Ollivier, NeurIPS 2021;
Touati, Rapin and Ollivier, ICLR 2023): zero-shot RL from reward-free
transitions.

For every task vector z on the sphere, F(s, a, z)^T B(s') rho(ds') models
the successor measure M^pi_z(s, a, ds') of the policy pi_z, the discounted
visits from (s, a) to s' counted from the next state on, rho the data's
state distribution. For any reward r, z_r = E_rho[r(s) B(s)] then gives
pi_z's values F(s, a, z)^T z_r, and pi(s, z) is trained greedy on
F(s, a, z)^T z, so pi at sphere(z_r) is the reward's policy
(ajax.zero_shot.infer_task_from_measure). One update on a replay batch, in
the order of the authors' code, each line one function below::

    z = sphere(N(0, I)), or with prob. p_goal sphere(B(s_perm))   sample_tasks
    a' = clip_noise(pi(s', z))                                    bootstrap_actions
    M- = min_k F-_k(s', a', z) B-(s'_j)^T                         compute_target_measure
    F, B <- argmin sum_k [ 1/2 mean_{i!=j} (F_k(s_i, a_i, z_i)^T B(s'_j) - g_i M-_ij)^2
                           - mean_i F_k(s_i, a_i, z_i)^T B(s'_i) ]
            + lambda (mean_{i!=j} (B(s'_i)^T B(s'_j))^2 - 2 mean_i |B(s'_i)|^2)
                                                                  compute_measure_loss
    pi   <- argmax min_k F_k(s, clip_noise(pi(s, z)), z)^T z      compute_actor_loss
    F-, B- <- EMA                                                 update_targets

The measure loss is the ICLR paper's Eq. 41, the sample form of its Eq. 8,
with s' ~ rho read off the batch's other next states; the last term pushes
E_rho[B B^T] towards the identity. The policy's loss is the ICLR 2023
paper's Eq. 43. The actor reads F after F's step and trains nothing else.
FB trains offline only (train_offline): acting needs a task vector, which
the replay's rewards give an evaluation.

Three options, off by default and added by Ajax, train F's members apart,
so that their disagreement measures the uncertainty about F:
share_forward_embeddings False gives each member a whole network of its own,
ensemble_target makes each member regress on the members' mean or on its own
target network's measure, and forward_prior_scale adds a fixed random prior
to each member (Osband, Aslanides and Cassirer, NeurIPS 2018). A fourth,
actor_members, leaves the last members out of the policy's objective, so
that they value actions chosen on the others' errors only (the double
estimator, van Hasselt, NeurIPS 2010). A fifth, conservative_budget,
adds VC-FB's penalty (Jeen, Bewley and Cullen, NeurIPS 2024) to the
measure loss, its weight alpha a Lagrange multiplier that holds the penalty
near the budget::

    P = sum_k mean_i [ logsumexp_j F_k(s_i, a_j, z_i)^T z_i - F_k(s_i, a_i, z_i)^T z_i ]
    F, B <- argmin L_FB + alpha P                       compute_conservative_penalty
    alpha <- Adam step on -alpha (P - budget) / 2       step_conservative_alpha

with a_j 6 uniform actions, 2 of the policy at s and 2 at s', and 2 copies
of the data's a_i, as the authors' code draws them. B stays one,
shared: FB is identified up to a rotation of its task vectors, so only
members read against one B disagree in a common basis, as in Armengol Urpí,
Vlastelica, Martius and Coros's ensemble of F for exploration (RLJ, RLC
2025).

The networks are in networks.py; what FB shares with other agents (its
declarations, checks and metrics) is in wiring.py; docs/algorithms/fb.md
gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Optional, cast

import jax
import jax.numpy as jnp
import optax
from flax.core import FrozenDict
from flax.traverse_util import path_aware_map

from ajax.agents import update_steps
from ajax.agents.families import TrainContext
from ajax.agents.FB.networks import ForwardBackward, task_policy
from ajax.agents.FB.wiring import (
    AuxiliaryLogs,
    FBState,
    FBWiring,
    MeasureAuxiliaries,
    PolicyAuxiliaries,
)
from ajax.agents.recurrent import sample_replay
from ajax.agents.temperature import create_alpha_train_state
from ajax.environments.utils import get_state_action_shapes
from ajax.latent import orthonormality_loss
from ajax.networks.distributions import clipped_noise_action
from ajax.networks.ensembles import bootstrap_value
from ajax.networks.utils import TORCH_LAYER_NORM, get_adam_tx, output_width
from ajax.networks.values import add_prior
from ajax.random_keys import derive_key, fold_index
from ajax.state import BaseAgentState, LoadedTrainState, Transition
from ajax.zero_shot import (
    infer_task_from_measure,
    reward_task_vector,
    sample_task_vectors,
)


@dataclass(kw_only=True, eq=False, repr=False)
class FB(FBWiring):
    """Forward-backward: a successor measure F^T B and a policy for every
    task vector, trained from reward-free transitions (the module's
    equations). The defaults are the ICLR 2023 paper's (its Table 1) and
    its code's on DeepMind Control (sources in docs/algorithms/fb.md).

    A trained state's networks are read with backward,
    forward and task_actions, and a reward given at states with
    reward_vector (its z_r, for values) and infer_task (its
    policy's z).

    Args:
        backward_architecture: The network B; its output width is the task
            vectors' width.
        embedding_architecture: F's and the policy's two input embeddings,
            of the observation with the action (the policy: alone) and with
            the task vector.
        forward_architecture: The hidden layers of each member of F, after
            the two embeddings.
        actor_architecture: The policy's layers after the embeddings.
        n_forward: Members of F. By default they share F's embeddings
            (share_forward_embeddings) and the target measure and the
            policy's value take the members' minimum (ensemble_target).
        share_forward_embeddings: Whether F's members share its two
            embeddings (the paper's); False gives each member a whole
            network of its own, initialised apart. B stays shared. Ajax's
            option.
        ensemble_target: What each member of F regresses on: "min", the
            target members' minimum measure (the paper's); "mean", their
            mean, one target for all; "own", member k its own target
            network's measure. The policy maximises the members' minimum
            under "min", their mean otherwise, as SAC's ensemble_target.
            Ajax's option.
        forward_prior_scale: Each member of F's randomized prior (Osband,
            Aslanides and Cassirer, NeurIPS 2018): a fixed network of F's
            architecture, each member initialised apart, whose output times
            this scale is added to the member's, online, in the target and
            in the readers alike. Never trained. 0: no prior. Ajax's
            option.
        actor_members: How many of F's members, the first ones, the policy
            maximises (their minimum or mean, as ensemble_target says); the
            others train as before but never enter the policy's loss. 0:
            every member. Ajax's option.
        conservative_budget: VC-FB's budget tau (Jeen, Bewley and Cullen,
            NeurIPS 2024; 50 on ExORL, their Table 4): F and B also
            minimise alpha times the penalty, which pushes F's values
            down at actions off the data and up at the data's, and alpha,
            from 1, rises while the penalty exceeds the budget and falls
            below it (Adam at forward_learning_rate, the authors' rate).
            None: no penalty (FB's).
        forward_learning_rate: Adam step size of F.
        backward_learning_rate: Adam step size of B.
        actor_learning_rate: Adam step size of the policy.
        orthonormality: Weight of B's orthonormality term.
        tau: EMA rate of the target F and B.
        goal_ratio: Share of the training task vectors taken from B at the
            batch's states, in another order; the rest are uniform on the
            sphere.
        action_noise: Scale of the Gaussian noise on the policy's actions in
            training.
        action_noise_clip: Clip of that noise.
        inference_samples: Replay rows an evaluation infers its task vector
            from.
    """

    backward_architecture: tuple[str, ...] = (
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
    forward_architecture: tuple[str, ...] = ("1024", "relu")
    actor_architecture: tuple[str, ...] = ("1024", "relu")
    n_forward: int = 2
    share_forward_embeddings: bool = True
    ensemble_target: str = "min"
    forward_prior_scale: float = 0.0
    actor_members: int = 0
    conservative_budget: Optional[float] = None
    forward_learning_rate: float = 1e-4
    backward_learning_rate: float = 1e-4
    actor_learning_rate: float = 1e-4
    gamma: float = 0.98
    orthonormality: float = 1.0
    tau: float = 0.01
    goal_ratio: float = 0.5
    action_noise: float = 0.2
    action_noise_clip: float = 0.3
    inference_samples: int = 10_000
    buffer_size: int = 5_000_000
    batch_size: int = 1024
    learning_starts: int = 0

    def init(self, key: jax.Array, context: TrainContext) -> BaseAgentState:
        """F and B in one train state, each on its own Adam (the critic's
        extension settings reach F's), with their EMA target and F's prior,
        if it has one; and the policy."""
        networks_key = derive_key(key, "networks")
        obs_shape, action_shape = get_state_action_shapes(context.env_args.env)
        obs = jnp.zeros((1, *obs_shape))
        action = jnp.zeros((1, *action_shape))
        task_dim = output_width(self.backward_architecture)
        task = jnp.zeros((1, task_dim))
        settings = context.extensions.optimizer_settings()
        own = {"max_grad_norm": self.max_grad_norm, "eps": self.adam_eps}

        network = ForwardBackward(
            self.backward_architecture,
            self.embedding_architecture,
            self.forward_architecture,
            task_dim,
            self.n_forward,
            self.share_forward_embeddings,
        )
        fb_key = derive_key(networks_key, "forward_backward")
        params: FrozenDict[str, Any] = FrozenDict(
            network.init(fb_key, obs, action, task)
        )
        # F's members lead every array of forward_map only when they share no
        # embedding (shared embeddings are one network's): only then is F's
        # optimiser laid out as an ensemble's, for the members a program
        # trains at once (moments_by_size).
        layout = (
            {}
            if self.share_forward_embeddings
            else {"ensemble": True, "members": context.members_at_once}
        )
        parts = {
            "forward_map": {
                "learning_rate": self.forward_learning_rate,
                **own,
                **layout,
                **settings.get("critic", {}),
            },
            "backward_map": {"learning_rate": self.backward_learning_rate, **own},
        }
        tx = optax.multi_transform(
            {part: get_adam_tx(**options) for part, options in parts.items()},
            FrozenDict(path_aware_map(lambda path, _: path[1], params)),
        )
        critic_state = LoadedTrainState.create(
            params=params, tx=tx, apply_fn=network.apply, target_params=params
        )
        if self.forward_prior_scale:
            # F's variables alone, drawn on a branch of their own: every
            # other draw is as without a prior.
            prior = network.init(
                derive_key(networks_key, "critic_prior"),
                obs,
                action,
                task,
                method="forward",
            )
            critic_state = critic_state.replace(
                prior_variables=FrozenDict(prior),
                prior_scale=self.forward_prior_scale,
            )

        actor = task_policy(
            self.embedding_architecture,
            self.actor_architecture,
            action_shape[-1],
            task_dim,
        )
        actor_key = derive_key(networks_key, "task_policy")
        actor_params: FrozenDict[str, Any] = FrozenDict(
            actor.init(actor_key, jnp.concatenate([obs, task], -1))
        )
        actor_tx = get_adam_tx(
            **{
                "learning_rate": self.actor_learning_rate,
                **own,
                **settings.get("actor", {}),
            }
        )
        actor_state = LoadedTrainState.create(
            params=actor_params,
            tx=actor_tx,
            apply_fn=actor.apply,
            target_params=actor_params,
        )
        base = {
            "rng": derive_key(key, "updates"),
            "eval_rng": derive_key(key, "evaluation"),
            "actor_state": actor_state,
            "critic_state": critic_state,
            "collector_state": context.make_collector(derive_key(key, "collection")),
        }
        if self.conservative_budget is None:
            return BaseAgentState(**base)
        return FBState(
            **base,
            conservative_alpha=create_alpha_train_state(
                self.forward_learning_rate, alpha_init=1.0
            ),
        )

    def update(
        self, agent_state: BaseAgentState, context: TrainContext
    ) -> tuple[BaseAgentState, AuxiliaryLogs]:
        """One forward-backward update (the module's equations)."""
        step_key, agent_state = agent_state.get_keys_and_new_state()
        actor_key = derive_key(step_key, "policy_noise")
        batch, _ = sample_replay(
            agent_state, context.buffer, derive_key(step_key, "replay_batch")
        )
        tasks = sample_tasks(
            agent_state,
            batch,
            derive_key(step_key, "training_tasks"),
            self.goal_ratio,
        )
        next_actions = bootstrap_actions(
            agent_state,
            batch,
            tasks,
            derive_key(step_key, "next_actions"),
            self.action_noise,
            self.action_noise_clip,
        )
        fb_state = agent_state.critic_state
        target = compute_target_measure(
            fb_state, batch, tasks, next_actions, self.ensemble_target
        )
        conservative = None
        if self.conservative_budget is not None:
            conservative = (
                conservative_actions(
                    agent_state,
                    batch,
                    tasks,
                    derive_key(step_key, "conservative_actions"),
                    self.action_noise,
                    self.action_noise_clip,
                ),
                conservative_alpha(cast(FBState, agent_state).conservative_alpha),
            )
        fb_state, measure = update_steps.gradient_step(
            fb_state,
            partial(
                compute_measure_loss,
                fb_state,
                batch,
                tasks,
                target,
                self.gamma * (1.0 - batch.terminated),
                self.orthonormality,
                conservative=conservative,
            ),
        )[:2]
        agent_state = agent_state.replace(critic_state=fb_state)
        if self.conservative_budget is not None:
            agent_state = agent_state.replace(
                conservative_alpha=step_conservative_alpha(
                    cast(FBState, agent_state).conservative_alpha,
                    measure.conservative_penalty,
                    self.conservative_budget,
                )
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
                ensemble_target=self.ensemble_target,
                actor_members=self.actor_members,
            ),
            context.extensions,
            actor_key,
            context.total_timesteps,
            batch,
            fb_state,
        )
        agent_state = update_targets(
            agent_state.replace(n_updates=agent_state.n_updates + 1),
            self.tau,
        )
        return agent_state, AuxiliaryLogs(
            measure=measure, policy=policy, extensions=metrics
        )

    # -- A trained state's networks, on any batch ----------------------------
    def backward(
        self, agent_state: BaseAgentState, observations: jax.Array
    ) -> jax.Array:
        """B(s) [N, d] at observations [N, obs_dim]: the task features a
        reward's task vector averages. These readers take one seed's state:
        train_offline's holds its seeds on a leading axis, a single seed's
        too (take one with jax.tree.map(lambda x: x[i], state), or map a
        reader over them with jax.vmap)."""
        fb = agent_state.critic_state
        return fb.apply_fn(fb.params, observations, method="backward")

    def forward(
        self,
        agent_state: BaseAgentState,
        observations: jax.Array,
        actions: jax.Array,
        tasks: jax.Array,
    ) -> jax.Array:
        """F(s, a, z) [n_forward, N, d], each member's, its prior included
        (forward_prior_scale), at observations [N, obs_dim], actions
        [N, action_dim] (the policy's scale, in [-1, 1]) and task vectors
        tasks [N, d]. F(s, a, z)^T z_r is pi_z's value for the reward of
        z_r (reward_vector), counted from the next state on; the
        agent's own estimate is the members' minimum (their mean unless
        ensemble_target is "min")."""
        fb = agent_state.critic_state
        return forward_measure(fb, fb.params, observations, actions, tasks)

    def task_actions(
        self, agent_state: BaseAgentState, observations: jax.Array, tasks: jax.Array
    ) -> jax.Array:
        """pi(s, z) [N, action_dim]: the policy's action at observations
        [N, obs_dim] for task vectors tasks [N, d], with no noise, in
        [-1, 1]."""
        actor = agent_state.actor_state
        return actor.apply(
            actor.params, observations, tasks, method="from_latent"
        ).mean()

    def reward_vector(
        self,
        agent_state: BaseAgentState,
        observations: jax.Array,
        rewards: jax.Array,
    ) -> jax.Array:
        """z_r = mean_i rewards_i B(observations_i) [d], the task vector of
        the reward given by rewards [N] at observations [N, obs_dim], states
        drawn from the data (ajax.zero_shot.reward_task_vector). Unprojected:
        F(s, a, z)^T z_r is a value in the reward's units."""
        return reward_task_vector(self.backward(agent_state, observations), rewards)

    def infer_task(
        self,
        agent_state: BaseAgentState,
        observations: jax.Array,
        rewards: jax.Array,
    ) -> jax.Array:
        """The task vector [d] whose policy pi(s, z) is the reward's:
        reward_vector on the sphere of radius sqrt(d)
        (ajax.zero_shot.infer_task_from_measure)."""
        return infer_task_from_measure(
            self.backward(agent_state, observations), rewards
        )


# -- FB's equations, in the order update calls them --------------------------
def sample_tasks(
    agent_state: BaseAgentState, batch: Transition, key: jax.Array, goal_ratio: float
) -> jax.Array:
    """The batch's task vectors: uniform on the sphere or, with probability
    goal_ratio, B at another row's state (the online B, no gradient)."""
    fb = agent_state.critic_state
    goals = fb.apply_fn(fb.params, batch.obs, method="backward")
    return sample_task_vectors(key, jax.lax.stop_gradient(goals), goal_ratio)


def bootstrap_actions(
    agent_state: BaseAgentState,
    batch: Transition,
    tasks: jax.Array,
    key: jax.Array,
    noise: float,
    noise_clip: float,
) -> jax.Array:
    """a' = clip_noise(pi(s', z)): the policy, as it is now, at the next
    states."""
    actor = agent_state.actor_state
    mean = actor.apply(actor.params, batch.next_obs, tasks, method="from_latent").mean()
    standard = jax.random.normal(key, mean.shape)
    return jax.lax.stop_gradient(
        clipped_noise_action(mean, standard, noise, noise_clip)
    )


def forward_measure(
    state: LoadedTrainState,
    params: Any,
    obs: jax.Array,
    action: jax.Array,
    task: jax.Array,
) -> jax.Array:
    """F(s, a, z) [n_forward, ..., d] at params (online or target), each
    member's randomized prior added, if F has one."""

    def forward(variables: Any) -> jax.Array:
        return state.apply_fn(variables, obs, action, task, method="forward")

    return add_prior(state, forward, forward(params))


def compute_target_measure(
    state: LoadedTrainState,
    batch: Transition,
    tasks: jax.Array,
    next_actions: jax.Array,
    ensemble_target: str = "min",
) -> jax.Array:
    """M-_ij = min_k F-_k(s'_i, a'_i, z_i)^T B-(s'_j) [B, B]: the target
    networks' measure from row i's next state to row j's. ensemble_target
    replaces the minimum by the members' mean ("mean") or keeps each
    member's own, [n_forward, B, B] ("own")."""
    target = state.target_params
    forward = forward_measure(state, target, batch.next_obs, next_actions, tasks)
    backward = state.apply_fn(target, batch.next_obs, method="backward")
    return jax.lax.stop_gradient(bootstrap_value(forward @ backward.T, ensemble_target))


def compute_measure_loss(
    state: LoadedTrainState,
    batch: Transition,
    tasks: jax.Array,
    target: jax.Array,
    discount: jax.Array,
    orthonormality_weight: float,
    params: FrozenDict,
    *,
    conservative: Optional[tuple[jax.Array, jax.Array]] = None,
) -> tuple[jax.Array, MeasureAuxiliaries]:
    """The measure loss of every member of F against target ([B, B], or one
    per member, [n_forward, B, B]; row i's discount, discount [B, 1], zero
    at a termination) and B's orthonormality term, weighted, plus alpha
    times VC-FB's penalty when conservative gives the sampled actions and
    alpha; returns the loss and its metrics.

    Over the batch's next states, M_k = F_k B^T [B, B] counts row i's
    visits to row j's state: its diagonal, the state row i reached, is the
    one-step visit the loss raises; off the diagonal, the other rows' states
    stand for s' ~ rho in the squared TD error. The orthonormality term is
    the sample form of |E_rho[B B^T] - I|^2 up to a constant: twice
    ajax.latent.orthonormality_loss."""
    forward = forward_measure(state, params, batch.obs, batch.action, tasks)
    backward = state.apply_fn(params, batch.next_obs, method="backward")
    measure = forward @ backward.T
    rows = measure.shape[-1]
    off = 1.0 - jnp.eye(rows, dtype=measure.dtype)
    errors = jnp.square(measure - discount * target) * off
    off_diagonal = 0.5 * jnp.sum(jnp.sum(errors, axis=(-2, -1)) / jnp.sum(off))
    diagonal = -jnp.sum(jnp.mean(jnp.diagonal(measure, axis1=-2, axis2=-1), axis=-1))
    orthonormality = 2.0 * orthonormality_loss(backward)[0]
    loss = off_diagonal + diagonal + orthonormality_weight * orthonormality
    penalty = alpha = jnp.zeros(())
    if conservative is not None:
        sampled, alpha = conservative
        data_values = jnp.sum(forward * tasks, axis=-1)
        penalty = compute_conservative_penalty(
            state, params, batch, tasks, sampled, data_values
        )
        loss = loss + alpha * penalty
    return loss, MeasureAuxiliaries(
        fb_loss=off_diagonal + diagonal,
        fb_diagonal=diagonal,
        fb_off_diagonal=off_diagonal,
        orthonormality=orthonormality,
        backward_norm=jnp.mean(jnp.linalg.norm(backward, axis=-1)),
        task_norm=jnp.mean(jnp.linalg.norm(tasks, axis=-1)),
        conservative_penalty=penalty,
        conservative_alpha=alpha,
    )


#: VC-FB's actions per state, as the authors' code draws them
#: (enjeeneer/zero-shot-rl, agents/cfb: total_action_samples 12,
#: ood_action_weight 0.5): uniform ones, the policy's at s and at s', and
#: copies of the data's action. The paper's Eq. 16-17 draws 3 of each of the
#: first three kinds, weighted by their densities; the code has no weights.
CONSERVATIVE_DRAWS = {"uniform": 6, "policy": 2, "next_policy": 2, "data": 2}
#: The cap on the multiplier, the authors' clamp.
MAX_CONSERVATIVE_ALPHA = 1e6


def conservative_actions(
    agent_state: BaseAgentState,
    batch: Transition,
    tasks: jax.Array,
    key: jax.Array,
    noise: float,
    noise_clip: float,
) -> jax.Array:
    """VC-FB's actions off the data, [10, B, A], held constant: 6 uniform
    in [-1, 1], then 2 of the policy at s and 2 at s', each with the
    policy's training noise, all at the row's task vector."""
    actor = agent_state.actor_state
    rows, width = batch.action.shape
    shapes = {kind: (n, rows, width) for kind, n in CONSERVATIVE_DRAWS.items()}
    keys = {kind: fold_index(key, index) for index, kind in enumerate(shapes)}

    def noisy(obs: jax.Array, kind: str) -> jax.Array:
        mean = actor.apply(actor.params, obs, tasks, method="from_latent").mean()
        standard = jax.random.normal(keys[kind], shapes[kind])
        return clipped_noise_action(mean, standard, noise, noise_clip)

    uniform = jax.random.uniform(
        keys["uniform"], shapes["uniform"], minval=-1.0, maxval=1.0
    )
    drawn = [uniform, noisy(batch.obs, "policy"), noisy(batch.next_obs, "next_policy")]
    return jax.lax.stop_gradient(jnp.concatenate(drawn, axis=0))


def compute_conservative_penalty(
    state: LoadedTrainState,
    params: Any,
    batch: Transition,
    tasks: jax.Array,
    sampled: jax.Array,
    data_values: jax.Array,
) -> jax.Array:
    """VC-FB's penalty (Jeen, Bewley and Cullen, NeurIPS 2024, Eq. 11, in
    the authors' code's form): sum_k mean_i [logsumexp_j F_k(s_i, a_j,
    z_i)^T z_i - F_k(s_i, a_i, z_i)^T z_i], the a_j the sampled actions [n,
    B, A] and copies of the data's a_i, whose values data_values [n_forward,
    B] gives; each member's penalty, summed, not the members' minimum."""
    n, rows, width = sampled.shape

    def tiled(x: jax.Array) -> jax.Array:
        return jnp.broadcast_to(x, (n, *x.shape)).reshape(n * rows, -1)

    forward = forward_measure(
        state, params, tiled(batch.obs), sampled.reshape(n * rows, width), tiled(tasks)
    )
    values = jnp.sum(forward * tiled(tasks), axis=-1).reshape(-1, n, rows)
    copies = jnp.broadcast_to(
        data_values[:, None], (values.shape[0], CONSERVATIVE_DRAWS["data"], rows)
    )
    scored = jnp.concatenate([values, copies], axis=1)
    peaks = jax.scipy.special.logsumexp(scored, axis=1)
    return jnp.sum(jnp.mean(peaks, axis=-1) - jnp.mean(data_values, axis=-1))


def conservative_alpha(alpha_state: Any) -> jax.Array:
    """VC-FB's multiplier, exp(log_alpha) capped at MAX_CONSERVATIVE_ALPHA."""
    return jnp.minimum(jnp.exp(alpha_state.params["log_alpha"]), MAX_CONSERVATIVE_ALPHA)


def step_conservative_alpha(alpha_state: Any, penalty: jax.Array, budget: float) -> Any:
    """One Adam step of log_alpha on -alpha (penalty - budget) / 2, the
    authors' code's loss: alpha rises while the penalty exceeds the budget
    and falls below it. The authors step alpha before F, on the same
    penalty; here F's step reads alpha from before this step, one update
    behind, a change of about the dual rate (1e-4) in log_alpha."""

    def loss(params: Any) -> jax.Array:
        alpha = jnp.minimum(jnp.exp(params["log_alpha"]), MAX_CONSERVATIVE_ALPHA)
        return -0.5 * alpha * (jax.lax.stop_gradient(penalty) - budget)

    return alpha_state.apply_gradients(grads=jax.grad(loss)(alpha_state.params))


def compute_actor_loss(
    agent_state: BaseAgentState,
    batch: Transition,
    tasks: jax.Array,
    key: jax.Array,
    noise: float,
    noise_clip: float,
    params: FrozenDict,
    *,
    ensemble_target: str = "min",
    actor_members: int = 0,
) -> tuple[jax.Array, PolicyAuxiliaries, jax.Array]:
    """-mean min_k F_k(s, a, z)^T z at a = clip_noise(pi(s, z)), F after its
    step and held constant (the members' mean in place of the minimum
    unless ensemble_target is "min"; k over the first actor_members members,
    every member if 0); returns the loss, its metrics and the policy's mean
    action."""
    fb, actor = agent_state.critic_state, agent_state.actor_state
    mean = actor.apply(params, batch.obs, tasks, method="from_latent").mean()
    actions = clipped_noise_action(
        mean, jax.random.normal(key, mean.shape), noise, noise_clip
    )
    forward = forward_measure(
        fb, jax.lax.stop_gradient(fb.params), batch.obs, actions, tasks
    )
    members = jnp.sum(forward * tasks, axis=-1)[: actor_members or None]
    reduce = jnp.min if ensemble_target == "min" else jnp.mean
    values = reduce(members, axis=0)
    loss = -jnp.mean(values)
    return loss, PolicyAuxiliaries(actor_loss=loss, value=jnp.mean(values)), mean


def update_targets(agent_state: BaseAgentState, tau: float) -> BaseAgentState:
    """F's and B's EMA targets."""
    return update_steps.update_target_networks(agent_state, tau)
