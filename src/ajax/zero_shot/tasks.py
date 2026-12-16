"""Task vectors: sampled for training, inferred from rewards for evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp

from ajax.buffers.utils import get_batch_from_buffer
from ajax.latent.normalisation import sphere
from ajax.random_keys import derive_key, split_by_index


def sample_task_vectors(
    key: jax.Array,
    goals: jax.Array,
    goal_ratio: float,
    goal_precision: Optional[jax.Array] = None,
) -> jax.Array:
    """A task vector per row of ``goals [B, d]``, on the sphere of radius
    ``sqrt(d)``: a uniform direction, or with probability ``goal_ratio`` the
    task feature of another row's next state, the encoded ``goals`` in a
    random order. With ``goal_precision [d, d]`` (the inverse of the task
    features' covariance) the goals are whitened by it first.

    The forward-backward agents' mixture (Touati, Rapin and Ollivier, ICLR
    2023), as TD-JEPA's code draws it (``facebookresearch/td_jepa@840a745``,
    ``agents/td_jepa/agent.py:156-171``): goals reach the states the data
    reaches, uniform directions the rest of the sphere.
    """
    batch, dim = goals.shape
    uniform = sphere(jax.random.normal(derive_key(key, "task_vectors"), (batch, dim)))
    order = jax.random.permutation(derive_key(key, "goal_order"), batch)
    shuffled = goals[order]
    if goal_precision is not None:
        shuffled = shuffled @ goal_precision
    use_goal = (
        jax.random.uniform(derive_key(key, "goal_choice"), (batch, 1)) < goal_ratio
    )
    return jnp.where(use_goal, sphere(shuffled), uniform)


def infer_task_from_rewards(features: jax.Array, rewards: jax.Array) -> jax.Array:
    """The task vector of a reward: ``argmin_z sum_i (rewards_i - features_i^T
    z)^2`` by least squares on ``features [N, d]``, the task features of the
    rewarded states, and ``rewards [N]``, projected on the sphere of radius
    ``sqrt(d)`` the policies were trained on (TD-JEPA, arXiv 2510.00739,
    Sec. 3.3; ``td_jepa@840a745``, ``agents/td_jepa/model.py:160-164``)."""
    solution = jnp.linalg.lstsq(features, rewards.reshape(-1))[0]
    return sphere(solution)


def reward_task_vector(features: jax.Array, rewards: jax.Array) -> jax.Array:
    """``z_r = E_rho[r(s) B(s)]``, the mean of ``rewards [N]`` times
    ``features [N, d]``, the backward embeddings of the rewarded states,
    drawn from the data distribution rho.

    The task vector of a reward under a forward-backward successor measure
    ``M^pi_z(s, a, ds') = F(s, a, z)^T B(s') rho(ds')`` (Touati and
    Ollivier, NeurIPS 2021, Theorem 2; Touati, Rapin and Ollivier, ICLR
    2023, Sec. 4): ``F(s, a, z)^T z_r`` is pi_z's Q-value for the reward
    ``r`` at the next state. Not projected: its scale is the reward's, which
    a value needs and a policy does not (:func:`infer_task_from_measure`).
    """
    return jnp.mean(rewards.reshape(-1, 1) * features, axis=0)


def infer_task_from_measure(features: jax.Array, rewards: jax.Array) -> jax.Array:
    """The policy's task vector of a reward under a forward-backward
    measure: :func:`reward_task_vector` projected on the sphere of radius
    ``sqrt(d)`` the policies were trained on, as the forward-backward
    agents' inference does (``facebookresearch/controllable_agent@5a9950b``,
    ``url_benchmark/agent/fb_ddpg.py:201-222``). The projection changes no
    policy's greedy action, only the scale ``F^T z`` is read at."""
    return sphere(reward_task_vector(features, rewards))


@dataclass(frozen=True)
class ReplayRewardTask:
    """An evaluation's task for a task-conditioned policy: the task vector of
    the rewards the replay holds, inferred (:func:`infer_task_from_rewards`)
    from ``n_samples`` rows drawn at each evaluation, as TD-JEPA's
    evaluation relabels 10,000 rows (``td_jepa@840a745``,
    ``evaluations/dmc.py:86-113``).

    The command :func:`ajax.evaluate.evaluate` takes: the actor reads each
    observation with the task vector appended, which stays the same through
    the episode. ``task_features(agent_state, next_obs) -> [N, d]`` is the
    agent's task encoder; the rows' rewards are those of reaching
    ``next_obs``. Rows are drawn with replacement, whole replay batches at a
    time, the first ``n_samples`` kept. ``infer(features, rewards)`` is the
    agent's inference: least squares (TD-JEPA) or the forward-backward
    measure's (:func:`infer_task_from_measure`).
    """

    buffer: Any
    task_features: Callable[[Any, jax.Array], jax.Array]
    n_samples: int = 10_000
    infer: Callable[[jax.Array, jax.Array], jax.Array] = infer_task_from_rewards

    def initial(self, agent_state: Any, num_episodes: int) -> jax.Array:
        key = derive_key(
            jax.random.fold_in(agent_state.eval_rng, agent_state.n_logs),
            "task_inference",
        )
        buffer_state = agent_state.collector_state.buffer_state

        def draw(draw_key: jax.Array) -> Any:
            return get_batch_from_buffer(self.buffer, buffer_state, draw_key)

        batch = jax.eval_shape(draw, key).reward.shape[0]
        draws = math.ceil(self.n_samples / batch)
        rows = jax.vmap(draw)(split_by_index(key, draws))
        next_obs = rows.next_obs.reshape(-1, rows.next_obs.shape[-1])[: self.n_samples]
        rewards = rows.reward.reshape(-1)[: self.n_samples]
        task = self.infer(self.task_features(agent_state, next_obs), rewards)
        return jnp.broadcast_to(task, (num_episodes, task.shape[-1]))

    def actor_input(self, obs: jax.Array, task: jax.Array) -> jax.Array:
        return jnp.concatenate([obs, task], axis=-1)

    def update(self, task: jax.Array, reward: jax.Array, done: jax.Array) -> jax.Array:
        del reward, done
        return task
