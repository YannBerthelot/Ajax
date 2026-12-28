"""An output head with state of its own (Extension.critic_head), PopArt's shape
(van Hasselt et al., NeurIPS 2016): one raw output n, Q = scale * n + shift,
and the loss on n against the normalised target (y - shift) / scale.

Contract, from the phase's docstring (ajax.extensions.base), not from the code:

* every reader of Q decodes the network's raw outputs with the head held on
  the critic's train state, reading the head's own state;
* the critics' loss is the head's, on the raw outputs;
* a post_update that replaces the head's state on the train state reaches
  every reader afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

import ajax
from ajax.agents.critics import compute_mean_critic_loss
from ajax.extensions.base import Extension
from ajax.networks.values import predict_value

#: float32 sums of a few terms of order 1.
ROUNDING = 1e-5


@struct.dataclass
class AffineHead:
    scale: jax.Array
    shift: jax.Array
    outputs: int = struct.field(pytree_node=False, default=1)

    def decode(self, raw: jax.Array) -> jax.Array:
        return self.scale * raw[..., 0] + self.shift

    def loss(self, raw: jax.Array, y: jax.Array) -> jax.Array:
        return (raw[..., 0] - (y - self.shift) / self.scale) ** 2


@dataclass(frozen=True)
class Affine(Extension):
    """Q = 2 n + 3, its shift set to 7 after each update."""

    name: str = "affine_head"

    def critic_head(self) -> AffineHead:
        return AffineHead(jnp.float32(2.0), jnp.float32(3.0))

    def post_update(self, agent_state: Any, ext_state: Any, context: Any) -> Any:
        critic = agent_state.critic_state
        head = critic.critic_head.replace(
            shift=jnp.full_like(critic.critic_head.shift, 7.0)
        )
        return agent_state.replace(
            critic_state=critic.replace(critic_head=head)
        ), ext_state


def _sac() -> Any:
    small = ("16", "relu")
    return ajax.SAC(
        "Pendulum-v1",
        learning_starts=8,
        batch_size=8,
        actor_architecture=small,
        critic_architecture=small,
        extensions=(Affine(),),
    )


def _rows() -> tuple[jax.Array, jax.Array, jax.Array]:
    keys = jax.random.split(jax.random.PRNGKey(1), 3)
    obs = jax.random.normal(keys[0], (8, 3))
    actions = jnp.tanh(jax.random.normal(keys[1], (8, 1)))
    return obs, actions, jax.random.normal(keys[2], (8, 1))


def test_readers_and_the_loss_read_the_heads_own_state() -> None:
    """Catches a reader of Q seeing the raw output instead of scale * n +
    shift, or the critics regressing Q by its mean squared error instead of
    the head's loss on n."""
    agent = _sac()
    _, context = agent.make_context(1)
    critic = agent.init(jax.random.PRNGKey(0), context=context).critic_state
    obs, actions, y = _rows()
    x = jnp.concatenate([obs, actions], -1)
    n = np.asarray(predict_value(critic, critic.params, x, quantiles=True))
    q = predict_value(critic, critic.params, x)
    np.testing.assert_allclose(q, 2.0 * n + 3.0, rtol=ROUNDING, atol=ROUNDING)
    expected = np.mean((n[..., 0] - (np.asarray(y[:, 0]) - 3.0) / 2.0) ** 2)
    loss = compute_mean_critic_loss(critic.params, critic, obs, actions, y)[0]
    np.testing.assert_allclose(loss, expected, rtol=ROUNDING)


def test_a_head_state_set_in_post_update_reaches_every_reader() -> None:
    """Catches the head kept static on the train state, or the training
    loop dropping the head that post_update returned: readers would keep
    reading the initial shift of 3 instead of 7."""
    agent = _sac()
    state = agent.train(seed=0, n_timesteps=16, logging_config=None)[0]
    critic = jax.tree.map(lambda leaf: leaf[0], state.critic_state)
    obs, actions, _ = _rows()
    x = jnp.concatenate([obs, actions], -1)
    n = np.asarray(predict_value(critic, critic.params, x, quantiles=True))
    q = predict_value(critic, critic.params, x)
    np.testing.assert_allclose(q, 2.0 * n + 7.0, rtol=ROUNDING, atol=ROUNDING)
