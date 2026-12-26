"""Export a trained policy as a self-contained program, to act where Ajax is
not installed.

jax.export compiles the policy, its trained parameters included, to
StableHLO bytes. Any process with JAX loads them with
jax.export.deserialize and calls the result on observations; it needs
neither Ajax nor the agent's code.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any, Optional, Union

import jax
import jax.numpy as jnp
from jax import export

from ajax.environments.utils import get_state_action_shapes


def export_policy(
    agent: Any,
    agent_state: Any,
    path: Optional[Union[str, os.PathLike]] = None,
    seed_index: int = 0,
    platforms: Optional[Sequence[str]] = None,
) -> bytes:
    """The policy of seed seed_index of agent_state as serialised jax.export
    bytes, also written to path when one is given.

    The program maps a batch of observations, one row per environment and
    any number of rows, to the actions agent.predict gives for them, in the
    environment's units. platforms lists where it may run ("cpu", "cuda",
    "rocm", "tpu"); None means this machine's default backend.

    A policy that carries memory from one step to the next (a recurrent
    actor, a stateful expert or feature, a command, a world model's state)
    is refused: one call of the program has no carry to pass on."""
    if not hasattr(agent, "policy_parts"):
        raise TypeError(
            f"{type(agent).__name__} has no policy that export_policy can build."
        )
    policy = agent.policy(agent_state, seed_index)
    if policy.has_memory:
        raise ValueError(
            f"{agent.name}'s policy carries memory from one step to the next,"
            " which an exported program called once per step cannot carry;"
            " act with agent.policy(state) instead."
        )
    obs_shape, _ = get_state_action_shapes(agent.env_args.env)

    def act(observations: jax.Array) -> jax.Array:
        # As agent.predict acts: every row starts an episode, with nothing carried.
        action, _ = policy.act(observations, policy.reset(observations.shape[0]))
        return action

    # The batch dimension stays symbolic, so one program serves any batch size.
    (batch,) = export.symbolic_shape("batch")
    observations = jax.ShapeDtypeStruct((batch, *obs_shape), jnp.float32)
    exported = export.export(jax.jit(act), platforms=platforms)(observations)
    try:
        serialised = bytes(exported.serialize())
    except ImportError as error:
        # jax.export writes its bytes with flatbuffers, which JAX does not
        # install.
        raise ImportError(
            "export_policy needs flatbuffers here, which Ajax's export extra"
            f" installs: pip install 'ajax-rl[export]' ({error})"
        ) from error
    if path is not None:
        with open(path, "wb") as file:
            file.write(serialised)
    return serialised
