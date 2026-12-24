"""Ensembles: independent copies of a network stacked on a leading axis.

The critics' ensemble (:class:`ajax.networks.networks.MultiCritic`) and
TD-MPC2's Q ensemble build their members the same way, with
:func:`stacked`; :func:`pessimistic_mean` reduces an ensemble's outputs, and
:func:`bootstrap_value` its target networks' values to what each member
bootstraps from.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import flax.linen as nn
import jax
import jax.numpy as jnp


def stacked(
    member: type[nn.Module],
    size: int,
    *,
    in_axes: Any = None,
    split_dropout: bool = False,
    methods: Optional[Sequence[str]] = None,
) -> Any:
    """``member``'s class made into ``size`` independent copies stacked on a
    leading axis, a flax module class taking ``member``'s arguments.

    Every copy is initialised from its own key, and its parameters, batch
    statistics and captured intermediates sit on the leading axis. The inputs
    are broadcast to every copy unless ``in_axes`` maps one over the copies
    (a recurrent critic's carry), and the outputs are stacked on axis 0.
    ``split_dropout`` gives each copy its own dropout mask, as
    ``torch.vmap(randomness='different')`` does; otherwise the copies share
    one. ``methods`` are the member's methods mapped over the copies
    (``__call__`` alone when None).
    """
    return nn.vmap(
        member,
        variable_axes={"params": 0, "batch_stats": 0, "intermediates": 0},
        split_rngs={"params": True, "dropout": split_dropout},
        in_axes=in_axes,
        out_axes=0,
        axis_size=size,
        methods=methods,
    )


#: What an ensemble's members may bootstrap from (SAC's and FB's
#: ensemble_target).
ENSEMBLE_TARGETS = ("min", "mean", "own")


def bootstrap_value(values: jax.Array, ensemble_target: str) -> jax.Array:
    """The target networks' values, members first, reduced to what the
    members bootstrap from: their minimum ("min"), their mean, one value for
    all ("mean"), or each member's own ("own", the members kept on the
    leading axis)."""
    if ensemble_target == "own":
        return values
    if ensemble_target == "mean":
        return jnp.mean(values, axis=0)
    return jnp.min(values, axis=0, keepdims=False)


def pessimistic_mean(values: jax.Array, penalty: float = 0.0) -> jax.Array:
    """The members' mean less ``penalty`` times their mean pairwise distance,
    over the leading (member) axis::

        mean_i v_i - penalty * sum_{i != j} |v_i - v_j| / (n^2 - n)

    ``penalty`` 0 is the plain mean, the forward-backward and TD-JEPA
    defaults (``facebookresearch/td_jepa@840a745``,
    ``agents/td_jepa/agent.py:456-471``).
    """
    members = values.shape[0]
    mean = jnp.mean(values, axis=0)
    if penalty == 0.0 or members < 2:
        return mean
    distances = jnp.abs(values[None] - values[:, None])
    spread = jnp.sum(distances, axis=(0, 1)) / (members * members - members)
    return mean - penalty * spread


__all__ = ["ENSEMBLE_TARGETS", "bootstrap_value", "pessimistic_mean", "stacked"]
