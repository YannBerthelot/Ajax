"""Ensembles: independent copies of a network stacked on a leading axis.

The critics' ensemble (:class:`ajax.networks.networks.MultiCritic`) and
TD-MPC2's Q ensemble build their members the same way, with
:func:`stacked`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import flax.linen as nn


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


__all__ = ["stacked"]
