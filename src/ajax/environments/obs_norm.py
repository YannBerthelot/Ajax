"""Agent-side running observation normalization.

Lives inside ``CollectorState.obs_norm_info`` so stats are part of
``agent_state`` and thread through naturally. Normalization is applied
at every actor/critic ``apply_fn`` boundary; stats are updated only at
collection time (online interaction and BC dataset prep). The replay
buffer stores raw observations (their features included) so changing stats do not poison
old samples; we re-normalize at sample time.

Agent-side so that the statistics are the agent's, shipped with its policy,
and cover its observation features (``ajax.controller``), which the env never
sees: the env's columns and the normalised features; the raw features (an
expert's action) come last and stay raw.
"""

import dataclasses
from typing import Any, Optional, Tuple

import jax.numpy as jnp

from ajax.types import SweptNormalization
from ajax.utils import online_normalize
from ajax.wrappers import NormalizationInfo, init_norm_info

#: The floor under the variance a normaliser divides by (online_normalize's
#: eps): a constant column reads as 0, not as noise blown up.
VARIANCE_FLOOR = 1e-8


def normaliser_std(variance: jnp.ndarray) -> jnp.ndarray:
    """What a normaliser of this variance divides by, at run time and in
    cloning, whose inputs the actor must read again at run time."""
    return jnp.sqrt(variance + VARIANCE_FLOOR)


def seeded_obs_norm(
    mean: jnp.ndarray, std: jnp.ndarray, n_samples: int
) -> NormalizationInfo:
    """Agent-side statistics of n_samples rows, which read as dividing by std
    (:func:`normaliser_std`'s, as cloning trained on them)."""
    var = jnp.maximum(std**2 - VARIANCE_FLOOR, 0.0).reshape(1, -1)
    return NormalizationInfo(
        count=jnp.full((1, 1), float(n_samples)),
        mean=mean.reshape(1, -1),
        mean_2=var * n_samples,
        var=var,
        returns=None,
    )


def init_agent_obs_norm(
    obs_dim: int,
    clip: Optional[float] = None,
    swept: Optional[SweptNormalization] = None,
) -> NormalizationInfo:
    """Initialise running stats for an obs vector of size ``obs_dim``.

    Stats are stored with leading shape 1 (not ``n_envs``): online_normalize
    reduces the per-env axis on every update so all envs would share the
    same scalar stats anyway, and ``apply_obs_norm`` only needs the
    per-feature mean/var. The size-1 leading axis preserves broadcasting
    against batched obs ``(*, obs_dim)`` while saving an n_envs× memory
    factor on every checkpoint and vmap broadcast. clip bounds the
    observations normalised with them (update_obs_norm, normalized_obs);
    swept, a sweep member's reading, takes its place.
    """
    stats = init_norm_info(batch_size=1, obs_shape=(obs_dim,))
    return dataclasses.replace(stats, clip=clip, swept=swept)


def _covered(obs: jnp.ndarray, info: NormalizationInfo) -> tuple:
    """``obs``'s leading columns, which ``info``'s statistics cover, and the
    raw features after them (None when there are none)."""
    span = info.mean.shape[-1]
    if obs.shape[-1] == span:
        return obs, None
    return obs[..., :span], obs[..., span:]


def _joined(normalised: jnp.ndarray, raw: Optional[jnp.ndarray]) -> jnp.ndarray:
    return normalised if raw is None else jnp.concatenate([normalised, raw], -1)


def _clipped(normalised: jnp.ndarray, clip: Any, raw_columns: int) -> jnp.ndarray:
    """normalised clipped to +-clip, as baselines' VecNormalize clips its
    observations (vec_normalize.py, clipob=10), but the env's leading raw
    columns, which normalisation leaves as they are."""
    if clip is None:
        return normalised
    kept = jnp.clip(normalised[..., raw_columns:], -clip, clip)
    return jnp.concatenate([normalised[..., :raw_columns], kept], -1)


def _as_read(
    obs: jnp.ndarray,
    normalised: jnp.ndarray,
    raw: Optional[jnp.ndarray],
    info: NormalizationInfo,
    raw_columns: int,
) -> jnp.ndarray:
    """obs as the networks read it: the columns the statistics cover
    (normalised) clipped, the raw features after them (raw) as they are; a
    sweep member's swept reading may keep obs as it is instead."""
    if info.swept is None:
        return _joined(_clipped(normalised, info.clip, raw_columns), raw)
    read = _joined(_clipped(normalised, info.swept.clip, raw_columns), raw)
    return jnp.where(info.swept.applied, read, obs.astype(read.dtype))


def update_obs_norm(
    obs: jnp.ndarray, info: Optional[NormalizationInfo], raw_columns: int = 0
) -> Tuple[jnp.ndarray, Optional[NormalizationInfo]]:
    """Update running stats with ``obs`` and return (normalized_obs, new_info).

    ``obs`` shape: ``(n_envs, obs_dim)``. When ``info is None`` the call is
    a no-op (returns input unchanged) so call sites can stay unconditional.
    The leading ``raw_columns`` stay raw (see ``online_normalize``), as do
    the raw features after the columns the statistics cover.
    """
    if info is None:
        return obs, None
    own, raw = _covered(obs, info)
    new_obs, count, mean, mean_2, var = online_normalize(
        own,
        info.count,
        info.mean,
        info.mean_2,
        train=True,
        nan_safe=False,
        raw_columns=raw_columns,
    )
    new_info = NormalizationInfo(
        count=count,
        mean=mean,
        mean_2=mean_2,
        var=var,
        returns=info.returns,
        clip=info.clip,
        swept=info.swept,
    )
    return _as_read(obs, new_obs, raw, info, raw_columns), new_info


def normalized_obs(
    obs: jnp.ndarray, info: Optional[NormalizationInfo], raw_columns: int = 0
) -> jnp.ndarray:
    """``obs`` normalised with the statistics ``info``, not updated, as
    :func:`update_obs_norm` normalises (``online_normalize``): the frozen
    statistics of an on-policy agent's evaluation and of its final and
    reset observations. ``info`` None: ``obs`` as it is."""
    if info is None:
        return obs
    own, raw = _covered(obs, info)
    normalised = online_normalize(
        own,
        info.count,
        info.mean,
        info.mean_2,
        train=False,
        nan_safe=False,
        raw_columns=raw_columns,
    )[0]
    return _as_read(obs, normalised, raw, info, raw_columns)


def mirror_obs_norm(agent_state: Any, stats: Optional[NormalizationInfo]) -> Any:
    """agent_state with stats mirrored on every network reading observations,
    which apply them: its actor, its critics and, where it has one apart from
    them, its state value (IQL's)."""
    names = ["actor_state", "critic_state"]
    if getattr(agent_state, "value_state", None) is not None:
        names.append("value_state")
    networks = (getattr(agent_state, name) for name in names)
    mirrored = (network.replace(obs_norm_info=stats) for network in networks)
    return agent_state.replace(**dict(zip(names, mirrored, strict=True)))


def apply_obs_norm(obs: jnp.ndarray, info: Optional[NormalizationInfo]) -> jnp.ndarray:
    """Normalize ``obs`` using existing stats (no update). Used at every
    actor/critic ``apply_fn`` site that consumes obs sampled from the
    buffer or carried by the eval scan, so stats updates stay localised
    to the collection sites. Falls back to raw obs while the running
    stats are still empty (count == 0), avoiding a divide-by-≈0 at
    step 1 before any update.

    The statistics cover the leading columns: the env's and the normalised
    features'; what follows stays raw: a raw feature (an expert's action)
    and a critic's action, already in action
    units, as the env's ``raw_columns`` keep a PID's terms raw."""
    if info is None or info.var is None:
        return obs
    count_total = jnp.sum(info.count)
    std = normaliser_std(info.var)
    own, appended = obs[..., : info.mean.shape[-1]], obs[..., info.mean.shape[-1] :]
    normalized = jnp.where(count_total > 0, (own - info.mean) / std, own)
    read = jnp.concatenate([normalized, appended], axis=-1)
    if info.swept is None:
        return read
    return jnp.where(info.swept.applied, read, obs.astype(read.dtype))
