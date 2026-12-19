"""Pluggable memory (recurrent) modules for actor/critic networks.

Every memory architecture unifies behind one interface, operating on
time-major sequences ``(T, B, features)`` with per-step reset flags
``(T, B)``:

- ``init_carry(config, rng, batch_size) -> carry`` returns the recurrent
  state as a pytree (always a tuple with one entry per layer).
- ``__call__(carry, x, resets) -> (new_carry, y)`` runs the cell over the
  whole sequence, isolating episodes wherever ``resets[t]`` is set, and
  returns the final carry plus the per-step outputs ``(T, B, hidden)``.

Step-wise inference (collection, evaluation) is the same code path with
``T=1``, so training and acting can never diverge. The step-vs-sequence
equivalence tests in ``tests/networks/test_memory.py`` are the acceptance
harness for every kind.

Carries are zero at initialization for every supported kind; callers rely
on this to build fresh carries with ``zeros_carry_like`` (e.g. at eval
time or for replayed sequences).

Kinds and their compute/memory profile:

- ``"gru"`` / ``"lstm"``: ``nn.scan`` over the classic cells — sequential
  in T, carry is O(hidden) per env.
- ``"transformer"``: sliding-window causal self-attention. Training runs
  FULL PARALLEL attention over the chunk (no scan) with an episode-segment
  mask; acting keeps a rolling cache of the last ``window - 1`` embeddings
  per layer, so per-step memory is O(window * hidden) and constant in
  episode length. With ``cache_keys_values`` the cache holds each layer's
  keys and values instead, for a carry that never outlives its parameters
  (see :class:`MemoryCell`).
- ``"mamba"``: selective state-space (S6-style) block. Training runs a
  parallel ``associative_scan`` over T; the carry is the SSM state plus a
  small causal-conv tail — RNN-sized memory with transformer-like training
  parallelism.

The transformer and mamba outputs end with a LayerNorm, as their references'
pre-norm stacks do; the GRU and LSTM outputs are the cells' own.
"""

import dataclasses
import functools
from collections.abc import Mapping
from dataclasses import dataclass
from math import prod, sqrt
from typing import Any, Optional, Union

import flax.linen as nn
import jax
import jax.numpy as jnp

Carry = Any

_RNN_CELL_CLASSES = {
    "gru": nn.GRUCell,
    "lstm": nn.OptimizedLSTMCell,
}
MEMORY_KINDS = ("gru", "lstm", "transformer", "mamba")
# The initialisations each kind can start from (MemoryConfig.init).
MEMORY_INITS = {
    "gru": ("flax", "stacked_orthogonal"),
    "lstm": ("flax", "stacked_orthogonal"),
    "transformer": ("flax", "gpt2", "nanogpt"),
    "mamba": ("flax", "mamba"),
}
_GATES = {"gru": 3, "lstm": 4}
#: A memory's width where neither the config nor the agent sets one.
DEFAULT_HIDDEN_SIZE = 64


@dataclass(frozen=True)
class MemoryConfig:
    """Single-hyperparameter surface for adding memory to any network.

    Frozen (hashable) so it can be a Flax module field and a jit-static
    argument. ``kind`` selects the architecture; everything else has a
    sane default. Kind-specific knobs are ignored by the other kinds.
    """

    kind: str = "gru"
    # The memory's width; None: the agent's reference width
    # (with_reference_defaults), DEFAULT_HIDDEN_SIZE for an agent without one.
    hidden_size: Optional[int] = None
    num_layers: int = 1
    # Recompute activations in the backward pass instead of storing them;
    # trades compute for memory on long sequences.
    gradient_checkpoint: bool = False
    # transformer: attention span (a step attends to itself and the
    # window-1 preceding steps of the same episode) and head count.
    window: int = 32
    num_heads: int = 4
    # mamba: SSM state size, causal-conv width, inner-width multiplier.
    d_state: int = 16
    d_conv: int = 4
    expand: int = 2
    # transformer, mamba: end with the final LayerNorm their references
    # have. False rebuilds the network Ajax had before it, only to restore
    # a checkpoint saved then (ajax.checkpoint names it); to be removed once
    # none remains (CLAUDE.md, refactoring rule 10: expand, then contract).
    final_norm: bool = True
    # The block's initialisation, one of MEMORY_INITS[kind]; None is "flax",
    # flax's defaults: lecun_normal kernels, orthogonal recurrent kernels
    # per gate, zero biases, and mamba's step-size bias -3. The others are
    # references' (gate_block_orthogonal, _dense_init, _dt_bias_init).
    init: Optional[str] = None
    # transformer: biases in the attention and MLP layers and the LayerNorms
    # (nanoGPT's config.bias); the input embedding keeps its own either way,
    # as nanoGPT's wte does.
    bias: bool = True
    # transformer, mamba: the LayerNorms' epsilon. flax's 1e-6 by default;
    # GPT-2, nanoGPT and Mamba use torch's 1e-5.
    layer_norm_epsilon: float = 1e-6
    # transformer: the MLP's hidden width, in multiples of hidden_size
    # (GPT-2 and nanoGPT: 4).
    mlp_ratio: int = 2
    # transformer: the MLP's GELU, flax's tanh approximation (True) or the
    # exact erf form (False) of torch's nn.GELU() default, which nanoGPT and
    # the in-context controller's reference use.
    gelu_approximate: bool = True

    def __post_init__(self):
        if self.kind not in MEMORY_KINDS:
            raise ValueError(
                f"Unknown memory kind '{self.kind}', expected one of {MEMORY_KINDS}"
            )
        if self.init is not None and self.init not in MEMORY_INITS[self.kind]:
            raise ValueError(
                f"init {self.init!r} does not apply to kind {self.kind!r},"
                f" expected one of {MEMORY_INITS[self.kind]}"
            )
        if self.hidden_size is not None and self.hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {self.hidden_size}")
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.layer_norm_epsilon <= 0:
            raise ValueError(
                f"layer_norm_epsilon must be positive, got {self.layer_norm_epsilon}"
            )
        if self.mlp_ratio < 1:
            raise ValueError(f"mlp_ratio must be >= 1, got {self.mlp_ratio}")
        if self.kind == "transformer":
            if self.window < 1:
                raise ValueError(f"window must be >= 1, got {self.window}")
            if self.width % self.num_heads != 0:
                raise ValueError(
                    "hidden_size must be divisible by num_heads, got"
                    f" {self.width} and {self.num_heads}"
                )
        if self.kind == "mamba":
            if self.d_state < 1 or self.d_conv < 1 or self.expand < 1:
                raise ValueError(
                    "d_state, d_conv and expand must be >= 1, got"
                    f" {self.d_state}, {self.d_conv}, {self.expand}"
                )

    @property
    def width(self) -> int:
        """The memory's width: hidden_size, or the default where unset."""
        return DEFAULT_HIDDEN_SIZE if self.hidden_size is None else self.hidden_size

    @property
    def ends_normalised(self) -> bool:
        """Whether the cell's output leaves a final LayerNorm."""
        return self.final_norm and self.kind in ("transformer", "mamba")


def parse_memory_config(
    memory: Optional[Union[MemoryConfig, dict]],
) -> Optional[MemoryConfig]:
    """Coerce user input (None | MemoryConfig | dict) into a MemoryConfig."""
    if memory is None or isinstance(memory, MemoryConfig):
        return memory
    if isinstance(memory, dict):
        return MemoryConfig(**memory)
    raise TypeError(
        f"memory must be None, a MemoryConfig or a dict, got {type(memory)}"
    )


def with_default_init(
    memory: Optional[MemoryConfig], inits: Mapping[str, str]
) -> Optional[MemoryConfig]:
    """``memory`` with ``init`` set to ``inits[memory.kind]`` when unset: an
    agent's reference initialisation, which an explicit ``init`` overrides.
    A kind ``inits`` does not name keeps flax's."""
    return with_reference_defaults(memory, inits)


def with_reference_defaults(
    memory: Optional[MemoryConfig],
    inits: Mapping[str, str],
    hidden_size: Optional[int] = None,
) -> Optional[MemoryConfig]:
    """``memory`` with an agent's reference settings where it leaves them
    unset: ``init`` from ``inits[memory.kind]`` (a kind ``inits`` does not
    name keeps flax's) and ``hidden_size``."""
    if memory is None:
        return memory
    if memory.init is None and memory.kind in inits:
        memory = dataclasses.replace(memory, init=inits[memory.kind])
    if memory.hidden_size is None and hidden_size is not None:
        memory = dataclasses.replace(memory, hidden_size=hidden_size)
    return memory


def init_carry(
    config: MemoryConfig,
    rng: jax.Array,
    batch_size: int,
    cache_keys_values: bool = False,
) -> Carry:
    """Fresh (all-zero) carry for ``config``: a tuple with one entry per
    layer. Shapes are derived from the config alone — no params needed.
    ``cache_keys_values``: a transformer's carry for a MemoryCell caching
    keys and values (see MemoryCell)."""
    B, H = batch_size, config.width
    if cache_keys_values and config.kind != "transformer":
        raise ValueError(
            f"Only a transformer memory caches keys and values, not {config.kind!r}."
        )
    if cache_keys_values:
        cache_len = config.window - 1
        return tuple(
            (
                jnp.zeros((B, cache_len, H)),  # cached keys
                jnp.zeros((B, cache_len, H)),  # cached values
                jnp.zeros((B, cache_len), dtype=bool),  # validity flags
            )
            for _ in range(config.num_layers)
        )
    if config.kind in _RNN_CELL_CLASSES:
        cell = _RNN_CELL_CLASSES[config.kind](features=H, parent=None)
        return tuple(
            cell.initialize_carry(rng, (B, H)) for _ in range(config.num_layers)
        )
    if config.kind == "transformer":
        cache_len = config.window - 1
        return tuple(
            (
                jnp.zeros((B, cache_len, H)),  # cached layer inputs
                jnp.zeros((B, cache_len), dtype=bool),  # validity flags
            )
            for _ in range(config.num_layers)
        )
    # mamba
    d_inner = config.expand * H
    return tuple(
        (
            jnp.zeros((B, config.d_conv - 1, d_inner)),  # causal-conv tail
            jnp.zeros((B, d_inner, config.d_state)),  # SSM state
        )
        for _ in range(config.num_layers)
    )


def zeros_carry_like(carry: Carry, batch_size: int, batch_axis: int = 0) -> Carry:
    """Fresh carry with the batch dimension resized to ``batch_size``.

    Valid because every supported cell initializes its carry to zeros.
    ``batch_axis`` is 0 for a single network's carry and 1 for an
    ensemble's stacked carry (leading ``(num_critics,)`` axis).
    """

    def zeros(leaf):
        shape = list(leaf.shape)
        shape[batch_axis] = batch_size
        return jnp.zeros(tuple(shape), leaf.dtype)

    return jax.tree.map(zeros, carry)


def flatten_carry(carry: Carry) -> jax.Array:
    """Pack a carry pytree into one ``(batch, D)`` float array.

    Used to write per-step actor carries into the replay buffer
    (R2D2-style stored-state replay): flashbax schemas hold flat arrays,
    not pytrees. Every leaf keeps its leading batch axis; the trailing
    dims are flattened and concatenated in ``jax.tree`` leaf order.
    Reversible via :func:`unflatten_carry` given any same-structure
    template. Bool leaves (e.g. the transformer cache's validity flags)
    are cast to float and recovered by dtype from the template.
    """
    leaves = jax.tree.leaves(carry)
    batch = leaves[0].shape[0]
    return jnp.concatenate(
        [leaf.reshape(batch, -1).astype(jnp.float32) for leaf in leaves],
        axis=-1,
    )


def unflatten_carry(flat: jax.Array, template: Carry) -> Carry:
    """Inverse of :func:`flatten_carry`.

    ``template`` supplies the pytree structure, per-leaf trailing shapes
    and dtypes (e.g. from :func:`zeros_carry_like` with the right batch
    size); ``flat`` is ``(batch, D)`` with the same leaf order.
    """
    leaves, treedef = jax.tree.flatten(template)
    batch = flat.shape[0]
    out, offset = [], 0
    for leaf in leaves:
        size = int(prod(leaf.shape[1:]))
        chunk = flat[:, offset : offset + size]
        out.append(chunk.reshape(batch, *leaf.shape[1:]).astype(leaf.dtype))
        offset += size
    return jax.tree.unflatten(treedef, out)


def flat_carry_dim(config: MemoryConfig) -> int:
    """Width D of :func:`flatten_carry`'s output for ``config`` (per env)."""
    carry = init_carry(config, jax.random.PRNGKey(0), 1)
    return int(flatten_carry(carry).shape[-1])


def tree_where_reset(resets: jax.Array, fresh: Any, tree: Any) -> Any:
    """``tree`` with ``fresh`` in every batch entry where ``resets`` is set:
    a recurrent carry, or a stateful expert's state, restarting with its
    episode. ``resets`` has shape (B,) (or (B, 1)); every leaf leads with
    the batch axis."""
    resets = resets.reshape((resets.shape[0],)).astype(bool)

    def select(fresh_leaf, leaf):
        mask = resets.reshape((-1,) + (1,) * (leaf.ndim - 1))
        return jnp.where(mask, fresh_leaf, leaf)

    return jax.tree.map(select, fresh, tree)


def gate_block_orthogonal(n_gates: int) -> nn.initializers.Initializer:
    """One gate's kernel as torch's ``nn.init.orthogonal_`` leaves it on a
    GRU's or LSTM's stacked ``(n_gates * H, fan_in)`` weight: a ``(fan_in,
    H)`` block of a random orthogonal ``(fan_in, n_gates * H)`` matrix, of
    std 1/sqrt(max(n_gates * H, fan_in)). Ni et al. start every GRU and LSTM
    weight so, with zero biases (pomdp-baselines @e7c19c3
    policies/models/recurrent_actor.py:70-74, recurrent_critic.py:64-68;
    Memory-RL @c9b8b39 policies/seq_models/rnn_vanilla.py:23-31), where
    flax's per-gate kernels have std 1/sqrt(fan_in) (lecun_normal) and
    1/sqrt(H) (orthogonal). Each gate draws its own matrix, so the gates
    are independent, where torch's are jointly orthogonal."""
    orthogonal = nn.initializers.orthogonal()

    def init(key: jax.Array, shape: Any, dtype: Any = jnp.float32) -> jax.Array:
        fan_in, features = shape
        return orthogonal(key, (fan_in, n_gates * features), dtype)[:, :features]

    return init


def _dense_init(config: MemoryConfig, residual: bool = False) -> Any:
    """A transformer Dense layer's kernel init. "gpt2": normal(0.02) on every
    layer, as Memory-RL's GPT-2 (@c9b8b39
    policies/seq_models/trajectory_gpt2.py:378-389, transformers'
    _init_weights). "nanogpt": the same with the ``residual`` projections
    (attn_out, mlp_down) at 0.02/sqrt(2 num_layers), GPT-2's scaling as
    in-context-controller @7eb094c has it (transformer_onestep.py:162-166,
    :189-195). "flax": nn.Dense's default."""
    if config.init == "nanogpt" and residual:
        return nn.initializers.normal(0.02 / sqrt(2 * config.num_layers))
    if config.init in ("gpt2", "nanogpt"):
        return nn.initializers.normal(0.02)
    return nn.initializers.lecun_normal()


def _dt_bias_init(config: MemoryConfig) -> Any:
    """Mamba's step-size bias. "mamba": softplus(bias) = dt, log-uniform in
    [1e-3, 0.1] per channel, as Mamba's mamba_simple.py draws it (copied in
    decision-mamba @35f9944 gym/models/layers.py:88-92, :148-153; the
    original is not on disk; its 1e-4 floor never binds at these bounds).
    Its dt_proj kernel bound, dt_rank^-0.5, is a low-rank projection's,
    which this dt_proj is not, so the kernel keeps lecun_normal. "flax": a
    constant -3, softplus 0.049."""
    if config.init != "mamba":
        return nn.initializers.constant(-3.0)

    def init(key: jax.Array, shape: Any, dtype: Any = jnp.float32) -> jax.Array:
        dt = jnp.exp(jax.random.uniform(key, shape, dtype, jnp.log(1e-3), jnp.log(0.1)))
        return dt + jnp.log(-jnp.expm1(-dt))  # softplus^-1(dt)

    return init


def _segment_ids(resets: jax.Array) -> jax.Array:
    """Episode segment ids along time: seg[t] counts the resets at or
    before t, so seg==0 means 'still the episode the carry belongs to'."""
    return jnp.cumsum(resets.astype(jnp.int32), axis=0)


class _RecurrentCore(nn.Module):
    """GRU/LSTM: reset-aware ``nn.scan`` over the classic cells."""

    config: MemoryConfig

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x, resets):
        fresh = init_carry(self.config, jax.random.PRNGKey(0), x.shape[0])
        carry = tree_where_reset(resets, fresh, carry)

        cell_cls = _RNN_CELL_CLASSES[self.config.kind]
        if self.config.gradient_checkpoint:
            cell_cls = nn.remat(cell_cls)
        inits = {}
        if self.config.init == "stacked_orthogonal":
            block = gate_block_orthogonal(_GATES[self.config.kind])
            inits = {"kernel_init": block, "recurrent_kernel_init": block}

        new_carry = []
        hidden = x
        for layer in range(self.config.num_layers):
            cell = cell_cls(
                features=self.config.width,
                name=f"{self.config.kind}_{layer}",
                **inits,
            )
            layer_carry, hidden = cell(carry[layer], hidden)
            new_carry.append(layer_carry)
        return tuple(new_carry), hidden


class _TransformerCore(nn.Module):
    """Sliding-window causal self-attention: a pre-LN transformer.

    As GPT-2 (openai/gpt-2, ``src/model.py``) and Xiong et al. 2020
    (arXiv:2002.04745, Pre-LN): a LayerNorm on each sublayer's input, plain
    residual adds, and a final LayerNorm (``ln_f``) on the output, which
    keeps the stream's scale, growing with depth, out of the heads. GTrXL
    (Parisotto et al. 2020, arXiv:1910.06764) instead gates its residuals
    and describes no final norm; this core does not gate. By default its
    LayerNorms keep flax's epsilon, 1e-6, where the references use 1e-5, and
    its MLP is 2x wide where GPT-2's is 4x; ``layer_norm_epsilon`` and
    ``mlp_ratio`` take the references' values. Busetto et al.'s contextual
    controller (buswayne/in-context-controller at 7eb094ce17), which
    ``APG.contextual_controller`` builds on this core with ``bias=False``,
    leaves the bias out of its attention and MLP layers and its LayerNorms,
    ``ln_f`` included: ``transformer_onestep.py:33`` normalises with epsilon
    1e-5, ``:44-46`` and ``:93-95`` build its Linears with
    ``bias=config.bias``, ``:156`` builds ``ln_f`` the same way, and
    ``train_onestep_lin_CL.py:103`` defaults ``--bias`` to False.

    Per layer the carry holds the last ``window - 1`` layer INPUTS and
    their validity flags (with ``cache_keys_values``, their keys and values
    instead; see MemoryCell); a step attends to itself plus up to window-1
    predecessors from the same episode. Sequence mode concatenates the
    cache in front of the chunk and runs one parallel attention with a
    (causal ∧ windowed ∧ same-episode) mask — no scan — so step-by-step
    and full-sequence execution are numerically identical. A learned
    relative-distance bias replaces absolute positions, which keeps the
    computation shift-invariant (required for streaming equivalence).
    """

    config: MemoryConfig
    cache_keys_values: bool = False

    @nn.compact
    def __call__(self, carry, x, resets):
        cfg = self.config
        T, B = x.shape[:2]
        H, W, n_heads = cfg.width, cfg.window, cfg.num_heads
        head_dim = H // n_heads
        cache_len = W - 1

        resets = resets.reshape((T, B)).astype(bool)
        seg = _segment_ids(resets)  # (T, B)
        seg_bt = jnp.swapaxes(seg, 0, 1)  # (B, T)

        dense = functools.partial(nn.Dense, kernel_init=_dense_init(cfg))
        hidden = dense(H, name="embed")(x)  # (T, B, H)
        layer_dense = functools.partial(dense, use_bias=cfg.bias)
        layer_norm = functools.partial(
            nn.LayerNorm, epsilon=cfg.layer_norm_epsilon, use_bias=cfg.bias
        )

        # Query position t / key position p masks, key stream = cache ++ chunk.
        t_idx = jnp.arange(T)
        # sequence-key part: causal, windowed, same episode
        dist_seq = t_idx[:, None] - t_idx[None, :]  # (T, T)
        seq_ok = (dist_seq >= 0) & (dist_seq < W)  # causal + window
        same_ep = seg_bt[:, :, None] == seg_bt[:, None, :]  # (B, T, T)
        mask_seq = seq_ok[None] & same_ep  # (B, T, T)
        # cache-key part: position p = j - cache_len, so dist = t - j + cache_len
        j_idx = jnp.arange(cache_len)
        dist_cache = t_idx[:, None] + cache_len - j_idx[None, :]  # (T, C)
        cache_in_window = dist_cache < W  # dist >= 1 always
        no_reset_yet = seg_bt == 0  # (B, T): cache is same-episode only then

        new_carry = []
        for layer in range(cfg.num_layers):
            h_bt = jnp.swapaxes(hidden, 0, 1)  # (B, T, H) — layer input
            norm = layer_norm(name=f"ln_attn_{layer}")
            query_layer = layer_dense(H, name=f"q_{layer}")
            key_layer = layer_dense(H, name=f"k_{layer}")
            value_layer = layer_dense(H, name=f"v_{layer}")
            if self.cache_keys_values:
                # Only the chunk's rows are normalised and projected; the
                # cached rows' keys and values were computed when they came.
                cached_keys, cached_values, valid = carry[layer]
                normed = norm(h_bt)
                q = query_layer(normed)
                k = jnp.concatenate([cached_keys, key_layer(normed)], axis=1)
                v = jnp.concatenate([cached_values, value_layer(normed)], axis=1)
                cached_rows = (k, v)
            else:
                cache, valid = carry[layer]  # (B, C, H), (B, C)
                stream = jnp.concatenate([cache, h_bt], axis=1)  # (B, C+T, H)
                normed = norm(stream)
                q = query_layer(normed[:, cache_len:])
                k = key_layer(normed)
                v = value_layer(normed)
                cached_rows = (stream,)
            q = q.reshape(B, T, n_heads, head_dim)
            k = k.reshape(B, cache_len + T, n_heads, head_dim)
            v = v.reshape(B, cache_len + T, n_heads, head_dim)

            logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(head_dim)
            # learned relative-distance bias, dist in [0, W-1]
            rel_bias = self.param(
                f"rel_bias_{layer}", nn.initializers.zeros, (n_heads, W)
            )
            dist_all = jnp.concatenate([dist_cache, dist_seq], axis=1)  # (T, C+T)
            dist_clipped = jnp.clip(dist_all, 0, W - 1)
            logits = logits + rel_bias[:, dist_clipped][None]  # (B, h, T, C+T)

            mask_cache = (
                valid[:, None, :]  # (B, 1, C)
                & no_reset_yet[:, :, None]  # (B, T, 1)
                & cache_in_window[None]  # (1, T, C)
            )
            mask = jnp.concatenate([mask_cache, mask_seq], axis=-1)  # (B, T, C+T)
            logits = jnp.where(mask[:, None], logits, -jnp.inf)
            # a query always attends at least itself, so no all-masked rows
            attn = jax.nn.softmax(logits, axis=-1)
            out = jnp.einsum("bhqk,bkhd->bqhd", attn, v).reshape(B, T, H)
            residual = _dense_init(cfg, residual=True)
            output_layer = functools.partial(
                nn.Dense, H, kernel_init=residual, use_bias=cfg.bias
            )
            h_bt = h_bt + output_layer(name=f"attn_out_{layer}")(out)

            mlp_in = layer_norm(name=f"ln_mlp_{layer}")(h_bt)
            mlp = layer_dense(cfg.mlp_ratio * H, name=f"mlp_up_{layer}")(mlp_in)
            mlp = output_layer(name=f"mlp_down_{layer}")(
                nn.gelu(mlp, approximate=cfg.gelu_approximate)
            )
            h_bt = h_bt + mlp

            # New cache: last C entries of the input stream, valid only if
            # they belong to the episode running at the END of the chunk
            # (future queries re-check 'no reset since' themselves).
            last_seg = seg_bt[:, -1:]  # (B, 1)
            valid_cache_part = valid & (last_seg == 0)  # (B, C)
            valid_seq_part = seg_bt == last_seg  # (B, T)
            stream_valid = jnp.concatenate(
                [valid_cache_part, valid_seq_part], axis=1
            )  # (B, C+T)
            kept = [rows[:, rows.shape[1] - cache_len :] for rows in cached_rows]
            new_carry.append(
                (*kept, stream_valid[:, stream_valid.shape[1] - cache_len :])
            )
            hidden = jnp.swapaxes(h_bt, 0, 1)  # (T, B, H) for the next layer

        if cfg.final_norm:
            hidden = layer_norm(name="ln_f")(hidden)
        return tuple(new_carry), hidden


class _MambaCore(nn.Module):
    """Selective state-space (S6-style) block with parallel training.

    Per layer: LN → in-projection to (u, gate) → reset-aware causal
    depthwise conv → input-dependent (Δ, B, C) selective SSM evaluated
    with ``jax.lax.associative_scan`` over time → gate → out-projection,
    with a residual connection. Resets zero the state-transition Ā at
    episode starts, which cuts both the carried state and all cross-episode
    history in one place — valid for the scan and the step path alike.

    The stack is Mamba's ``MixerModel`` (state-spaces/mamba,
    ``mamba_ssm/models/mixer_seq_simple.py``, ``modules/block.py``): pre-norm
    blocks with plain residual adds, the gate inside the mixer, and a final
    norm (its ``norm_f``, here ``ln_f``) after the last residual add. Every
    norm is a LayerNorm, MixerModel's default (``rms_norm=False``); its
    ``MambaConfig`` and released checkpoints use RMSNorm. The LayerNorms
    take ``layer_norm_epsilon``, flax's 1e-6 by default, where Mamba uses
    1e-5.
    """

    config: MemoryConfig

    @nn.compact
    def __call__(self, carry, x, resets):
        cfg = self.config
        T, B = x.shape[:2]
        H = cfg.width
        d_inner, d_state, d_conv = cfg.expand * H, cfg.d_state, cfg.d_conv

        resets = resets.reshape((T, B)).astype(bool)
        seg = _segment_ids(resets)  # (T, B)

        hidden = nn.Dense(H, name="embed")(x)  # (T, B, H)

        new_carry = []
        for layer in range(cfg.num_layers):
            conv_tail, ssm_state = carry[layer]
            inp = hidden
            z = nn.LayerNorm(epsilon=cfg.layer_norm_epsilon, name=f"ln_{layer}")(inp)
            u, gate = jnp.split(
                nn.Dense(2 * d_inner, name=f"in_proj_{layer}")(z), 2, axis=-1
            )  # each (T, B, d_inner)

            # Reset-aware causal depthwise conv, unrolled over the (small)
            # kernel. The stored tail is pre-masked to the episode running
            # at storage time, so here only within-chunk episode identity
            # (and 'no reset yet' for tail taps) needs checking.
            conv_w = self.param(
                f"conv_w_{layer}",
                nn.initializers.lecun_normal(),
                (d_conv, d_inner),
            )
            conv_b = self.param(f"conv_b_{layer}", nn.initializers.zeros, (d_inner,))
            tail = jnp.moveaxis(conv_tail, 1, 0)  # (d_conv-1, B, d_inner)
            ext = jnp.concatenate([tail, u], axis=0)  # (d_conv-1+T, B, d)
            seg_ext = jnp.concatenate(
                [jnp.zeros((d_conv - 1, B), seg.dtype), seg], axis=0
            )
            conv_out = jnp.zeros_like(u) + conv_b
            for i in range(d_conv):
                start = d_conv - 1 - i
                x_shift = jax.lax.dynamic_slice_in_dim(ext, start, T, axis=0)
                seg_shift = jax.lax.dynamic_slice_in_dim(seg_ext, start, T, axis=0)
                tap_ok = (seg == seg_shift).astype(u.dtype)[..., None]
                conv_out = conv_out + conv_w[i] * x_shift * tap_ok
            u = nn.silu(conv_out)

            # Selective SSM with input-dependent discretization.
            A_log = self.param(
                f"A_log_{layer}",
                lambda _key, shape: jnp.broadcast_to(
                    jnp.log(jnp.arange(1, d_state + 1, dtype=jnp.float32)),
                    shape,
                ),
                (d_inner, d_state),
            )
            D = self.param(f"D_{layer}", nn.initializers.ones, (d_inner,))
            delta = nn.softplus(
                nn.Dense(
                    d_inner,
                    name=f"dt_proj_{layer}",
                    bias_init=_dt_bias_init(cfg),
                )(u)
            )  # (T, B, d_inner)
            B_mat = nn.Dense(d_state, name=f"B_proj_{layer}")(u)  # (T, B, N)
            C_mat = nn.Dense(d_state, name=f"C_proj_{layer}")(u)  # (T, B, N)

            A_bar = jnp.exp(
                -delta[..., None] * jnp.exp(A_log)[None, None]
            )  # (T, B, d_inner, N)
            # Zero the transition at episode starts: kills the carried
            # state and any within-chunk history crossing the boundary.
            A_bar = jnp.where(resets[..., None, None], 0.0, A_bar)
            Bx = (
                delta[..., None] * B_mat[:, :, None, :] * u[..., None]
            )  # (T, B, d_inner, N)

            def _combine(left, right):
                a_l, b_l = left
                a_r, b_r = right
                return a_r * a_l, a_r * b_l + b_r

            a_cum, h_scan = jax.lax.associative_scan(_combine, (A_bar, Bx), axis=0)
            h = h_scan + a_cum * ssm_state[None]  # (T, B, d_inner, N)

            y = jnp.einsum("tbdn,tbn->tbd", h, C_mat) + D * u
            y = y * nn.silu(gate)
            out = nn.Dense(H, name=f"out_proj_{layer}")(y)
            hidden = inp + out

            # New carry: final SSM state, and the last d_conv-1 conv inputs
            # pre-masked to the episode running at the end of the chunk.
            tail_len = d_conv - 1
            new_tail = jax.lax.dynamic_slice_in_dim(
                ext, ext.shape[0] - tail_len, tail_len, axis=0
            )
            seg_tail = jax.lax.dynamic_slice_in_dim(
                seg_ext, seg_ext.shape[0] - tail_len, tail_len, axis=0
            )
            tail_ok = (seg_tail == seg[-1][None]).astype(u.dtype)[..., None]
            new_conv_tail = jnp.moveaxis(new_tail * tail_ok, 0, 1)
            new_carry.append((new_conv_tail, h[-1]))

        if cfg.final_norm:
            hidden = nn.LayerNorm(epsilon=cfg.layer_norm_epsilon, name="ln_f")(hidden)
        return tuple(new_carry), hidden


_CORE_CLASSES = {
    "gru": _RecurrentCore,
    "lstm": _RecurrentCore,
    "transformer": _TransformerCore,
    "mamba": _MambaCore,
}


class MemoryCell(nn.Module):
    """Reset-aware memory block; dispatches to the core selected by
    ``config.kind``. See the module docstring for the interface contract.

    ``cache_keys_values`` (transformer only, off by default): the carry
    holds each layer's keys and values instead of its inputs, so a step
    normalises and projects its own rows rather than the whole window again
    (build its carry with ``init_carry(..., cache_keys_values=True)``). The
    outputs and gradients are the same, to rounding, when the carry was
    built under the parameters that read it: a closed-loop rollout
    differentiated end to end from a fresh carry (APG), or acting with fixed
    parameters. A carry stored and read back after an update would keep the
    old parameters' keys and values, where the default re-projects the
    stored inputs with the new ones, so agents that replay or chunk
    sequences from a stored carry keep the default.
    """

    config: MemoryConfig
    cache_keys_values: bool = False

    def setup(self):
        core_cls = _CORE_CLASSES[self.config.kind]
        if self.config.gradient_checkpoint and core_cls is not _RecurrentCore:
            # RNN cores remat per-step inside their scan instead.
            core_cls = nn.remat(core_cls)
        if not self.cache_keys_values:
            self.core = core_cls(self.config, name="core")
        elif self.config.kind == "transformer":
            self.core = core_cls(self.config, cache_keys_values=True, name="core")
        else:
            raise ValueError(
                "Only a transformer memory caches keys and values, not"
                f" {self.config.kind!r}."
            )

    def __call__(self, carry, x, resets):
        return self.core(carry, x, resets)
