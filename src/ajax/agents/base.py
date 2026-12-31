import copy
import dataclasses
import difflib
import inspect
import os
import time
import weakref
from collections.abc import Iterable, Mapping, Sequence
from functools import partial, wraps
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    ClassVar,
    NamedTuple,
    Optional,
    Tuple,
    TypeVar,
    Union,
    cast,
)

import jax
import jax.numpy as jnp
import numpy as np
from gymnax import EnvParams

from ajax.agents.devices import (
    checked_devices,
    checked_runs_at_once,
    cpu_device_count_chosen,
    cpu_devices_to_split,
    cpu_split_hint,
    joined_rows,
    member_batched,
    member_parts,
    members_at_once,
    train_in_groups,
    train_on_devices,
    usable_cores,
)
from ajax.agents.loop import CallHooks
from ajax.agents.structure import same_structure
from ajax.agents.sweep import (
    Sweep,
    by_configuration,
    caller_rows,
    configuration_label,
    extension_fields,
    extensions_with,
    member_row,
    member_values,
    number_settings,
    shape_groups,
    traced_refusals,
)
from ajax.agents.sweep import check as check_sweep
from ajax.agents.sweep import configurations as sweep_configurations
from ajax.buffers.host import is_on_host
from ajax.checkpoint import (
    changed_arguments,
    read_call,
    restore_into,
    save_checkpoint,
)
from ajax.controller import (
    observers_of,
    replay_action_choosers_of,
    transforms_of,
    warmups_of,
)
from ajax.environments.action_stage import check_action_slots
from ajax.environments.create import prepare_env, takes_seed, with_seed
from ajax.environments.system_class import env_params_is_batched
from ajax.environments.utils import (
    ACTION_UNITS,
    ExpertInAgentUnits,
    steps_in_python,
)
from ajax.extensions.base import (
    CONTROLLER_PHASES,
    Extension,
    ExtensionStack,
    check_extensions,
)
from ajax.extensions.capabilities import NotWired, run_capabilities
from ajax.interrupt import (
    SAVE_SECONDS,
    SLOW_SAVE_SECONDS,
    StopRequest,
    TrainingInterrupted,
    joined_evaluations,
    stop_on_signals,
)
from ajax.logging.progress import (
    TIMESTEP,
    Evaluations,
    finished,
    run_logging,
    stopped,
    title_process,
    with_progress_file,
)
from ajax.logging.wandb_logging import (
    LoggingConfig,
    init_logging,
    new_run_id,
    start_async_logging,
    stop_async_logging,
)
from ajax.networks.memory import MemoryConfig, parse_memory_config
from ajax.networks.networks import CNNSpec
from ajax.precision import resolve_precision
from ajax.run_stats import records_run_stats
from ajax.schedule import Schedule
from ajax.state import (
    LOG_STD_BOUNDS,
    BaseAgentState,
    EnvironmentConfig,
    NetworkConfig,
    OptimizerConfig,
)
from ajax.types import EnvType, InitializationFunction
from ajax.user_warnings import warn_user


def run_config(
    arguments: dict[str, Any], name: str, exclude: Sequence[str] = ()
) -> dict[str, Any]:
    """The run config the loggers record (ActorCritic.train): an
    agent constructor's arguments (its locals()) but self,
    the implicit class cell (present once the constructor calls super()) and
    exclude, and the agent's algo_name."""
    dropped = {"self", "__class__", *exclude}
    config = {k: v for k, v in arguments.items() if k not in dropped}
    config.update({"algo_name": name})
    return config


_Method = TypeVar("_Method", bound=Callable[..., Any])


#: The page mapping Stable-Baselines3's calls and arguments to Ajax's.
SB3_PAGE = (
    "https://yannberthelot.github.io/Ajax/latest/getting-started/coming-from-sb3/"
)

#: Stable-Baselines3 arguments with no counterpart of that name, and where
#: Ajax takes each instead.
SB3_ARGUMENTS = {
    "policy": "there is no policy to name: Ajax builds the network for the observations",
    "policy_kwargs": "the networks are actor_architecture and critic_architecture",
    "net_arch": "the networks are actor_architecture and critic_architecture",
    "verbose": "train prints a line per evaluation, and logging_config=None runs silently",
    "progress_bar": "train prints a line per evaluation, and logging_config=None runs silently",
    "tensorboard_log": "pass train logging_config=LoggingConfig(backends=(TensorBoardBackend(folder),))",
    "seed": "the seeds are train's, as in agent.train(seed=[0, 1, 2], n_timesteps=...)",
    "device": "JAX runs on its default device, and train(devices=...) splits the seeds over several",
}

#: Stable-Baselines3 arguments whose spelling resembles an unrelated Ajax one
#: (gradient_steps and n_steps, on an agent without the replay family's
#: gradient_steps): the SB3 page answers them, not the spelling.
SB3_ONLY_ARGUMENTS = frozenset(
    {
        "gradient_steps",
        "ent_coef",
        "target_entropy",
        "use_sde",
        "sde_sample_freq",
        "exploration_fraction",
        "exploration_initial_eps",
        "exploration_final_eps",
        "replay_buffer_class",
        "replay_buffer_kwargs",
        "optimize_memory_usage",
        "stats_window_size",
    }
)


def unknown_argument(owner: str, name: str, known: Iterable[str]) -> str:
    """The message for an argument that the agent or method named by owner
    does not take: the arguments holding its name (learning_rate:
    actor_learning_rate), then the closest spellings (n_step: n_steps). A
    Stable-Baselines3 argument gets where Ajax takes it, or the SB3 page."""
    known = sorted(known)
    close = [other for other in known if name in other]
    if name not in SB3_ARGUMENTS and name not in SB3_ONLY_ARGUMENTS:
        for other in difflib.get_close_matches(name, known, n=3):
            if other not in close:
                close.append(other)
    message = f"{owner} has no argument {name!r}."
    if close:
        message += f" Did you mean {', '.join(close[:3])}?"
    if name in SB3_ARGUMENTS:
        message += f" For Stable-Baselines3's {name}: {SB3_ARGUMENTS[name]}."
    elif not close:
        message += (
            f" Coming from Stable-Baselines3? {SB3_PAGE} maps its arguments to Ajax's."
        )
    return message + f" help({owner}) lists its arguments."


def extra_positional_arguments(
    owner: str, given: Sequence[Any], takes: Sequence[str]
) -> str:
    """The message for an agent built with more positional arguments than it
    takes, as Stable-Baselines3's PPO("MlpPolicy", env) is."""
    message = (
        f"{owner} takes {len(takes)} positional argument ({', '.join(takes)}) and"
        f" was given {len(given)}: {', '.join(repr(value) for value in given)}."
        f' Pass the others by name, as in {owner}("CartPole-v1", n_envs=8).'
    )
    if any(isinstance(value, str) and value.endswith("Policy") for value in given):
        message += (
            ' There is no policy to name, as Stable-Baselines3\'s "MlpPolicy":'
            " Ajax builds the network for the environment's observations."
        )
    return message


def named_arguments(method: _Method) -> _Method:
    """The method given, refusing a keyword it does not take, or a call without an
    argument it needs, in the agent's name (PPO.render, not the class that
    defines it) and with the names it takes; Python's own message has
    neither."""
    signature = inspect.signature(method)
    names = [name for name in signature.parameters if name != "self"]
    required = [
        name
        for name in names
        if signature.parameters[name].default is inspect.Parameter.empty
    ]

    @wraps(method)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        owner = f"{type(self).__name__}.{method.__name__}"
        for name in kwargs:
            if name not in names:
                raise TypeError(unknown_argument(owner, name, names))
        missing = [name for name in required[len(args) :] if name not in kwargs]
        if missing:
            message = (
                f"{owner} needs {', '.join(missing)}: {owner}({', '.join(names)})."
            )
            # predict calls its first argument agent_state; save calls it state.
            # A lone positional argument there is most likely the observation
            # (predict) or the path (save), passed where the state goes.
            if args and required[0] in ("agent_state", "state"):
                example = ", ".join(["state", *required[1:]])
                message += (
                    " Its first argument is the trained state that train"
                    f" returns: agent.{method.__name__}({example})."
                )
            raise TypeError(f"{message} help({owner}) describes them.")
        return method(self, *args, **kwargs)

    return cast(_Method, call)


def warn_widths_without_activation(owner: str, name: str, layers: Any) -> None:
    """Warn of an architecture that lists widths only, as SB3's
    net_arch=[64, 64] does: Ajax names each layer's activation after its
    width, and without one the layers compose to a single linear map."""
    if not isinstance(layers, (tuple, list)) or len(layers) < 2:
        return
    if not all(str(layer).isnumeric() for layer in layers):
        return
    named = ", ".join(f'"{layer}", "tanh"' for layer in layers)
    warn_user(
        f"{owner}({name}={layers!r}) lists widths only, so its layers have no"
        " activation between them and act as one linear layer. Name an"
        f" activation after each width, as {name}=({named})."
    )


def _seed_by_seed(
    train: Callable,
    keys: jax.Array,
    index: jax.Array,
    env: Any,
    states: Any = None,
) -> Any:
    """jax.vmap(train)(keys, index), one seed after another, for an env
    that steps in Python: JAX cannot batch its callback inside the cond
    that gates evaluations ("IO effect not supported in vmap-of-cond").
    The seeds share the compilations of train's jitted programs, and the
    env's copies: each seed's run ends by saving them into its state
    (with_copies_saved). states (a leading seed axis): each seed
    resumes its own, its copies put back first (restore_copies). Their
    arrays are the call's, as under the vmap: they are freed."""
    from ajax.environments.gymnasium import restore_copies, with_copies_saved

    runs = []
    cut = None if states is None else member_parts(states, range(len(index)), True)
    for i in range(len(index)):
        options = {}
        if cut is not None:
            state = cut[i]
            restore_copies(env, state)
            options = {"initial_state": state}
        result = jax.block_until_ready(train(keys[i], index[i], **options))
        runs.append(with_copies_saved(env, result))
    return jax.tree.map(lambda *leaves: joined_rows(leaves, jnp.stack), *runs)


def shared_counters(state: Any, per_seed_updates: bool = False) -> dict[str, jax.Array]:
    """The counters of a resumed state (leading seed axis) its seeds
    share, as unbatched scalars: the collector's timestep, the number of
    evaluations logged and the number of updates ({} for a state
    without them).

    They gate the evaluations (ajax.log.evaluate_and_log) and the
    updates' schedules (TD3's policy delay, DQN's target refresh, PPO's
    forced resets). A fresh run computes them from constants, unbatched
    under the seed vmap; left batched, a resumed run's gate would turn
    lax.cond into a select that runs both branches on every iteration,
    so seeds standing at different points are refused. per_seed_updates
    (ActorCritic.per_seed_update_counts) keeps differing update
    counts batched instead.
    """
    collector = getattr(state, "collector_state", None)
    found = {
        "timestep": getattr(collector, "timestep", None),
        "n_logs": getattr(state, "n_logs", None),
        "n_updates": getattr(state, "n_updates", None),
    }
    out = {}
    for name, value in found.items():
        if value is None:
            continue
        seeds = np.asarray(jax.device_get(value)).reshape(-1)
        if seeds.size == 0 or np.any(seeds != seeds[0]):
            if name == "n_updates" and per_seed_updates:
                continue
            hint = (
                "; an agent whose seeds update unequally by design declares"
                " per_seed_update_counts"
                if name == "n_updates"
                else ""
            )
            raise ValueError(
                f"cannot resume: the seeds' {name} differ ({seeds.tolist()});"
                f" every seed of a resumed run must stand at the same point{hint}"
            )
        out[name] = jnp.asarray(seeds[0])
    return out


def run_horizon(
    start: int, n_timesteps: int, total_timesteps: Optional[int], unit: str = "timestep"
) -> int:
    """The horizon of a train call that trains n_timesteps from
    start (its unit): the run's total_timesteps, by default the
    call's end, start + n_timesteps. A horizon that ends before the call
    does is refused."""
    if n_timesteps < 0:
        raise ValueError(
            f"n_timesteps={n_timesteps}: pass the number of {unit}s this call"
            " trains, 0 or more."
        )
    end = start + n_timesteps
    horizon = end if total_timesteps is None else int(total_timesteps)
    if horizon < end:
        raise ValueError(
            f"total_timesteps={horizon} ends before this call does: it "
            f"trains from {unit} {start} for n_timesteps={n_timesteps}."
            " n_timesteps is what this call trains; total_timesteps is the"
            " length of the whole run when several calls make it (resuming),"
            " and is left out otherwise."
        )
    return horizon


def checked_seeds(seed: Any) -> list[int]:
    """train's seed as the list of its distinct integers, at least one;
    anything else is refused here, before a float or a string fails deep in
    the run's setup."""
    seeds = [seed] if np.ndim(seed) == 0 else list(seed)
    for one in seeds:
        if isinstance(one, bool) or not isinstance(one, (int, np.integer)):
            raise TypeError(
                f"seed={seed!r}: pass an integer, or a list of integers to"
                " train one run per seed, such as seed=0 or seed=[0, 1, 2]."
            )
    if not seeds:
        raise ValueError(
            "seed=[]: pass at least one seed, such as seed=0 or seed=[0, 1, 2]."
        )
    repeated = sorted({int(one) for one in seeds if seeds.count(one) > 1})
    if repeated:
        # A repeated seed trains an identical run, which a comparison would
        # count as an independent one.
        raise ValueError(
            f"seed={seed!r} repeats {', '.join(map(str, repeated))}: pass"
            " distinct seeds, such as seed=[0, 1, 2]."
        )
    return [int(one) for one in seeds]


def check_seeded_env(in_python: bool, logging_config: Any) -> None:
    """Refuse what would train or evaluate a seed on another seed's env
    (ajax.environments.create.with_seed): each member's env is bound in its
    own program, which neither a Python-stepped env nor an evaluation device
    (whose thread scores every seed on one env) runs in."""
    if in_python:
        raise ValueError(
            "An environment stepped in Python (Gymnasium) seeds each of its"
            " copies itself: its task env takes no for_seed."
        )
    if getattr(logging_config, "evaluation_device", None) is not None:
        raise ValueError(
            "An env varying with the seed (for_seed) evaluates each seed in"
            " its own program: it takes no evaluation_device."
        )


def one_member(state: Any, member: int) -> Any:
    """The state train returned, cut to one member (the argument member): its
    row of each leaf with a row per member (member_batched), the others
    whole."""
    leaves, structure = jax.tree.flatten(state)
    rows = member_batched(state)
    taken = [
        leaf[member] if row else leaf for leaf, row in zip(leaves, rows, strict=True)
    ]
    return jax.tree.unflatten(structure, taken)


def equal_to_the_first_member(leaf: jax.Array) -> jax.Array:
    """Whether every member's row of leaf equals the first's, NaNs equal."""
    if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        leaf = jax.random.key_data(leaf)
    inexact = jnp.issubdtype(leaf.dtype, jnp.inexact)
    nan = jnp.isnan(leaf) & jnp.isnan(leaf[:1]) if inexact else False
    return jnp.all((leaf == leaf[:1]) | nan)


#: One program for every resume of the same layout: a jit made in each call
#: would trace and compile it again each call.
equal_across_members = jax.jit(
    lambda leaves: [equal_to_the_first_member(leaf) for leaf in leaves]
)


def seed_shared_leaves(state: Any) -> dict[int, jax.Array]:
    """The leaves of a resumed state (leading seed axis) equal on every
    seed, by their index among its leaves, without the seed axis.

    A fresh run builds them from constants (a step count, an optimiser's
    count, a network the agent never trains), unbatched under the seed
    vmap, and its training keeps them so. Handed back unbatched, they give
    the resumed run the program the fresh run compiled; batched, what is
    computed from them per seed rounded apart from the shared computation
    by an ulp, which training amplified (SAC resumed at learning_starts on
    Hopper: return 216 against 202, 5,000 steps later). Equal values alone
    do not make a leaf shared: one the training batches can be equal by
    chance (a MuJoCo Warp solver buffer, an episode's step), and train keeps only
    those its program returns unbatched (kept_unbatched). One seed
    alone tells nothing: none. A ring in host memory (replay_on_host) holds
    each seed's rows and stays where it is, uncompared; a leaf without a
    row per seed (member_batched) is shared already."""

    leaves = jax.tree.leaves(state)
    rows = member_batched(state)
    batched = [i for i, row in enumerate(rows) if row]
    if not batched or leaves[batched[0]].shape[0] < 2:
        return {}
    on_device = [i for i in batched if not is_on_host(leaves[i])]
    compared = [leaves[i] for i in on_device]
    shared = jax.device_get(equal_across_members(compared))
    return {i: leaves[i][0] for i, same in zip(on_device, shared, strict=False) if same}


def with_shared_leaves(state: Any, shared: dict[int, jax.Array]) -> Any:
    """state with the leaves of seed_shared_leaves."""
    leaves, structure = jax.tree.flatten(state)
    leaves = [shared.get(i, leaf) for i, leaf in enumerate(leaves)]
    return jax.tree.unflatten(structure, leaves)


def strongly_typed(state: Any) -> Any:
    """state with its weakly typed leaves made strong. A fresh run can
    return some weakly typed (a value built from a Python number that its
    training keeps so); a resumed one, and a checkpoint read back as NumPy,
    returns them strong. Given weak, the first resume's program differed from
    every later one's by a conversion, and compiled on its own."""

    def strong(leaf: Any) -> Any:
        if getattr(leaf, "weak_type", False):
            return jax.lax.convert_element_type(leaf, leaf.dtype)
        return leaf

    return jax.tree.map(strong, state)


def kept_unbatched(train: Callable, *batched: Any) -> Optional[list[bool]]:
    """Whether jax.vmap applied to train and the batched arguments returns
    each leaf of its state (the first of its outputs) unbatched, one value
    its members share, asked of vmap itself in an abstract trace: each leaf
    passes through an identity whose vmap rule runs for a leaf vmap batches
    only. None when the state returned is laid out otherwise than batched[-1],
    the state given.

    A resume hands back unbatched the leaves its program keeps so: a leaf
    equal on every seed by chance alone, which the program batches, would
    change the program's inputs from one call to the next, and each call
    would compile its program anew (two seeds of SAC on Hopper, MuJoCo Warp:
    the constraint solver's buffers equal after one call, not after the
    next)."""
    batched_leaves: set[int] = set()

    def probe(i: int) -> Callable:
        @jax.custom_batching.custom_vmap
        def identity(x: Any) -> Any:
            return x

        @identity.def_vmap
        def rule(axis_size: int, in_batched: list, x: Any) -> tuple:
            del axis_size
            if in_batched[0]:
                batched_leaves.add(i)
            return x, in_batched[0]

        return identity

    def probed(*args: Any) -> Any:
        leaves, structure = jax.tree.flatten(train(*args)[0])
        return jax.tree.unflatten(
            structure, [probe(i)(leaf) for i, leaf in enumerate(leaves)]
        )

    returned = jax.eval_shape(jax.vmap(probed), *batched)

    def paths(tree: Any) -> list[str]:
        leaves = jax.tree_util.tree_flatten_with_path(tree)[0]
        return [jax.tree_util.keystr(path) for path, _ in leaves]

    laid_out = paths(returned)
    if laid_out != paths(batched[-1]):
        return None
    return [i not in batched_leaves for i in range(len(laid_out))]


#: kept_unbatched's answers, per runner and layout of its inputs: the
#: abstract trace it takes reads only the program and the inputs' shapes.
_KEPT: "weakref.WeakKeyDictionary[Callable, dict[Any, Optional[list[bool]]]]" = (
    weakref.WeakKeyDictionary()
)


def layout_of(tree: Any) -> Any:
    """tree's structure and each leaf's shape and dtype, or the leaf itself
    when it is not an array (a Python number the program reads)."""
    leaves, structure = jax.tree.flatten(tree)
    return structure, tuple(
        (leaf.shape, str(leaf.dtype)) if hasattr(leaf, "shape") else leaf
        for leaf in leaves
    )


def kept_unbatched_once(
    runner: Callable, train: Callable, closed: tuple, batched: tuple
) -> Optional[list[bool]]:
    """kept_unbatched(train, *batched), answered once for each layout of
    closed (what train closes over) and batched with runner, the program
    train runs."""
    key = (layout_of(closed), layout_of(batched))
    try:
        hash(key)
    except TypeError:
        return kept_unbatched(train, *batched)
    answers = _KEPT.setdefault(runner, {})
    if key not in answers:
        answers[key] = kept_unbatched(train, *batched)
    return answers[key]


def with_shared_counters(state: Any, counters: dict[str, jax.Array]) -> Any:
    """state with the counters of shared_counters."""
    for name in ("n_logs", "n_updates"):
        if name in counters:
            state = state.replace(**{name: counters[name]})
    if "timestep" in counters:
        collector = state.collector_state.replace(timestep=counters["timestep"])
        state = state.replace(collector_state=collector)
    return state


def release_replaced(given: Any, resumed: Any) -> None:
    """Frees the arrays of the state a run resumes from that the resumed
    state no longer holds: a replay the resume grew or moved. A resume
    donates the state it is given, and these would otherwise stay alive
    beside their replacements for the whole call: late in a run resumed
    chunk by chunk, the replay would take twice its memory."""

    def buffers(leaf: jax.Array) -> set[int]:
        return {shard.data.unsafe_buffer_pointer() for shard in leaf.addressable_shards}

    def arrays(tree: Any) -> list[jax.Array]:
        leaves = jax.tree.leaves(tree)
        return [x for x in leaves if isinstance(x, jax.Array) and not x.is_deleted()]

    kept = set().union(*(buffers(leaf) for leaf in arrays(resumed)))
    for leaf in arrays(given):
        if not buffers(leaf).intersection(kept):
            leaf.delete()


#: The discount of the return whose spread normalises the rewards of an
#: agent without a discount of its own (the average-reward agents): SB3
#: VecNormalize's default gamma.
REWARD_NORMALIZATION_GAMMA = 0.99


#: The member runners train built for each agent (_member_runner), by
#: what the program depends on beyond the agent's settings. A repeated call
#: reuses its runner, and with it the jitted functions JAX has already
#: traced, lowered and compiled: built again, a call traces, lowers and
#: loads its program again, about 2.7 s of a 3.6 s repeated SAC call on an
#: L40S. Keyed by the agent object, so a copy (copy.copy, a sweep's member)
#: starts with none.
_RUNNERS: "weakref.WeakKeyDictionary[Any, dict[Any, MemberProgram]]" = (
    weakref.WeakKeyDictionary()
)


#: The structures (treedefs) of the states each agent's train calls returned,
#: the latest used last (kept_structure).
_STRUCTURES: "weakref.WeakKeyDictionary[Any, list]" = weakref.WeakKeyDictionary()
#: The structures an agent keeps: few, as its runners (KEPT_RUNNERS).
KEPT_STRUCTURES = 4


def kept_structure(agent: Any, state: Any) -> Any:
    """state, with the structure of a state agent's train returned before
    when the two are the same structure (ajax.agents.structure): its
    static fields, the optimisers' update rules and the networks'
    functions, are then the very objects of that earlier state, so that a
    jit taking either finds the other's compiled program. A fresh call and
    load_checkpoint's 0-step train each build their own, and a resumed call
    keeps the ones it is given: without this, the first load of a run in a
    process traced the next train call's program again and compiled every
    jitted evaluation of the state again."""
    structure = jax.tree.structure(state)
    kept = _STRUCTURES.setdefault(agent, [])
    for i, known in enumerate(kept):
        if same_structure(known, structure):
            kept.append(kept.pop(i))
            if known == structure:
                return state
            return known.unflatten(jax.tree.leaves(state))
    kept.append(structure)
    del kept[:-KEPT_STRUCTURES]
    return state


class MemberProgram(NamedTuple):
    """A kept program: run trains one member, members them all."""

    run: Callable
    members: Callable
    hooks: CallHooks


#: The sweeps each agent's _check_traced_members passed, by their
#: configurations and _program_key: the check traces its members twice.
_CHECKED: "weakref.WeakKeyDictionary[Any, set]" = weakref.WeakKeyDictionary()
#: The runners an agent keeps, the latest used: a run trained in calls
#: alternates between few programs (a fresh call, resumed calls), and each
#: kept runner keeps its compiled programs alive.
KEPT_RUNNERS = 4
#: The attributes train sets for one call. Assigning them keeps the agent's
#: runners (those that shape the program are in the key); assigning any
#: other attribute a different value forgets them.
CALL_ATTRIBUTES = frozenset(
    {"run_ids", "members", "stops_on", "unrolls_ticks", "call_end_tick", "_predicting"}
    # What a call cost, written after it: no part of the program.
    | {"run_stats"}
)


def static_logging(logging_config: Any) -> Any:
    """What of a call's logging_config shapes its program, hashable: its
    fields, the callbacks only as present or not (CallHooks carries them).
    A list where it cannot be cached: an evaluation device."""
    if logging_config is None:
        return None
    if getattr(logging_config, "evaluation_device", None) is not None:
        return []

    def frozen(value: Any) -> Any:
        if isinstance(value, Mapping):
            return tuple(sorted((k, frozen(v)) for k, v in value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(frozen(v) for v in value)
        return value

    present = ("on_evaluation", "on_progress")
    return tuple(
        (
            field.name,
            getattr(logging_config, field.name) is not None
            if field.name in present
            else frozen(getattr(logging_config, field.name)),
        )
        for field in dataclasses.fields(logging_config)
    )


_MISSING = object()


def unchanged(old: Any, new: Any) -> bool:
    """Whether new is old or equal to it; a comparison that fails (arrays)
    counts as a change."""
    if old is new:
        return True
    try:
        return bool(old == new)
    except Exception:
        return False


@dataclasses.dataclass(frozen=True, kw_only=True)
class TrainCall:
    """The options of one train call that every family's train function
    takes: train builds one and the family's make_train hands it, whole, to
    make_call_context. A new option is a field here, and reaches every
    family without a change to their signatures. A config left None is the
    agent's own, as are the extensions."""

    #: The run's horizon, which every schedule runs over.
    total_timesteps: int
    #: The episodes each evaluation averages.
    num_episode_test: int = 1
    env_args: Optional[EnvironmentConfig] = None
    actor_optimizer_args: Optional[OptimizerConfig] = None
    critic_optimizer_args: Optional[OptimizerConfig] = None
    network_args: Optional[NetworkConfig] = None
    extensions: Optional[Sequence[Extension]] = None
    #: The identifiers each member's run logs under, one per member.
    run_ids: Optional[Sequence[str]] = None
    logging_config: Any = None
    #: The timestep the call starts at (a resumed run's) and the one it ends
    #: at, None for the horizon.
    start_timestep: int = 0
    end_timestep: Optional[int] = None
    #: Where the program's callbacks report (ajax.agents.loop.CallHooks):
    #: train sets them for each call. None: the call's own, as given here.
    hooks: Any = None
    #: The members one program trains at once, on one device: their
    #: optimisers' layout depends on it (networks.utils.moments_by_size).
    members_at_once: int = 1


class ActorCritic:
    #: The agent's name, its run config's algo_name.
    name: str
    #: The run config the loggers record, from the constructor's arguments
    #: (run_config), with the values the agent resolves from them.
    config: dict[str, Any]
    # Agents that implement recurrent (memory-augmented) training set this
    # to True; every other agent gets a loud error instead of a silent
    # misconfiguration when memory is provided.
    supports_memory: bool = False
    # Agents whose losses run their networks in training, so that BatchRenorm
    # layers ("batchrenorm" in an architecture) learn their running
    # statistics (CrossQ), set this; every other agent refuses the layer
    # instead of normalising by statistics that never move.
    trains_batch_norm: bool = False
    # Whether the agent takes per-copy (batched) env params, one system per
    # env (ajax.environments.system_class). The shared loop's collector
    # compiles env_args as a static argument, which jax cannot hash with
    # array leaves.
    supports_batched_env_params: bool = False
    # What the algorithm has (ajax.extensions.capabilities'
    # ALGORITHM_CAPABILITIES), whatever the state of the code: an extension
    # needing anything else is refused at construction, naming it.
    capabilities: frozenset = frozenset()
    # Extension phases this agent's training loop folds; an extension that
    # implements any other phase is rejected at construction instead of
    # being silently ignored. Each agent declares the phases it folds (on
    # the shared loop: ajax.agents.loop.LOOP_PHASES plus its update's); the
    # default accepts none.
    supported_extension_phases: frozenset = frozenset()
    # The keys of the agent context its make_train binds its extensions to
    # (Extension.bind_to_agent); an extension needing another is refused.
    extension_context: frozenset = frozenset()
    # Per phase, the keys its folds put in the extensions' batch beyond those
    # every agent passes (ajax.extensions.base.COMMON_BATCH_KEYS); an
    # extension reading another is refused. On the shared steps, their sets
    # in ajax.agents.loop (TARGET_KEYS, CRITIC_LOSS_KEYS, ...) and its own.
    phase_batch_keys: Mapping[str, frozenset] = {}
    # The ExtensionContext fields its loop fills for its extensions'
    # pretraining (the shared loop: env_args and seed_index; off-policy also
    # update, and buffer with a replay).
    pretrain_context: frozenset = frozenset({"env_args", "seed_index"})
    # Replay-buffer fields beyond its own this agent stores on an
    # extension's declaration (Extension.buffer_fields); any other is
    # rejected at construction.
    supported_buffer_fields: frozenset = frozenset()
    # Whether the agent stores its expert_policy's actions from the expert's
    # state (a_expert, next_a_expert), which extensions may read
    # (check_extension_experts).
    stores_expert_actions: bool = False
    # Whether this agent's seeds may stand at different update counts
    # (TD-MPC2's episodic mode sets it: its updates wait on each seed's
    # episodes). A resumed
    # run keeps such counts batched (shared_counters); any other agent's
    # differing counts are refused, since a batched count turns the update
    # schedules' lax.cond into a select running both branches.
    per_seed_update_counts: bool = False
    # Whether the agent replays stored transitions. Its replay then keeps the
    # env's own observations, normalised with the current statistics when
    # read, as SB3's replay buffer does under VecNormalize; an on-policy
    # agent's rollout keeps them normalised with the statistics of their
    # collection (EnvironmentConfig.store_normalized_obs).
    replays_transitions: bool = False
    # False for an agent that trains offline only: train refuses it and
    # train_offline runs it (TD-JEPA, whose policy acts only once a task
    # vector is given).
    trains_online: bool = True
    # True for an agent whose target encodes the state each step reached, a
    # termination's too (TD-JEPA's latent target): its replay keeps the
    # terminal observation as the next one, where others keep the reset one
    # (EnvironmentConfig.keep_terminal_obs).
    keeps_terminal_obs: bool = False
    # Whether the agent can keep its last rollout on agent_state.last_rollout
    # (the on-policy and incremental families), for an extension reading it.
    keeps_last_rollout: bool = False
    # The fields a sweep may vary inside one program (train's sweep,
    # ajax.agents.sweep): numbers the training reads as numbers, which no
    # construction check reads. Each is covered by a test that a sweep trains
    # as separate runs of its configurations would.
    #
    # Every setting annotated as a number is one (sweep.number_settings).
    # Others are declared where the field is: an agent's class names its own
    # on/off switches and bounds, a mixin (TimeLimits) the ones it brings,
    # and each class's sweepable is the union over its bases
    # (__init_subclass__), less its unsweepable.
    sweepable: ClassVar[frozenset[str]] = frozenset()
    # The settings this agent's sweep refuses, numbers included, each with
    # the reason the refusal gives.
    unsweepable: ClassVar[Mapping[str, str]] = {}
    # The unsweepable settings this agent's training never reads, whatever
    # its configuration (layers that start as torch's already): a sweep of
    # one is refused with its reason, never grouped (inert_settings).
    inert: ClassVar[frozenset[str]] = frozenset()
    # On/off settings a member switches off only on an agent built with them
    # on, whose program keeps what both levels read (a normaliser's
    # statistics). Their program differs with the built value by design, so
    # the traced check of what construction keeps leaves them out.
    switched_off_when_built_on: ClassVar[frozenset[str]] = frozenset()
    # Why this agent's train refuses every sweep; None when it takes one.
    refuses_sweeps: ClassVar[Optional[str]] = None
    # What construction builds from a field and keeps: the field's name, then
    # each attribute built and the field of it that holds the value. A sweep
    # member's copy rebuilds each one it sets (member). Declared where the
    # field is, joined over the bases as sweepable is.
    derived_at_construction: ClassVar[Mapping[str, tuple[tuple[str, str], ...]]] = {
        "actor_learning_rate": (("actor_optimizer_args", "learning_rate"),),
        "critic_learning_rate": (("critic_optimizer_args", "learning_rate"),),
    }
    # train's precision when it is given none: the agent's original code's
    # (ajax.precision). float32 for every agent so far; DreamerV3's original
    # computes in bfloat16 (deviation D4).
    default_precision: ClassVar[str] = "float32"
    #: Each leading row of the last train call's state: its seed and its
    #: configuration's swept values, configuration-major.
    members: list[dict[str, Any]]
    #: The last train call's run ids, one per member in that order (empty
    #: without a LoggingConfig).
    run_ids: list[str]
    #: What the last train call cost (ajax.run_stats.records_run_stats):
    #: seconds, steps, seconds_per_step, peak_host_gb, peak_device_gb.
    run_stats: dict[str, Any]
    # Set, before this initialiser, by the agents that take an expert.
    expert_policy: Any
    #: The agent's train module's make_train (get_make_train).
    make_train: Callable[..., Callable]

    def __init__(
        self,
        env_id: str | EnvType,
        n_envs: int = 4,
        actor_learning_rate: Schedule = 3e-4,
        critic_learning_rate: Schedule = 3e-4,
        actor_architecture=("128", "tanh", "128", "tanh"),
        critic_architecture=("128", "tanh", "128", "tanh"),
        env_params: Optional[EnvParams] = None,
        max_grad_norm: Optional[float] = None,
        weight_decay: float = 0.0,
        memory: Optional[Union[MemoryConfig, dict]] = None,
        normalize_observations: bool = False,
        observation_clip: Optional[float] = None,
        normalize_rewards: bool = False,
        reward_normalization_gamma: Optional[float] = None,
        actor_bias_init: Optional[Union[str, InitializationFunction]] = None,
        critic_bias_init: Optional[Union[str, InitializationFunction]] = None,
        encoder_kernel_init: Optional[Union[str, InitializationFunction]] = None,
        cnn_image_shape: Optional[Tuple[int, int, int]] = None,
        cnn_extra_obs_dim: int = 0,
        cnn_spec: Optional[CNNSpec] = None,
        # Brax-style actor head knobs (see NetworkConfig).
        log_std_state_independent: bool = False,
        log_std_init: Optional[float] = -1.0,
        log_std_bounds: Optional[Tuple[float, float]] = LOG_STD_BOUNDS,
        mean_kernel_init: Optional[Union[str, InitializationFunction]] = None,
        logits_kernel_init: Optional[Union[str, InitializationFunction]] = None,
        log_std_kernel_init: Optional[Union[str, InitializationFunction]] = None,
        value_kernel_init: Optional[Union[str, InitializationFunction]] = None,
        tanh_mean: bool = False,
        encoder_layer_norm: bool = False,
        squash: bool = False,
        episode_length: Optional[int] = None,
        action_repeat: int = 1,
        action_units: str = "unit",
        extensions: Sequence[Extension] = (),
    ) -> None:
        """
        Initialize the agent.

        Args:
            actor_learning_rate (Schedule): Learning
                rate for the actor's optimizer, or its schedule.
            critic_learning_rate (Schedule): Learning
                rate for the critic's optimizer, or its schedule.
            weight_decay (float): decoupled weight decay of the actor's and
                the critic's optimizers (OptimizerConfig.weight_decay):
                on top of the Adam step, each step multiplies their
                parameters by 1 - lr * weight_decay. It reaches the
                networks only: a scalar dual variable (SAC's temperature)
                keeps its own plain Adam. 0 keeps plain Adam.
            memory: Pluggable memory block (MemoryConfig or its dict form);
                None keeps the networks feedforward.
            normalize_rewards (bool): divide the rewards the agent learns
                from by the running standard deviation of the discounted
                return and clip them to +-10, as SB3's VecNormalize
                does (logged returns stay in the env's units).
            reward_normalization_gamma (Optional[float]): with
                normalize_rewards, that return's discount: the agent's
                gamma if None (0.99 for an agent without one), 0 for
                the single-step reward's standard deviation.
            action_repeat (int): simulator steps per agent step on brax /
                playground envs (episode_length then counts simulator
                steps); stored on env_args. gymnax envs and prebuilt
                envs support only 1.
            action_units (str): the units of a continuous action. "unit"
                (the default): [-1, 1], clipped there and mapped
                affinely onto the env's box. "env": the env's own, only
                clipped to its box, as stable-baselines3 steps an
                unsquashed Gaussian policy; for an on-policy agent without
                squash or an expert. Stored on env_args.
        """

        self.network_args = NetworkConfig(
            actor_architecture=actor_architecture,
            critic_architecture=critic_architecture,
            memory=parse_memory_config(memory),
            actor_bias_init=actor_bias_init,
            critic_bias_init=critic_bias_init,
            encoder_kernel_init=encoder_kernel_init,
            cnn_image_shape=cnn_image_shape,
            cnn_extra_obs_dim=cnn_extra_obs_dim,
            cnn_spec=cnn_spec,
            log_std_state_independent=log_std_state_independent,
            log_std_init=log_std_init,
            log_std_bounds=log_std_bounds,
            mean_kernel_init=mean_kernel_init,
            logits_kernel_init=logits_kernel_init,
            log_std_kernel_init=log_std_kernel_init,
            value_kernel_init=value_kernel_init,
            tanh_mean=tanh_mean,
            encoder_layer_norm=encoder_layer_norm,
            squash=squash,
        )
        self._refuse_untrainable_networks(self.network_args)
        self.env_args = self._make_environment(
            env_id,
            env_params,
            n_envs,
            normalize_observations,
            normalize_rewards,
            reward_normalization_gamma,
            episode_length,
            action_repeat,
            observation_clip,
        )
        if action_units != "unit":
            self._check_env_unit_actions(action_units, squash)
            self.env_args = self.env_args.replace(action_units=action_units)
        self.actor_optimizer_args = OptimizerConfig(
            learning_rate=actor_learning_rate,
            max_grad_norm=max_grad_norm,
            weight_decay=weight_decay,
        )
        self.critic_optimizer_args = OptimizerConfig(
            learning_rate=critic_learning_rate,
            max_grad_norm=max_grad_norm,
            weight_decay=weight_decay,
        )

        #: make_train's keyword arguments proper to the agent, beyond the
        #: ones every agent's takes (train); each agent fills it.
        self.train_kwargs: dict[str, Any] = {}
        self._set_up_extensions(extensions)

    def _refuse_untrainable_networks(self, networks: NetworkConfig) -> None:
        """Refuse the networks this agent cannot train."""
        if networks.memory is not None and not self.supports_memory:
            raise NotImplementedError(
                f"{type(self).__name__} does not support recurrent networks"
                " (memory) yet."
            )
        batch_norm = any(
            isinstance(arch, (tuple, list)) and "batchrenorm" in arch
            for arch in (networks.actor_architecture, networks.critic_architecture)
        )
        if batch_norm and not self.trains_batch_norm:
            raise ValueError(
                f"{type(self).__name__} runs its networks with their running"
                " statistics fixed, so a 'batchrenorm' layer would never learn"
                " them. CrossQ trains them; remove 'batchrenorm' here."
            )

    def _check_env_unit_actions(self, action_units: str, squash: bool) -> None:
        """Refuse action_units other than ACTION_UNITS, and "env" where some
        action stays in [-1, 1]: a squashed policy's, a replay's stored
        rows, an expert's, or where there is no box to act in."""
        if action_units not in ACTION_UNITS:
            raise ValueError(
                f"action_units is one of {ACTION_UNITS}, got {action_units!r}."
            )
        reasons = {
            "squash bounds the actions to [-1, 1]": squash,
            "a replay stores its actions in [-1, 1]": self.replays_transitions,
            "an expert acts in [-1, 1] units": getattr(self, "expert_policy", None)
            is not None,
            "discrete actions have no box": not self.env_args.continuous,
        }
        given = [reason for reason, holds in reasons.items() if holds]
        if given:
            raise ValueError(
                f"action_units='env' does not fit {type(self).__name__} here: "
                + "; ".join(given)
                + "."
            )

    def _make_environment(
        self,
        env_id: str | EnvType,
        env_params: Optional[EnvParams],
        n_envs: int,
        normalize_observations: bool,
        normalize_rewards: bool,
        reward_normalization_gamma: Optional[float],
        episode_length: Optional[int],
        action_repeat: int,
        observation_clip: Optional[float] = None,
    ) -> EnvironmentConfig:
        """The environment the agent trains on, its rewards normalised by
        the env wrapper and its observations by the agent."""
        if reward_normalization_gamma is not None and not normalize_rewards:
            raise ValueError(
                "reward_normalization_gamma sets how normalize_rewards normalises"
                " the rewards: pass normalize_rewards=True with it."
            )
        if observation_clip is not None and self.replays_transitions:
            raise ValueError(
                "observation_clip clips the observations an on-policy agent stores"
                " normalised; a replay agent normalises inside its networks,"
                " which do not clip."
            )
        if normalize_rewards and reward_normalization_gamma is None:
            # SB3's VecNormalize divides by the spread of the discounted
            # return; RL Zoo, CleanRL and PureJaxRL give it the agent's
            # discount. A constant reward's own spread is 0.
            reward_normalization_gamma = getattr(
                self, "gamma", REWARD_NORMALIZATION_GAMMA
            )
        env, env_params, env_id, continuous = prepare_env(
            env_id,
            env_params=env_params,
            normalize_obs=False,
            normalize_reward=normalize_rewards,
            gamma=reward_normalization_gamma,
            n_envs=n_envs,
            episode_length=episode_length,
            action_repeat=action_repeat,
        )
        if env_params_is_batched(env_params) and not self.supports_batched_env_params:
            raise ValueError(
                f"{type(self).__name__} takes one env_params for every copy of"
                " the environment; these carry one system per copy (a"
                " SystemClass sample). APG, DreamerV3 and TDMPC2 take"
                " per-copy systems; APG also samples them, with system_class."
            )
        return EnvironmentConfig(
            env=env,
            env_params=env_params,
            n_envs=n_envs,
            continuous=continuous,
            action_repeat=action_repeat,
            normalize_obs_in_agent=normalize_observations,
            store_normalized_obs=normalize_observations
            and not self.replays_transitions,
            observation_clip=observation_clip,
            keep_terminal_obs=self.keeps_terminal_obs,
        )

    def _set_up_extensions(self, extensions: Sequence[Extension]) -> None:
        """Build the agent's extension stack (composable research features:
        expert guidance, instrumentation...), which agents thread into
        make_train as a static argument and fold at the phase points of
        their training step; an empty stack is a true no-op
        (ajax.extensions.base). The extensions acting only in the controller
        move onto env_args."""
        self.extension_stack = ExtensionStack(extensions)
        self._check_extension_phases()
        # The expert door: an expert speaks env units, the agent reads it in
        # agent units, [-1, 1], as its own actions (checked raw above).
        self._experts_in_agent_units: dict[int, tuple[Any, Any]] = {}
        expert = getattr(self, "expert_policy", None)
        if expert is not None:
            self.expert_policy = self._in_agent_units(expert)
        self.extension_stack = self.extension_stack.with_experts(self._in_agent_units)
        self.env_args = self._env_args_with_controller_parts()
        # The action stage runs an action extension in one of its two slots.
        check_action_slots(self.extension_stack)
        self._refuse_expert_actions_as_gains()

        # An extension acting only in the controller (a feature, gain mode, a
        # warm-up, the action a replay stores) takes no part in the learner's
        # folds: no state, no key of its own. A residual policy stays: the
        # learner scores its executed actions.
        def controller_only(extension: Any) -> bool:
            phases = extension.implemented_phases()
            return bool(phases) and phases.issubset(CONTROLLER_PHASES)

        if any(controller_only(e) for e in self.extension_stack):
            self.extension_stack = ExtensionStack(
                [e for e in self.extension_stack if not controller_only(e)]
            )

    def _env_args_with_controller_parts(self) -> EnvironmentConfig:
        """env_args with the stack's parts that the controller
        (ajax.controller), which collection and evaluation run, acts with:
        the observation features, the action transform (residual RL, gain
        mode), the warm-up (ExpertWarmup) and the action a replay stores
        (StorePolicyAction)."""
        observers = observers_of(self.extension_stack)
        transforms = transforms_of(self.extension_stack)
        if len(transforms) > 1:
            raise ValueError(
                "An agent takes one action transform, got"
                f" {[e.name for e in transforms]}."
            )
        dim = None
        if transforms:
            expert = getattr(self, "expert_policy", None)
            with_features = self.env_args.replace(observers=observers)
            dim = transforms[0].policy_action_dim(with_features, expert)
        warmups = warmups_of(self.extension_stack)
        if len(warmups) > 1:
            raise ValueError(
                f"An agent takes one warm-up, got {[warmup.name for warmup in warmups]}."
            )
        choosers = replay_action_choosers_of(self.extension_stack)
        if len(choosers) > 1:
            raise ValueError(
                "An agent stores one action per replay row, got"
                f" {[chooser.name for chooser in choosers]}."
            )
        return self.env_args.replace(
            observers=observers,
            transforms=transforms,
            warmups=warmups,
            replay_action_choosers=choosers,
            policy_action_dim=dim,
        )

    def _refuse_expert_actions_as_gains(self) -> None:
        """Under gain mode the policy chooses gains, and an expert's actions,
        stored (a_expert) or called again, are env actions: an extension
        using them as the policy's would mix the two spaces."""
        mixers = [
            extension
            for extension in self.extension_stack
            if extension.uses_expert_actions_as_policy_actions()
        ]
        if self.env_args.policy_action_dim is not None and mixers:
            reason = "uses the expert's env actions where the policy's gains go"
            unwired = {type(mixer).__name__: reason for mixer in mixers}
            raise NotWired(
                f"{type(self).__name__} cannot run {sorted(unwired)} under gain"
                f" mode yet: each {reason}.",
                unwired,
            )

    def _in_agent_units(self, expert: Any) -> Any:
        """expert read in agent units (ExpertInAgentUnits),
        one wrapper per expert: an extension holding the agent's expert
        keeps holding the same object (reads_stored_expert_actions)."""
        if expert is None:
            return None
        if id(expert) not in self._experts_in_agent_units:
            wrapped = ExpertInAgentUnits.wrap(
                expert, self.env_args.env, self.env_args.env_params
            )
            # The raw expert is kept so its id is not reused.
            self._experts_in_agent_units[id(expert)] = (expert, wrapped)
        return self._experts_in_agent_units[id(expert)][1]

    def run_capabilities(self) -> frozenset[str]:
        """The capabilities of this run
        (ajax.extensions.capabilities.run_capabilities)."""
        return run_capabilities(
            self.capabilities,
            continuous=self.env_args.continuous,
            # Set before this initialiser by the agents that take one.
            has_expert=getattr(self, "expert_policy", None) is not None,
            num_critics=self.config.get("num_critics"),
            learning_starts=self.config.get("learning_starts"),
            keeps_rollout=self.keeps_last_rollout,
        )

    def _check_extension_phases(self) -> None:
        """Reject extensions this agent cannot run
        (ajax.extensions.base.check_extensions); without extensions
        there is nothing to check."""
        if not self.extension_stack:
            return
        check_extensions(
            type(self).__name__,
            self.extension_stack,
            self.run_capabilities(),
            self.supported_extension_phases,
            context=self.extension_context,
            pretrain_context=self.pretrain_context,
            buffer_fields=self.supported_buffer_fields,
            batch_keys=self.phase_batch_keys,
            agent_expert=getattr(self, "expert_policy", None),
            takes_expert_policy="expert_policy"
            in inspect.signature(type(self).__init__).parameters,
            stores_expert_actions=self.stores_expert_actions,
        )

    def resume_iteration_offset(self, initial_state: BaseAgentState) -> int:
        """Absolute index of the first scan iteration when resuming.

        train feeds it to the inner train function so a resumed run
        sees absolute iteration indices (see build_resumable_train).
        The default 0 restarts the indices at every train call; APG's
        per-stage cadence relies on this. Agents whose schedules follow the
        absolute tick (OwnReplayAgent) return their tick counter, a
        host-side int equal across seeds.
        """
        del initial_state
        return 0

    def resume_offset_kwargs(self, initial_state: BaseAgentState) -> dict:
        """resume_iteration_offset as the train function's keyword.
        Only passed when non-zero, so the default call is unchanged."""
        offset = int(self.resume_iteration_offset(initial_state))
        return {"iteration_offset": jnp.asarray(offset, jnp.int32)} if offset else {}

    def resumed_state(
        self, state: BaseAgentState, n_timesteps: int, train_options: dict
    ) -> BaseAgentState:
        """The state a resumed call of n_timesteps, with train's other
        options, continues from: state itself, but for a replay agent's
        replay, which grows to the uninterrupted run's."""
        del n_timesteps, train_options
        return state

    def _prepare_call(
        self,
        state: Optional[BaseAgentState],
        n_timesteps: int,
        start: int,
        horizon: int,
        train_options: dict,
    ) -> tuple[Optional[BaseAgentState], dict]:
        """What a train call of n_timesteps from timestep start starts from,
        once train has checked it and set its precision: the state it
        resumes (resumed_state), None for a fresh run, and the keywords the
        agent adds to its train function's (none here). horizon is the
        run's; train_options are train's other keywords."""
        del start, horizon
        if state is None:
            return None, {}
        return self.resumed_state(state, n_timesteps, train_options), {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        declared: set[str] = set(number_settings(cls))
        refused: dict[str, str] = {}
        switched: set[str] = set()
        derived: dict[str, tuple[tuple[str, str], ...]] = {}
        for base in reversed(cls.__mro__):
            declared.update(vars(base).get("sweepable", ()))
            refused.update(vars(base).get("unsweepable", {}))
            switched.update(vars(base).get("switched_off_when_built_on", ()))
            for name, targets in vars(base).get("derived_at_construction", {}).items():
                derived[name] = tuple(dict.fromkeys((*derived.get(name, ()), *targets)))
        cls.derived_at_construction = MappingProxyType(derived)
        cls.switched_off_when_built_on = frozenset(switched)
        if cls.refuses_sweeps is not None:
            declared.clear()
        cls.unsweepable = refused
        cls.sweepable = frozenset(declared.difference(refused))
        if not cls.inert.issubset(refused):
            # An inert setting's sweep is refused with its unsweepable reason.
            raise TypeError(f"{cls.__name__}: give each inert setting a reason.")

    def sweepable_fields(self) -> frozenset[str]:
        """The fields this agent's sweep may vary: the sweepable attribute, less
        those this configuration captures when built, and its extensions'
        ("MEW.speed", ajax.agents.sweep.extension_fields)."""
        return self.sweepable.union(extension_fields(self.extension_stack.extensions))

    def inert_settings(self) -> frozenset[str]:
        """The settings this configuration's training never reads (ASAC's
        target entropy under a fixed temperature): a sweep of one is refused
        with its unsweepable reason, where another setting outside the
        sweepable ones trains a program per value, each the same here."""
        return self.inert

    def member(self, values: Mapping[str, Any]) -> "ActorCritic":
        """This agent as one member of a sweep: the fields named in values
        set to them, traced numbers, and what construction built from them
        rebuilt (derived_at_construction: the optimiser configs, from the
        learning rates; ajax.agents.sweep). An extension's fields are set
        on a copy of it, in a stack of the member's own.

        The copy is not constructed again: a sweepable field is one no
        construction check reads, and a traced value could not be checked.
        The fields are set with the base object's attribute setter because a built
        agent's fields are frozen; the run config still logs what trains, since
        each member logs its own values."""
        member = copy.copy(self)
        extensions = self.extension_stack.extensions
        own = extension_fields(extensions)
        for name, value in values.items():
            if name not in own:
                object.__setattr__(member, name, value)
        if any(name in values for name in own):
            stack = ExtensionStack(extensions_with(extensions, values))
            object.__setattr__(member, "extension_stack", stack)
        for name, targets in self.derived_at_construction.items():
            if name not in values:
                continue
            for built, held in targets:
                rebuilt = getattr(member, built).replace(**{held: values[name]})
                object.__setattr__(member, built, rebuilt)
        return member

    def _rebuilt(self, values: Mapping[str, Any]) -> "ActorCritic":
        """This agent constructed again from its arguments (its run config)
        with the fields named in values set to them, an extension's too: as
        a separate run of a sweep's configuration is built."""
        takes = inspect.signature(type(self)).parameters
        arguments = {k: v for k, v in self.config.items() if k in takes}
        missing = [
            name
            for name, parameter in takes.items()
            if name not in arguments and parameter.kind is not parameter.VAR_KEYWORD
        ]
        if missing:
            raise TypeError(f"{type(self).__name__}'s run config lacks {missing}")
        extensions = arguments.get("extensions", ())
        own = extension_fields(extensions)
        arguments.update({k: v for k, v in values.items() if k not in own})
        if any(name in values for name in own):
            arguments["extensions"] = extensions_with(extensions, values)
        return type(self)(**arguments)

    def _check_sweep_once(
        self,
        configurations: Sequence[Mapping[str, float]],
        call: TrainCall,
        train_options: Mapping[str, Any],
        dtype: str,
    ) -> None:
        """_check_traced_members, skipped for a sweep it passed already with
        the same program (_CHECKED)."""
        program = self._program_key(True, call, train_options, dtype, None)
        sweep = (tuple(tuple(sorted(c.items())) for c in configurations), program)
        passed = _CHECKED.setdefault(self, set())
        if program is not None and sweep in passed:
            return
        self._check_traced_members(configurations, call, train_options, dtype)
        if program is not None:
            passed.add(sweep)

    def _check_traced_members(
        self,
        configurations: Sequence[Mapping[str, float]],
        call: TrainCall,
        train_options: Mapping[str, Any],
        dtype: str,
    ) -> None:
        """Refuse a sweep whose fields tracing its members shows it cannot
        vary in one program (ajax.agents.sweep.traced_refusals), before any
        compilation: one trace of a member, and one of a member of the agent
        built with other values from the sweep."""
        first = configurations[0]
        extensions = self.extension_stack.extensions
        places = extension_fields(extensions)
        key, index = jax.random.PRNGKey(0), jnp.asarray(0)

        def program(agent: ActorCritic, names: Sequence[str]) -> Any:
            values = {name: jnp.asarray(first[name], jnp.float32) for name in names}
            # Without train's checkpoint_path: it cuts the loop into pieces it
            # times, so two traces of one program could differ.
            agent = copy.copy(agent)
            agent.stops_on = None
            # Its updates gated, not planned: a call that ends before its
            # first update (a resume's n_timesteps=0 skeleton) plans none, and
            # every setting only an update reads would look unused.
            agent.plans_ticks = False
            run = agent._make_member_runner(True, call, train_options)

            # The values last: the program's inputs past the first three
            # (key, index, seed) are the swept fields.
            def traced(key: Any, index: Any, seed: Any, values: dict) -> Any:
                return run(key, index, values, seed)

            return jax.make_jaxpr(traced)(key, index, index, values), 3

        def own_value(name: str) -> Any:
            if name in places:
                place, field = places[name]
                return getattr(extensions[place], field)
            return getattr(self, name)

        def as_built(own: Any, value: float) -> Any:
            # A separate run's argument: the type the agent was given.
            if isinstance(own, bool):
                return bool(value)
            if isinstance(own, int) and float(value).is_integer():
                return int(value)
            return value

        built_with: dict[str, Any] = {}
        for name in first:
            if name in self.switched_off_when_built_on:
                continue
            own = own_value(name)
            others = [c[name] for c in configurations if c[name] != own]
            if others:
                built_with[name] = as_built(own, others[0])

        def program_built_with(changes: Mapping[str, Any], names: Sequence[str]) -> Any:
            agent = self._rebuilt(changes)
            agent.set_compute_dtype(dtype)
            agent.unrolls_ticks = self.unrolls_ticks
            return program(agent, names)

        refused = traced_refusals(
            list(first), partial(program, self), built_with, program_built_with
        )
        if refused:
            reasons = "".join(f"\n- {name}: {why}." for name, why in refused.items())
            raise ValueError(
                f"{type(self).__name__} cannot sweep {', '.join(refused)} in one"
                f" program, as tracing its members shows:{reasons}\nA setting the"
                " program keeps fixed takes one train call per value."
            )

    def use_precision(self, precision: Optional[str], devices: Any = None) -> str:
        """Set this call's compute dtype from train's precision (None:
        default_precision) on devices, record it in the run
        config, and return it: "float32" or "bfloat16"
        (ajax.precision.resolve_precision)."""
        requested = self.default_precision if precision is None else precision
        network_args = getattr(self, "network_args", None)
        if requested == "bfloat16" and getattr(network_args, "cnn_image_shape", None):
            # The image encoder has no dtype and replaces the hidden layers
            # bfloat16 reaches, so the run would compute in float32 while
            # recording bfloat16.
            raise ValueError(
                f"{type(self).__name__} reads images through a float32 image"
                " encoder, and bfloat16 reaches no other layer of its networks:"
                " train with precision='float32'."
            )
        dtype = resolve_precision(requested, devices)
        self.set_compute_dtype(dtype)
        # An agent written without a run config or network config (a test's
        # minimal one) trains in float32 as before.
        config = getattr(self, "config", None)
        if config is not None:
            config.update(precision=dtype)
        return dtype

    def use_devices(
        self,
        devices: Optional[list],
        n_members: int,
        in_python: bool,
        logging_config: Any,
        runs_at_once: Optional[int] = None,
    ) -> Optional[list]:
        """This call's devices: those given, else every CPU device of a CPU
        run that JAX shows as several (cpu_devices_to_split), else
        None. Members that share JAX's one CPU device hear how to split them
        (cpu_split_hint), once per line that calls train. The run
        config records how many devices train the members."""
        if devices is None:
            backend = jax.default_backend()
            cpu_devices = jax.devices("cpu") if backend == "cpu" else []
            devices = cpu_devices_to_split(
                n_members,
                in_python,
                logging_config,
                backend,
                cpu_devices,
                runs_at_once,
            )
            hint = cpu_split_hint(
                n_members,
                in_python,
                logging_config,
                backend,
                cpu_devices,
                runs_at_once,
                usable_cores=usable_cores(),
                count_chosen=cpu_device_count_chosen(),
            )
            if hint is not None:
                warn_user(hint)
        config = getattr(self, "config", None)
        if config is not None:
            config.update(devices=min(n_members, len(devices)) if devices else 1)
        return devices

    def set_compute_dtype(self, dtype: str) -> None:
        """Build the networks of the next call to compute in dtype: the
        shared networks read it from network_args; an agent with
        networks of its own overrides this."""
        network_args = getattr(self, "network_args", None)
        if network_args is not None:
            self.network_args = network_args.replace(
                compute_dtype=None if dtype == "float32" else dtype
            )

    def get_make_train(self) -> Callable:
        """make_train with the agent's own arguments (train_kwargs); train
        passes the call's options (a TrainCall) and the rest."""
        return partial(self.make_train, **self.train_kwargs)

    def smallest_evaluation_spacing(self) -> int:
        """The environment steps of one iteration, between two of which a
        run can evaluate: one step in each env."""
        return self.env_args.n_envs

    @records_run_stats
    def train(
        self,
        seed: int | Sequence[int] = 42,
        n_timesteps: int = int(1e6),
        num_episode_test: int = 10,
        logging_config: Union[LoggingConfig, None, str] = "default",
        on_ids_ready: Optional[Callable] = None,
        initial_state: Optional[BaseAgentState] = None,
        total_timesteps: Optional[int] = None,
        sweep: Optional[Sweep] = None,
        devices: Optional[Sequence[Any]] = None,
        precision: Optional[str] = None,
        runs_at_once: Optional[int] = None,
        unroll_ticks: bool = False,
        checkpoint_path: Optional[str] = None,
        checkpoint_every: float = SAVE_SECONDS,
        **kwargs,
    ) -> tuple[BaseAgentState, Any]:
        """
        Train the agent, every seed at once (or runs_at_once at a time).

        Args:
            seed: One seed, or several: each trains a run of its own, all
                in the same compiled program.
            n_timesteps (int): Timesteps this call trains for. An agent
                that trains in iterations (an on-policy rollout of n_envs x
                n_steps steps) trains the whole iterations it holds, at
                least one, and warns when it is not a whole number of them.
            num_episode_test (int): Number of episodes for evaluation during training.
            logging_config: the evaluation and logging
                (ajax.logging.LoggingConfig): the policy is evaluated
                every log_frequency steps on num_episode_test
                episodes, each run logs to the config's backends, and
                the returned out holds the evaluations. Not given ("default"):
                about ten evaluations over the call, a printed line for
                each, no backend. None: no evaluation, no log and
                nothing printed.
            on_ids_ready: Called once before training with the runs'
                identifiers, one per member, in order (an empty list
                without a logging_config): the ids its backends file
                each run under.
            initial_state: a state (or (state, out)) train returned,
                to resume from: the run continues from its timestep.
            total_timesteps: the whole run's horizon, which every schedule
                (training fraction, extensions, exploration, the logging's
                end) runs over; None: this call's end, its start (0, or
                the resumed timestep) plus n_timesteps. Pass the same
                horizon to every call of a run split into calls of whole
                iterations to follow the schedules of one call and end
                where it ends.
            sweep: hyperparameter configurations trained with every seed,
                all in this one program (ajax.agents.sweep): a dict of
                value lists, whose grid is trained, or a list of
                configurations, over the agent's sweepable fields
                (sweepable_fields), its extensions' named
                "CLASS.FIELD" ({"MEW.speed": [1e-6, 1e-4]}). A
                sweep resumes with the same seed and sweep. The agent's
                other settings, those that change shapes or the program
                (actor_architecture, batch_size, n_envs), group the
                configurations: each group of their values trains as a
                sweep of the agent built with them, one group after
                another. The state is then a list, one per group in the
                order their values first appear, which resumes the call; the
                evaluations are joined in the sweep's order, and need the
                groups to evaluate at the same steps.
            devices: JAX devices (jax.devices()) to split the members
                over, each training a slice of them at the same time; the
                results come back on the first. A member trains as it does
                on one device, but for rounding. None: the default
                device trains them all, except on a CPU that JAX shows as
                several devices (JAX_NUM_CPU_DEVICES, set before JAX
                starts): several members then split over all of them, but
                for a Gymnasium environment, an evaluation_device or
                runs_at_once.
                The run config records how many devices trained
                (devices).
            precision: what the networks compute in (ajax.precision):
                "float32"; "bfloat16", mixed precision (parameters,
                optimiser, heads, losses and targets stay float32); or
                "auto", bfloat16 where every device has bfloat16 units
                (NVIDIA compute capability 8.0 or more, TPU), else float32.
                None: the agent's original code's precision
                (default_precision). The run config records the
                result; a run may resume in another precision.
            runs_at_once: the runs (the members) train in consecutive
                groups of this many, one group after another, each as it
                would with all of them at once, but for rounding: on a GPU,
                a group can fit a cache that all the runs overflow. None:
                every run at once. Takes no devices option.
            unroll_ticks: for an agent updating every few steps (DQN's
                train_frequency), the steps between two updates are
                compiled one after another instead of as a loop: on a GPU
                they then run in one CUDA graph, faster per step but longer
                to compile (measurements in the performance guide). For long
                runs on a GPU; nothing changes on a CPU or on other agents.
            checkpoint_path: a file the run saves itself to, over the one
                file, every checkpoint_every seconds of training and on
                SIGINT or SIGTERM (Ctrl-C, a job stopped, a reboot), each at
                the end of a piece of ticks (ajax.interrupt). After a
                save that came due training goes on; after a signal it
                raises ajax.interrupt.TrainingInterrupted. The same call
                made again resumes from the file, returns what the call
                would have returned uninterrupted (but for float32
                rounding) and removes the file. A second signal stops at
                once, saving nothing. Takes no runs_at_once,
                devices or Gymnasium environment
                (docs/guide/checkpoints.md).
            checkpoint_every: seconds of training between two saves to
                checkpoint_path (15 minutes).

        Returns (state, out), each leaf with a leading axis over the
        members: the seeds, or the sweep's configurations, each over the
        seeds, as the members attribute lists them. On the
        shared loop (ajax.agents.loop) out is None with
        logging_config=None, else the evaluations
        (ajax.logging.progress.Evaluations: the dict of every logged
        name, with returns and timesteps).
        """
        # The call's own arguments, read before any other local exists: a
        # local of this body would reach the calls below as a train option.
        options = dict(locals())
        for name in ("self", "kwargs", "__class__"):
            options.pop(name, None)
        shaped = self._shape_fields(sweep)
        if shaped:
            return self._train_shape_groups(shaped, options, kwargs)
        if checkpoint_path is not None:
            del options["checkpoint_path"], options["checkpoint_every"]
            return self._train_with_checkpoint(
                checkpoint_path, checkpoint_every, options, kwargs
            )
        seeds = checked_seeds(seed)
        in_python = steps_in_python(self.env_args.env)
        initial_state = self._check_call(num_episode_test, initial_state, kwargs)
        devices = checked_devices(devices, in_python, logging_config)
        if takes_seed(self.env_args.env):
            check_seeded_env(in_python, logging_config)
        runs_at_once = checked_runs_at_once(runs_at_once, devices, in_python)
        dtype = self.use_precision(precision, devices)
        # The next make_train builds its loop with it (TrainLoop.unroll_ticks).
        self.unrolls_ticks = bool(unroll_ticks)
        swept, pairs = self._plan_members(
            sweep, seeds, initial_state, in_python, logging_config
        )
        devices = self.use_devices(
            devices, len(pairs), in_python, logging_config, runs_at_once
        )
        counters = (
            {}
            if initial_state is None
            else shared_counters(initial_state, self.per_seed_update_counts)
        )
        # The call trains from the run's timestep to its end, its schedules
        # run to the horizon.
        start = int(counters.get("timestep", 0))
        end = start + n_timesteps
        horizon = run_horizon(start, n_timesteps, total_timesteps)
        given = initial_state
        initial_state, call_arguments = self._prepare_call(
            given, n_timesteps, start, horizon, kwargs
        )
        if given is not None:
            release_replaced(given, initial_state)
        call = TrainCall(
            total_timesteps=horizon,
            num_episode_test=num_episode_test,
            start_timestep=start,
            end_timestep=None if end == horizon else end,
            members_at_once=members_at_once(
                len(pairs), in_python, runs_at_once, devices
            ),
        )
        # The agent's own options for its train function: train's other
        # keywords and those the call's preparation adds.
        # A key both give is refused, as a call given it twice would be: one
        # value would otherwise be dropped without a word.
        twice = sorted(set(kwargs).intersection(call_arguments))
        if twice:
            raise TypeError(
                f"{type(self).__name__}'s train function got {', '.join(twice)}"
                " both from train's keywords and from the call's preparation."
            )
        train_options = dict(kwargs)
        train_options.update(call_arguments)
        # Checked when the sweep started: a resumed one keeps its fields.
        if swept and given is None:
            self._check_sweep_once(
                [configuration for configuration, _ in pairs],
                dataclasses.replace(call, run_ids=[]),
                train_options,
                dtype,
            )
        logging_config, printer = self._start_logging(
            logging_config, pairs, n_timesteps, end, horizon, in_python, runs_at_once
        )
        if on_ids_ready is not None:
            on_ids_ready(self.run_ids)
        call = dataclasses.replace(
            call, run_ids=self.run_ids, logging_config=logging_config
        )
        run, members, hooks = self._member_runner(
            swept, call, train_options, dtype, devices
        )

        values = member_values([configuration for configuration, _ in pairs])
        index = jnp.arange(len(pairs))
        member_seeds = jnp.array([s for _, s in pairs])
        keys = jax.vmap(jax.random.PRNGKey)(member_seeds)
        batched: tuple = (keys, index, values, member_seeds)
        train_members: Callable = members
        if initial_state is not None:
            offset_kwargs = self.resume_offset_kwargs(initial_state)
            initial_state = strongly_typed(initial_state)

            def resume(unbatched: tuple, *member: Any) -> Any:
                # Copies: the training program takes over the buffers of the
                # state the counters go into, and each device's slice
                # passes through here.
                return resumed(run, *jax.tree.map(jnp.copy, unbatched), *member)

            def resumed(
                run, counters, offset_kwargs, shared, key, index, values, seed, state
            ):
                state = with_shared_leaves(state, shared)
                state = with_shared_counters(state, counters)
                return run(
                    key,
                    index,
                    values,
                    seed,
                    initial_state=state,
                    resume_from_state=True,
                    **offset_kwargs,
                )

            # The offset and the shared counters are unbatched (in_axes
            # None): every schedule and gate derived from them must stay
            # unbatched under the vmap. So are the leaves the seeds share,
            # as in the fresh run: those equal on every seed
            # (seed_shared_leaves) the program keeps unbatched
            # (kept_unbatched). The probe closes over the offset, a number
            # the chunked train reads on the host. An env stepped in Python
            # trains seed by seed, under no vmap.
            batched = (keys, index, values, member_seeds, initial_state)
            shared = seed_shared_leaves(initial_state)
            if shared and not in_python:
                # The probe traces the training without running it, so
                # without the stop: the stop would time the traced pieces and
                # start its save timer there, and save after the call's first
                # real piece (250 packed SAC Hopper runs trained one tick an
                # hour). A sweep's members are built in the trace.
                stop, self.stops_on = self.stops_on, None
                try:
                    traced = self._member_runner(
                        swept, call, train_options, dtype, devices
                    ).run
                    kept = kept_unbatched_once(
                        traced,
                        partial(resumed, traced, counters, offset_kwargs, shared),
                        (counters, offset_kwargs, shared),
                        batched,
                    )
                finally:
                    self.stops_on = stop
                if kept is not None:
                    shared = {i: leaf for i, leaf in shared.items() if kept[i]}
            train_members = partial(
                jax.vmap(resume, in_axes=(None, 0, 0, 0, 0, 0)),
                (counters, offset_kwargs, shared),
            )

        # A kept program started the logging worker when it was built: each
        # call starts it again, as the last call's end stopped it.
        if isinstance(logging_config, LoggingConfig) and logging_config.backend:
            start_async_logging()
        hooks.busy = True
        try:
            if in_python and initial_state is not None:
                result = _seed_by_seed(
                    partial(
                        run,
                        values={},
                        seed=None,
                        resume_from_state=True,
                        **self.resume_offset_kwargs(initial_state),
                    ),
                    keys,
                    index,
                    self.env_args.env,
                    initial_state,
                )
            elif in_python:
                result = _seed_by_seed(
                    partial(run, values={}, seed=None),
                    keys,
                    index,
                    self.env_args.env,
                )
            elif runs_at_once is not None:
                result = train_in_groups(train_members, batched, runs_at_once)
            else:
                result = train_on_devices(train_members, batched, devices)
            # Block until all XLA computation and debug.callbacks complete,
            # then drain and stop the logging worker.  Calling
            # stop_async_logging() inside the vmapped function was wrong: it
            # ran as a Python side effect during vmap *tracing* (before any
            # training executed), killing the worker before any log events
            # were queued.
            jax.block_until_ready(result)
        except BaseException:
            stopped(printer)
            raise
        finally:
            hooks.busy = False
        stop_async_logging()
        state, out = self._labelled(finished(result, printer))
        # Strong: a fresh run returns a few counters weakly typed, a resumed
        # one strong, and a jit of the state compiles a program for each.
        state = kept_structure(self, strongly_typed(state))
        self.check_result(state, out)
        return state, out

    def check_result(self, state: Any, out: Any) -> None:
        """Called with what each train call returns, before it returns, to
        refuse or warn about a run its family cannot vouch for. A
        checkpointed call checks each of the calls it trains in, not their
        joined result. Nothing to check by default."""
        del state, out

    def _shape_fields(self, sweep: Optional[Sweep]) -> frozenset[str]:
        """The fields sweep names that are settings of this agent outside its
        sweepable and inert ones: each of their values builds a program of
        its own (train's sweep). None on an agent whose train refuses every sweep."""
        if sweep is None or self.refuses_sweeps is not None:
            return frozenset()
        names = sweep if isinstance(sweep, Mapping) else next(iter(sweep), {})
        takes = set(inspect.signature(type(self)).parameters).difference({"extensions"})
        outside = takes.intersection(names).difference(self.sweepable_fields())
        return frozenset(outside.difference(self.inert_settings()))

    def _train_shape_groups(
        self, shaped: frozenset[str], options: dict, kwargs: dict
    ) -> tuple[Any, Any]:
        """train over a sweep of settings that change shapes: each group of
        their values (ajax.agents.sweep.shape_groups) trains as an ordinary
        sweep of the agent built with them, one after another, and the
        evaluations are joined in the sweep's order."""
        named = ", ".join(sorted(shaped))
        for option in ("checkpoint_path", "on_ids_ready"):
            if options[option] is not None:
                raise ValueError(
                    f"A sweep of {named}, settings that change shapes, trains a"
                    f" program per value one after another: it takes no {option}."
                )
        found = sweep_configurations(options["sweep"], any_value=shaped)
        groups = shape_groups(found, shaped)
        given = options["initial_state"]
        if isinstance(given, tuple) and len(given) == 2:
            given = given[0]
        if given is not None and not (
            isinstance(given, list) and len(given) == len(groups)
        ):
            raise ValueError(
                f"A sweep of {named} resumes from the list of states it returned,"
                f" one per group of their values ({len(groups)} here)."
            )
        sweeps = []
        for values, places in groups:
            rest = [
                {k: v for k, v in found[place].items() if k not in shaped}
                for place in places
            ]
            if not rest[0] and len(rest) > 1:
                raise ValueError(f"The sweep repeats {values}: it would train twice.")
            sweeps.append(rest if rest[0] else None)
        seeds = checked_seeds(options["seed"])
        states: list[Any] = []
        outs: list[Any] = []
        group_ids: list[str] = []
        for place, (values, _) in enumerate(groups):
            agent = self._rebuilt(values)
            options.update(
                sweep=sweeps[place],
                initial_state=None if given is None else given[place],
            )
            state, out = agent.train(**options, **kwargs)
            first = outs[0] if outs else out
            if isinstance(out, Evaluations) and not np.array_equal(
                out[TIMESTEP][0], first[TIMESTEP][0]
            ):
                raise ValueError(
                    f"The groups {groups[0][0]} and {values} evaluate at other"
                    f" steps ({first[TIMESTEP][0]} and {out[TIMESTEP][0]}): give"
                    " logging_config a log_frequency each group's iterations divide."
                )
            states.append(state)
            outs.append(out)
            group_ids.extend(agent.run_ids)
        rows = caller_rows(groups, len(seeds))
        self.members = [member_row(c, s) for c in found for s in seeds]
        self.run_ids = [group_ids[row] for row in rows] if group_ids else []
        joined: Any = outs
        if all(out is None for out in outs):
            joined = None
        elif all(isinstance(out, Evaluations) for out in outs):
            joined = Evaluations(
                (name, np.concatenate([np.asarray(o[name]) for o in outs])[rows])
                for name in outs[0]
            )
        return self._labelled((states, joined))

    def _labelled(self, result: tuple[Any, Any]) -> tuple[Any, Any]:
        """train's (state, out), its evaluations labelled with this call's
        members, which the next call on the agent replaces."""
        state, out = result
        if isinstance(out, Evaluations):
            out.members = list(self.members)
        return state, out

    #: train's checkpoint_path: the request the call's loop stops on.
    stops_on: Optional[StopRequest] = None

    #: How its loop runs its ticks (TrainLoop.plans_ticks).
    plans_ticks: Optional[bool] = None

    #: Whether train's loop stops between chunks (ajax.agents.loop).
    stops_between_chunks: ClassVar[bool] = False

    def _train_with_checkpoint(
        self, path: str, every: float, options: dict, kwargs: dict
    ) -> tuple[Any, Any]:
        """train called with the same options and keyword arguments, through
        the file at path (train's checkpoint_path): resumed from it when it
        is there, saved to it every N seconds (the argument every) and on a
        signal."""
        if options["runs_at_once"] is not None or options["devices"] is not None:
            raise ValueError(
                "checkpoint_path stops every member at one tick: it takes no"
                " runs_at_once or devices."
            )
        if steps_in_python(self.env_args.env):
            raise ValueError(
                "A Gymnasium environment trains its seeds one after another:"
                " no checkpoint_path."
            )
        if not self.stops_between_chunks or getattr(self, "returns_iterations", False):
            raise ValueError(
                f"{type(self).__name__} trains in one program: no checkpoint_path."
            )
        given = options["initial_state"]
        if isinstance(given, tuple) and len(given) == 2:
            given = given[0]
        per_seed = self.per_seed_update_counts
        start = (
            0
            if given is None
            else int(shared_counters(given, per_seed).get("timestep", 0))
        )
        end = start + options["n_timesteps"]
        horizon = run_horizon(start, options["n_timesteps"], options["total_timesteps"])
        call = {
            "start": start,
            "end": end,
            "horizon": horizon,
            "seeds": list(checked_seeds(options["seed"])),
            "sweep": repr(options["sweep"]),
        }
        # What decides the evaluations joined across a resume. Kept apart
        # from the call, which files written before it was recorded lack.
        logging_config = options["logging_config"]
        evaluation = {
            "num_episode_test": options["num_episode_test"],
            "log_frequency": getattr(logging_config, "log_frequency", logging_config),
            "evaluate_last_fifth_only": getattr(
                logging_config, "evaluate_last_fifth_only", None
            ),
        }
        out = None
        with stop_on_signals(StopRequest(save_every=every)) as stop:
            if os.path.exists(path):
                saved = read_call(path)
                if saved["call"] != call:
                    raise ValueError(
                        f"{path} holds an interrupted call {saved['call']}, not this"
                        f" one {call}: remove it to train afresh."
                    )
                changed = (
                    []
                    if saved["agent"] is None
                    else changed_arguments(saved["agent"], self)
                )
                for name, value in saved.get("evaluation", {}).items():
                    if evaluation.get(name) != value:
                        changed.append(
                            f"{name}: saved {value!r}, new {evaluation.get(name)!r}"
                        )
                if changed:
                    raise ValueError(
                        f"{path} holds a run interrupted under other settings"
                        f" ({'; '.join(changed)}): remove it to train afresh."
                    )
                skeleton, _ = self.train(
                    seed=options["seed"],
                    n_timesteps=0,
                    logging_config=None,
                    total_timesteps=horizon,
                    sweep=options["sweep"],
                    precision=options["precision"],
                    **kwargs,
                )
                options["initial_state"] = restore_into(skeleton, path)
                out, stop.piece = saved["out"], saved["piece"]
            printer = None
            if logging_config == "default" and options["n_timesteps"] >= 1:
                # Resolved once, from the whole call: each piece after a save
                # evaluates where the call that never saved does, under one
                # printer, not ten times over what is left.
                seeds = call["seeds"]
                configurations = sweep_configurations(options["sweep"]) or [{}]
                options["logging_config"], printer = run_logging(
                    logging_config,
                    type(self).__name__,
                    [run_seed for _ in configurations for run_seed in seeds],
                    options["n_timesteps"],
                    end,
                    together=True,
                    iteration_steps=self.smallest_evaluation_spacing(),
                    groups=[
                        configuration_label(c) for c in configurations for _ in seeds
                    ],
                )
            # Each stop saves the run over the one file; a save that came
            # due (no signal) goes on from the state it saved.
            try:
                while True:
                    state = options["initial_state"]
                    if state is not None and not isinstance(state, tuple):
                        timestep = int(shared_counters(state, per_seed)["timestep"])
                        options.update(
                            n_timesteps=end - timestep, total_timesteps=horizon
                        )
                    self.stops_on = stop
                    try:
                        state, new = self.train(**options, **kwargs)
                    finally:
                        self.stops_on = None
                    out = joined_evaluations(out, new)
                    if stop.stopped_at is None:
                        break
                    record = {
                        "call": call,
                        "evaluation": evaluation,
                        "out": out,
                        "piece": stop.piece,
                    }
                    began = time.monotonic()
                    save_checkpoint(state, path, self, call=record)
                    if time.monotonic() - began > SLOW_SAVE_SECONDS:
                        warn_user(
                            f"Saving {path} took {time.monotonic() - began:.0f} s: a"
                            " stop on SIGTERM may not finish within a reboot's grace"
                            " (systemd's default is 90 s)."
                        )
                    if stop.signum is not None:
                        raise TrainingInterrupted(path, stop.signum)
                    stop.saved()
                    options["initial_state"] = state
            except BaseException:
                stopped(printer)
                raise
        if printer is not None:
            printer.close(out)
        for leftover in (path, path + ".tmp"):
            if os.path.exists(leftover):
                os.remove(leftover)
        return self._labelled((state, out))

    def _check_call(
        self,
        num_episode_test: int,
        initial_state: Any,
        train_options: Mapping[str, Any],
    ) -> Optional[BaseAgentState]:
        """The state train resumes (None: a fresh run), once the call's
        options, episodes and resume are checked."""
        self._check_train_options(train_options)
        if not self.trains_online and train_options.get("offline_data") is None:
            raise ValueError(
                f"{type(self).__name__} trains offline only: call"
                " train_offline(dataset, n_updates)."
            )
        if num_episode_test < 1:
            raise ValueError(
                f"num_episode_test={num_episode_test}: an evaluation"
                " averages at least one episode. Pass logging_config=None"
                " for a run without evaluations."
            )

        # agent.train() returns (state, out): accept either form.
        if isinstance(initial_state, tuple) and len(initial_state) == 2:
            initial_state = initial_state[0]
        return initial_state

    def _plan_members(
        self,
        sweep: Optional[Sweep],
        seeds: list[int],
        initial_state: Any,
        in_python: bool,
        logging_config: Any,
    ) -> tuple[bool, list[tuple[dict, int]]]:
        """Whether a sweep varies the call's members, and the members:
        (configuration, seed) pairs, which self.members records."""
        found = sweep_configurations(sweep)
        if found and self.refuses_sweeps is not None:
            raise ValueError(
                f"{type(self).__name__} trains no sweep: {self.refuses_sweeps}"
                " Train one call per configuration."
            )
        if found:
            reasons = dict(self.unsweepable)
            for extension in self.extension_stack.extensions:
                for field, why in type(extension).unsweepable.items():
                    reasons[f"{type(extension).__name__}.{field}"] = why
            check_sweep(
                type(self).__name__, self.sweepable_fields(), list(found[0]), reasons
            )
            # Each extension's own checks read its swept values, as a separate
            # run's construction would (MEW: a speed not negative).
            for configuration in found:
                extensions_with(self.extension_stack.extensions, configuration)
            if in_python:
                raise ValueError(
                    "A Gymnasium environment trains its seeds one after"
                    " another: a sweep trains its members in one program."
                )
            if getattr(logging_config, "evaluation_device", None) is not None:
                raise ValueError(
                    "A sweep's members evaluate between chunks of training: a"
                    " sweep takes no evaluation_device."
                )
        # Configuration-major: each configuration over the seeds.
        pairs = [
            (configuration, run_seed)
            for configuration in (found or [{}])
            for run_seed in seeds
        ]
        if initial_state is not None:
            rows = int(jax.tree.leaves(initial_state)[0].shape[0])
            if rows != len(pairs):
                raise ValueError(
                    f"The state holds {rows} members and this call's seeds and"
                    f" sweep make {len(pairs)}: a run resumes with the same"
                    " seed and sweep."
                )
        self.members = [member_row(configuration, s) for configuration, s in pairs]
        return bool(found), pairs

    def _start_logging(
        self,
        logging_config: Any,
        pairs: list[tuple[dict, int]],
        n_timesteps: int,
        end: int,
        horizon: int,
        in_python: bool,
        runs_at_once: Optional[int] = None,
    ) -> tuple[Any, Any]:
        """The logging config the train function takes and the printer of
        the call's lines; under a LoggingConfig, a run for each member, and
        its progress written where labd asks (with_progress_file)."""
        logging_config, printer = run_logging(
            logging_config,
            type(self).__name__,
            [run_seed for _, run_seed in pairs],
            n_timesteps,
            end,
            together=not in_python,
            runs_at_once=runs_at_once,
            iteration_steps=self.smallest_evaluation_spacing(),
            groups=[configuration_label(configuration) for configuration, _ in pairs],
        )
        title_process()
        if n_timesteps >= 1:
            all_at_once = runs_at_once is None or runs_at_once >= len(pairs)
            logging_config = with_progress_file(
                logging_config,
                len(pairs),
                together=not in_python and all_at_once,
                span=((end - n_timesteps) / horizon, end / horizon),
            )
        if isinstance(logging_config, LoggingConfig):
            logging_config = logging_config.with_agent_config(self.config)
            self.run_ids = [new_run_id() for _ in pairs]
            for run_id, (configuration, run_seed) in zip(
                self.run_ids, pairs, strict=False
            ):
                # Each member's run config holds its own values.
                init_logging(
                    run_id,
                    logging_config.with_agent_config(configuration),
                    run_seed=int(run_seed),
                )

        else:
            self.run_ids = []
        return logging_config, printer

    def __setattr__(self, name: str, value: Any) -> None:
        # A setting assigned a new value can change the program: the runners
        # built from the old one go (_RUNNERS).
        if name not in CALL_ATTRIBUTES and not unchanged(
            self.__dict__.get(name, _MISSING), value
        ):
            _RUNNERS.pop(self, None)
            _CHECKED.pop(self, None)
        object.__setattr__(self, name, value)

    def _program_key(
        self,
        swept: bool,
        call: TrainCall,
        train_options: Mapping[str, Any],
        dtype: str,
        devices: Optional[Sequence[Any]],
    ) -> Optional[tuple]:
        """What of a call makes its program beyond the agent's settings: the
        call (its callbacks only as present or not, its runs only as a
        count), its options and what train set on the agent for it. None
        for a call that cannot reuse one: a key that cannot be hashed (an
        array among the options, an evaluation device, whose evaluator keeps
        threads of its own), or an env stepped in Python (Gymnasium), whose
        host copies keep their episodes between steps."""
        key = (
            swept,
            dataclasses.replace(
                call, run_ids=None, logging_config=static_logging(call.logging_config)
            ),
            len(call.run_ids or ()),
            tuple(sorted(train_options.items())),
            dtype,
            None if devices is None else tuple(devices),
            getattr(self, "unrolls_ticks", False),
            getattr(self, "stops_on", None),
            jax.config.jax_enable_x64,
        )
        try:
            hash(key)
        except TypeError:
            return None
        return None if steps_in_python(self.env_args.env) else key

    def _member_runner(
        self,
        swept: bool,
        call: TrainCall,
        train_options: Mapping[str, Any],
        dtype: str,
        devices: Optional[Sequence[Any]],
    ) -> MemberProgram:
        """_make_member_runner's runner, the function training the members
        and the hooks its callbacks report through, set for this call: the
        ones an earlier call with the same key (_program_key) built when
        there are. A sweep's members build their train function in the
        vmap's trace, from their values: one jit of the vmap keeps that
        trace."""
        key = self._program_key(swept, call, train_options, dtype, devices)
        runners = _RUNNERS.setdefault(self, {})
        found = None if key is None else runners.pop(key, None)
        if found is not None and found.hooks.busy:
            runners[key], found, key = found, None, None
        if found is None:
            hooks = CallHooks()
            run = self._make_member_runner(
                swept, dataclasses.replace(call, hooks=hooks), train_options
            )
            members = jax.jit(jax.vmap(run)) if swept else jax.vmap(run)
            found = MemberProgram(run, members, hooks)
        if key is not None:
            runners[key] = found
            while len(runners) > KEPT_RUNNERS:
                del runners[next(iter(runners))]
        found.hooks.set_for(call.logging_config, call.run_ids)
        return found

    def _make_member_runner(
        self,
        swept: bool,
        call: TrainCall,
        train_options: Mapping[str, Any],
    ) -> Callable:
        """run(key, index, values, seed, then the options), one member's training:
        its train function takes the call and the agent's own options, on the
        member's configs and extensions. An env varying with the seed
        (takes_seed) trains each member on its own (with_seed)."""
        seeded = takes_seed(self.env_args.env)

        def make_train(agent: ActorCritic) -> Callable:
            return agent.get_make_train()(call, **train_options)

        # A sweep's members, or the seeds of an env varying with them, each
        # build their train function while the vmap traces it, from their
        # own values (member) and env; otherwise it is built once, here.
        if swept or seeded:

            def run(
                key: Any, index: Any, values: dict, seed: Any, **options: Any
            ) -> Any:
                agent = self.member(values) if swept else copy.copy(self)
                if seeded:
                    env = with_seed(self.env_args.env, seed)
                    env_args = self.env_args.replace(env=env)
                    object.__setattr__(agent, "env_args", env_args)
                return make_train(agent)(key, index, **options)

        else:
            train_jit = make_train(self)

            def run(
                key: Any, index: Any, values: dict, seed: Any, **options: Any
            ) -> Any:
                del values, seed  # no sweep, an env the same for every seed
                return train_jit(key, index, **options)

        return run

    def _check_train_options(self, options: Mapping[str, Any]) -> None:
        """Refuse a keyword neither train nor this agent's train function
        takes, before anything is built: left to the train function, the
        error comes after the logging has started and names an internal."""
        parameters = inspect.signature(self.get_make_train()).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()):
            return
        # The call itself (a TrainCall) is positional: no keyword reaches it.
        takes = {
            name
            for name, parameter in parameters.items()
            if parameter.kind is not inspect.Parameter.POSITIONAL_ONLY
        }
        own = [
            name
            for name in inspect.signature(ActorCritic.train).parameters
            if name not in ("self", "kwargs")
        ]
        for name in options:
            if name not in takes:
                owner = f"{type(self).__name__}.train"
                raise TypeError(unknown_argument(owner, name, own))

    def by_configuration(self, values: Any) -> list[tuple[dict, np.ndarray]]:
        """The last train call's values, a row per member (such as
        evaluations.returns), as (configuration, rows) pairs in the
        sweep's order, each configuration's rows one per seed. The rows of
        an earlier call take this call's labels: evaluations.by_configuration
        labels a call's rows with its own members."""
        return by_configuration(self.members, values)

    def __repr__(self) -> str:
        """The agent as the call that builds it: its class and the
        arguments that differ from their defaults. An object (a prebuilt
        environment, an extension) shows as its class."""
        from ajax.checkpoint import agent_record  # it imports the agents' modules

        record = agent_record(self)
        shown = []
        for name, parameter in inspect.signature(type(self)).parameters.items():
            if name in record["arguments"]:
                if record["arguments"][name] != parameter.default:
                    shown.append(f"{name}={record['arguments'][name]!r}")
            elif self.config.get(name) is not None:
                shown.append(f"{name}=<{type(self.config[name]).__name__}>")
        return f"{type(self).__name__}({', '.join(shown)})"

    @named_arguments
    def save(self, state: BaseAgentState, path: str) -> None:
        """Write state and this agent's class and plain constructor
        arguments to path, for the load method to build both again
        (ajax.checkpoint)."""
        from ajax.checkpoint import save_checkpoint  # it imports the agents' modules

        save_checkpoint(state, path, agent=self)

    @classmethod
    def load(
        cls, path: str, train_options: Optional[dict] = None, **arguments: Any
    ) -> tuple["ActorCritic", BaseAgentState]:
        """(agent, state) from a file the save method wrote for an agent of
        this class. arguments: the constructor arguments the file could
        not store (objects: a prebuilt environment, extensions, an expert
        policy), passed again, and any to replace
        (ajax.checkpoint.load). train_options: train's options that
        shape the state or the update rule (APG's total_timesteps), passed
        to the 0-step train the restore runs (load_checkpoint)."""
        from ajax.checkpoint import load

        return load(path, cls, train_options, **arguments)

    @named_arguments
    def train_offline(
        self,
        dataset: Any,
        n_updates: int,
        seed: int | Sequence[int] = 42,
        num_episode_test: int = 10,
        logging_config: Optional[LoggingConfig] = None,
        on_ids_ready: Optional[Callable] = None,
        precision: Optional[str] = None,
    ) -> tuple[BaseAgentState, Any]:
        """Train on a transition dataset alone, with no environment step.

        n_updates of the agent's own update on a replay holding
        dataset's rows (ajax.agents.loop.TrainLoop.offline),
        evaluating every logging_config.log_frequency updates. Returns
        (state, out) as train does, with the state's timestep
        and evaluation count back at 0, so that train(initial_state=state,
        ...) fine-tunes online from it, its replay keeping the dataset's
        rows (with learning_starts=0, from the first step). precision
        is train's.

        Raises ValueError on an agent without a transition replay.
        """
        takes = inspect.signature(self.make_train).parameters
        if "offline_data" not in takes:
            raise ValueError(
                f"{type(self).__name__} cannot train offline: offline training"
                " runs an agent's update on a replay of transitions (SAC, TD3,"
                " REDQ, TQC, CrossQ, ASAC, RVI-SAC, DQN, IQL, DAgger, TD-JEPA, FB)."
            )
        state, out = self.train(
            seed=seed,
            n_timesteps=n_updates,
            num_episode_test=num_episode_test,
            logging_config=logging_config,
            on_ids_ready=on_ids_ready,
            precision=precision,
            offline_data=dataset,
        )
        collector = state.collector_state
        state = state.replace(
            collector_state=collector.replace(
                timestep=jnp.zeros_like(collector.timestep)
            ),
            n_logs=jnp.zeros_like(state.n_logs),
        )
        return state, out
