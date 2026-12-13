"""Hyperparameter configurations trained in one program (ActorCritic.train's
sweep, ajax.agents.sweep), on SAC (off-policy, evaluating between chunks of
training) and PPO (on-policy, one jitted scan).

Contract (owner's design decisions of 2026-11-13 and train's docstring):

- each member, a configuration with a seed, trains as a separate run of that
  configuration with that seed does, up to float32 rounding;
- members run configuration-major, as agent.members lists them, and a dict
  sweep trains its grid;
- every field an agent declares sweepable reaches its training;
- the implementation details (PPO's, and those every agent on the shared
  loop takes) sweep as numbers, their on/off settings as 0 and 1 and their
  bounds' "none" as +inf, and a member at today's "off" trains as a
  separate run built with None or False does;
- other fields, and SAC's gamma with an n-step replay (which sums rewards
  with the gamma it was built with), are refused before training; so are a
  normaliser the agent was built without and a value clip without the
  values it clips around (unroll_length);
- an extension's sweepable fields ("MEW.speed") sweep as an agent's do, and a
  value its own checks refuse is refused before training;
- a sweep resumed from its state continues as the uninterrupted sweep.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnax.environments.classic_control.cartpole import EnvParams as CartPoleParams
from gymnax.environments.classic_control.pendulum import EnvParams as PendulumParams

from ajax import PPO, SAC, TDMPC2
from ajax.agents.sweep import configurations
from ajax.extensions.annealing import MEW
from ajax.extensions.ensemble import KernelRepulsion
from ajax.extensions.evarest import EVarEst
from ajax.logging.wandb_logging import LoggingConfig
from ajax.networks.memory import MemoryConfig
from tests.agents.TDMPC2.common import TINY_AGENT as TDMPC2_TINY

RELU = ("16", "relu", "16", "relu")
TANH = ("16", "tanh", "16", "tanh")
#: A separate run folds its Python numbers in double precision before XLA sees
#: them (1 - tau, gamma * gae_lambda); a member's are float32 throughout. The
#: last-bit differences this leaves (6e-8 measured after about 100 updates of
#: these networks) stay well under 1e-6, while the configurations below move
#: the parameters by 1e-3 to 1e-2.
ROUNDING = 1e-6
#: The logged evaluations: returns summed over up to 200 steps of rewards
#: computed from those parameters, so the same rounding, a few hundred times
#: over (Pendulum's episode returns are of order 1e3).
LOGGED_ROUNDING = 1e-3


def tiny_sac(**fields: Any) -> SAC:
    settings: dict[str, Any] = {
        "n_envs": 1,
        "buffer_size": 128,
        "batch_size": 8,
        "learning_starts": 16,
        "policy_update_start": 16,
        "alpha_update_start": 16,
        "actor_architecture": RELU,
        "critic_architecture": RELU,
    }
    return SAC("Pendulum-v1", **{**settings, **fields})


def tiny_ppo(**fields: Any) -> PPO:
    """PPO without its normalisers (on by default): their running sums are
    tens, where a sweep and a separate run round apart past atol 1e-6, and
    the reward normaliser fixes gamma (test_a_normaliser_fixing_gamma_...)."""
    options = {"normalize_observations": False, "normalize_rewards": False}
    return PPO(
        "CartPole-v1",
        n_envs=2,
        n_steps=16,
        batch_size=8,
        n_epochs=2,
        actor_architecture=TANH,
        critic_architecture=TANH,
        **{**options, **fields},
    )


def with_its_normalisers(make: Callable[..., Any], **fields: Any) -> Any:
    """make's agent with both normalisers, so a member can switch each off,
    the reward normaliser discounting at its own gamma so gamma stays
    sweepable."""
    built: dict[str, Any] = {"normalize_observations": True, "normalize_rewards": True}
    built.update(fields)
    if built["normalize_rewards"]:
        built.setdefault("reward_normalization_gamma", 0.99)
    return make(**built)


def ppo_with_its_normalisers(**fields: Any) -> PPO:
    """tiny_ppo with both normalisers, on CartPole cut at 12 steps (time
    limits within the shortest run), its clip range small enough for the
    value clip to bind in the second epoch."""
    short = {"env_params": CartPoleParams(max_steps_in_episode=12), "clip_range": 0.001}
    return with_its_normalisers(tiny_ppo, **{**short, **fields})


def sac_with_its_normalisers(**fields: Any) -> SAC:
    """tiny_sac with both normalisers, on Pendulum cut at 12 steps."""
    short = {"env_params": PendulumParams(max_steps_in_episode=12)}
    return with_its_normalisers(tiny_sac, **{**short, **fields})


#: Where an optimiser keeps a leaf in its state: the chain's position, and
#: the level inject_hyperparams adds.
OPTIMISER_NESTING = re.compile(r"(\.opt_state)(?:\[\d+\]|\.inner_state)*")


def same_role(path: Any) -> str:
    """A leaf's path, the same in a member and a separate run: an optimiser
    leaf by its own name in its network's optimiser (mu, nu,
    hyperparams[...]). A member's optimiser keeps the numbers it sweeps in
    its state (optax.inject_hyperparams), and a sweep of max_grad_norm puts
    a clip at the head of every member's chain, where a separate run built
    without one has none: the same moments, nested otherwise."""
    return OPTIMISER_NESTING.sub(r"\1", jax.tree_util.keystr(path))


def floating_leaves(state: Any) -> dict[str, jax.Array]:
    """Everything training writes, by its role in the state (same_role):
    networks, optimisers, normalisers, replay. A member's optimiser state
    also holds its swept numbers, which a separate run's does not."""
    found: dict[str, jax.Array] = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(state):
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            role = same_role(path)
            assert role not in found, f"two leaves in the role {role}"
            found[role] = leaf
    return found


def assert_rows_match(
    swept: Any, rows: slice, separate: Any, rtol: float = 0.0
) -> None:
    ours, theirs = floating_leaves(swept), floating_leaves(separate)
    assert set(theirs).issubset(ours)
    for path, leaf in theirs.items():
        np.testing.assert_allclose(
            ours[path][rows], leaf, atol=ROUNDING, rtol=rtol, err_msg=path
        )


def assert_members_train_as_separate_runs(
    make: Callable[..., Any],
    sweep: Any,
    configurations: list[dict[str, float]],
    n_timesteps: int,
    logging_config: Any = None,
) -> None:
    seeds = [0, 1]
    agent = make()
    state, out = agent.train(
        seed=seeds, n_timesteps=n_timesteps, sweep=sweep, logging_config=logging_config
    )
    expected = []
    for configuration in configurations:
        for seed in seeds:
            row: dict[str, float] = {"seed": seed}
            row.update(configuration)
            expected.append(row)
    assert agent.members == expected
    for k, configuration in enumerate(configurations):
        rows = slice(k * len(seeds), (k + 1) * len(seeds))
        separate, separate_out = make(**configuration).train(
            seed=seeds, n_timesteps=n_timesteps, logging_config=logging_config
        )
        assert_rows_match(state, rows, separate)
        if logging_config is not None:
            for name, logged in separate_out.items():
                np.testing.assert_allclose(
                    np.asarray(out[name])[rows], logged, atol=LOGGED_ROUNDING, rtol=0
                )


def test_sac_members_train_and_evaluate_as_their_separate_runs() -> None:
    """Catches a member reading another's values, or the base agent's: the
    learning rate, closed over by the optimiser one chunk builds and the
    next steps, and gamma, which the evaluation's value estimate reads."""
    configurations = [
        {"actor_learning_rate": 1e-3, "gamma": 0.98, "tau": 0.01, "alpha_init": 0.5},
        {"actor_learning_rate": 3e-4, "gamma": 0.9, "tau": 0.05, "alpha_init": 1.0},
    ]
    evaluations = LoggingConfig(log_frequency=32, backends=())
    assert_members_train_as_separate_runs(
        tiny_sac, configurations, configurations, 64, evaluations
    )


def sac_with(extension: Any) -> Callable[..., SAC]:
    """tiny_sac with extension, its fields set from a configuration's
    "<class>.<field>" values as a separate run builds them."""
    prefix = f"{type(extension).__name__}."

    def make(**fields: Any) -> SAC:
        own = {
            name.removeprefix(prefix): fields.pop(name)
            for name in list(fields)
            if name.startswith(prefix)
        }
        # Updates start late: MEW anneals only past its history, 101 steps.
        late = {
            "learning_starts": 96,
            "policy_update_start": 96,
            "alpha_update_start": 96,
        }
        built = dataclasses.replace(extension, **own)
        return tiny_sac(extensions=(built,), **{**late, **fields})

    return make


@pytest.mark.parametrize(
    "extension, name, values",
    [
        # MEW anneals once more than history steps are collected: from step
        # 102 of the 128, with its least history, 101.
        (MEW(history=101), "MEW.speed", (1e-2, 1e-1)),
        (KernelRepulsion(), "KernelRepulsion.coef", (0.0, 1.0)),
        (EVarEst(), "EVarEst.alpha", (0.0, 0.5)),
    ],
    ids=["MEW", "KernelRepulsion", "EVarEst"],
)
def test_an_extensions_field_trains_as_its_separate_runs(
    extension: Any, name: str, values: tuple[float, float]
) -> None:
    """Catches a member training with the extension the agent was built
    with, or with another member's value: each configuration, an
    extension's field beside an agent's, trains as its separate run, and
    the two configurations train apart."""
    configurations = [{"tau": 0.01, name: value} for value in values]
    make = sac_with(extension)
    seeds = [0, 1]
    state, _ = make().train(
        seed=seeds, n_timesteps=128, sweep=configurations, logging_config=None
    )
    for k, configuration in enumerate(configurations):
        separate, _ = make(**configuration).train(
            seed=seeds, n_timesteps=128, logging_config=None
        )
        assert_rows_match(state, slice(2 * k, 2 * k + 2), separate)
    # equal_nan: NaN fills a metrics slot no update wrote yet, in every row.
    assert any(
        not np.allclose(leaf[0], leaf[2], atol=ROUNDING, equal_nan=True)
        for leaf in floating_leaves(state).values()
    ), f"{name} changed nothing: the members kept the built value"


def test_a_dict_sweep_is_the_grid_of_its_lists_with_the_last_field_fastest() -> None:
    """Two fields of two values give the four combinations, in the order
    the docstring promises (the last field varies fastest): lists paired
    element by element would give two, and another order would label each
    member's results with another member's settings."""
    grid = {"actor_learning_rate": [3e-4, 1e-3], "gamma": [0.9, 0.99]}
    assert configurations(grid) == [
        {"actor_learning_rate": 3e-4, "gamma": 0.9},
        {"actor_learning_rate": 3e-4, "gamma": 0.99},
        {"actor_learning_rate": 1e-3, "gamma": 0.9},
        {"actor_learning_rate": 1e-3, "gamma": 0.99},
    ]


def test_ppo_trains_a_dict_sweeps_grid_configuration_major() -> None:
    """Catches members ordered seed-major, or a grid built in another order:
    each block of rows must be its configuration's separate run. gamma
    reaches GAE, which once took it as a compile-time constant."""
    grid = {"actor_learning_rate": [3e-4, 1e-3], "gamma": [0.9]}
    configurations = [
        {"actor_learning_rate": 3e-4, "gamma": 0.9},
        {"actor_learning_rate": 1e-3, "gamma": 0.9},
    ]
    assert_members_train_as_separate_runs(tiny_ppo, grid, configurations, 128)


def test_recurrent_ppo_members_train_as_their_separate_runs() -> None:
    """The contract makes no exception for an agent with memory. Catches a
    recurrent path that still takes a swept number as a constant of the
    base agent (gamma in the sequence GAE, the learning rate of the
    optimiser stepping the memory), or members sharing one carry."""
    gru = MemoryConfig("gru", hidden_size=8)
    configurations = [
        {"actor_learning_rate": 3e-4, "gamma": 0.9},
        {"actor_learning_rate": 1e-3, "gamma": 0.99},
    ]

    def recurrent_ppo(**fields: Any) -> PPO:
        return tiny_ppo(memory=gru, **fields)

    assert_members_train_as_separate_runs(
        recurrent_ppo, configurations, configurations, 64
    )


#: A value off each sweepable field's default; a field joins sweepable with
#: its row here. The implementation details every agent on the shared loop
#: takes, at a value that changes these short runs.
DETAIL_CHANGES = {
    "adam_eps": 1e-3,
    "max_grad_norm": 0.01,  # small enough to clip these gradients
    "normalize_observations": 0,
    "normalize_rewards": 0,
    "bootstrap_truncations": 0,
    "torch_linear_init": 1,
}
SAC_CHANGES = {
    **DETAIL_CHANGES,
    "actor_learning_rate": 1e-3,
    "critic_learning_rate": 1e-3,
    "alpha_learning_rate": 1e-3,
    "alpha_init": 0.5,
    "target_entropy_per_dim": -0.5,
    "gamma": 0.9,
    "tau": 0.05,
    "reward_scale": 2.0,
}
PPO_CHANGES = {
    "actor_learning_rate": 1e-3,
    "critic_learning_rate": 1e-3,
    "gamma": 0.9,
    "gae_lambda": 0.5,
    "ent_coef": 0.1,
    "vf_coef": 2.0,
    "clip_range": 0.1,  # the agent's 0.001 clips in the second epoch; 0.1 less
    **DETAIL_CHANGES,
    "clip_value_loss": 0,
    "normalize_advantage": 0,
    "observation_clip": 0.5,  # small enough to clip normalised observations
}


@pytest.mark.parametrize(
    "make, changes",
    [(sac_with_its_normalisers, SAC_CHANGES), (ppo_with_its_normalisers, PPO_CHANGES)],
    ids=["SAC", "PPO"],
)
def test_every_sweepable_field_reaches_the_training(
    make: Callable[..., Any], changes: dict[str, float]
) -> None:
    """Catches a field captured when the agent is built, which every member
    would train with at its base value: the member changing it alone must
    train otherwise than the base member."""
    agent = make()
    assert set(changes) == agent.sweepable_fields()
    base = {name: getattr(agent, name) for name in changes}
    if "clip_value_loss" in base:  # None: on without unroll_length
        base["clip_value_loss"] = 1
    if base["max_grad_norm"] is None:  # a bound's "none" in a sweep
        base["max_grad_norm"] = float("inf")
    configurations = [base]
    for name, value in changes.items():
        changed = dict(base)
        changed[name] = value
        configurations.append(changed)
    state, _ = agent.train(
        seed=0, n_timesteps=64, sweep=configurations, logging_config=None
    )
    leaves = list(floating_leaves(state).values())
    for row, name in enumerate(changes, start=1):
        # equal_nan: NaN fills a metrics slot no update wrote yet, in every row.
        moved = [
            not np.allclose(leaf[row], leaf[0], atol=ROUNDING, equal_nan=True)
            for leaf in leaves
        ]
        assert any(moved), f"{name} changed nothing: the member kept the base value"


@pytest.mark.parametrize(
    "make, sweep, refused",
    [
        (tiny_sac, {"batch_size": [8, 16]}, "batch_size"),
        (tiny_sac, {"tau": [0.01], "learning_rate": [1e-3]}, "learning_rate"),
        (lambda: tiny_sac(n_step=2), {"gamma": [0.9, 0.99]}, "gamma"),
        # The reward normaliser divides by the return discounted with the
        # gamma it was built with; set apart, gamma sweeps again.
        (lambda: tiny_ppo(normalize_rewards=True), {"gamma": [0.9, 0.99]}, "gamma"),
        (tiny_ppo, {"n_epochs": [2, 4]}, "n_epochs"),
        # Built without a normaliser, the agent keeps no statistics.
        (tiny_ppo, {"normalize_rewards": [0, 1]}, "normalize_rewards"),
        (tiny_ppo, {"observation_clip": [5.0, 10.0]}, "observation_clip"),
        (
            lambda: tiny_ppo(unroll_length=4, num_minibatches=2),
            {"clip_value_loss": [0, 1]},
            "clip_value_loss",
        ),
        # history sets the replay window MEW reads: a shape.
        (sac_with(MEW(history=101)), {"MEW.history": [101, 200]}, "MEW.history"),
        (sac_with(MEW(history=101)), {"MEW.speed": [1e-6, -1.0]}, "negative"),
        (tiny_sac, {"tau": ["0.01"]}, "numbers"),
        (tiny_sac, [{"tau": 0.01}, {"gamma": 0.9}], "same fields"),
        (tiny_sac, {}, "setting a field"),
        # An agent with its own replay refuses before preparing it.
        (
            lambda: TDMPC2("Pendulum-v1", **TDMPC2_TINY),
            {"tau": [0.01]},
            "trains no sweep: its settings are copied into model_config",
        ),
    ],
    ids=[
        "shape",
        "unknown",
        "n-step-gamma",
        "normaliser-gamma",
        "loop-length",
        "reward-normaliser-off",
        "observation-normaliser-off",
        "value-clip-unrolled",
        "extension-shape",
        "extension-own-check",
        "text",
        "mixed",
        "empty",
        "refuses-sweeps",
    ],
)
def test_a_sweep_outside_the_sweepable_numbers_is_refused_before_training(
    make: Callable[[], Any], sweep: Any, refused: str
) -> None:
    """Catches a sweep that would compile one program per value, or train
    every member with a value its replay or loop fixed when built."""
    with pytest.raises(ValueError, match=refused):
        make().train(seed=0, n_timesteps=16, sweep=sweep, logging_config=None)


def test_a_normaliser_with_its_own_discount_leaves_gamma_sweepable() -> None:
    """reward_normalization_gamma fixes the normaliser's discount apart from
    the agent's gamma, which a sweep may then vary."""
    agent = tiny_ppo(normalize_rewards=True, reward_normalization_gamma=0.99)
    assert "gamma" in agent.sweepable_fields()
    assert "gamma" not in tiny_ppo(normalize_rewards=True).sweepable_fields()


def test_a_resumed_sweep_continues_as_the_uninterrupted_sweep() -> None:
    """Catches a resume that drops the members' values (each would continue
    with the base agent's) or reorders them; a state of other members is
    refused."""
    sweep = {"tau": [0.005, 0.05], "actor_learning_rate": [1e-3]}
    whole, _ = tiny_sac().train(
        seed=0, n_timesteps=64, sweep=sweep, logging_config=None
    )
    agent = tiny_sac()
    half, _ = agent.train(
        seed=0, n_timesteps=32, sweep=sweep, total_timesteps=64, logging_config=None
    )
    with pytest.raises(ValueError, match="same seed and sweep"):
        agent.train(
            seed=[0, 1],
            n_timesteps=32,
            sweep=sweep,
            initial_state=half,
            logging_config=None,
        )
    resumed, _ = agent.train(
        seed=0,
        n_timesteps=32,
        sweep=sweep,
        total_timesteps=64,
        initial_state=half,
        logging_config=None,
    )
    assert_rows_match(resumed, slice(None), whole)


@pytest.mark.parametrize(
    "make, sweep",
    [
        (tiny_ppo, {"adam_eps": [1e-8, 1e-5]}),
        (tiny_sac, {"max_grad_norm": [float("inf"), 0.01]}),
    ],
    ids=["PPO-eps", "SAC-clip"],
)
def test_a_sweep_of_optimiser_numbers_resumes_as_the_uninterrupted_sweep(
    make: Callable[[], Any], sweep: Any
) -> None:
    """Catches an optimiser closing over a member's eps or clip bound: the
    state the first call returns would hold a value of its finished trace,
    which the second call cannot step."""
    whole, _ = make().train(seed=0, n_timesteps=64, sweep=sweep, logging_config=None)
    agent = make()
    options: dict[str, Any] = {"seed": 0, "n_timesteps": 32, "sweep": sweep}
    options.update(total_timesteps=64, logging_config=None)
    half, _ = agent.train(**options)
    resumed, _ = agent.train(initial_state=half, **options)
    assert_rows_match(resumed, slice(None), whole)


#: Each implementation detail an agent sweeps, at today's default ("on"),
#: at its "off" in a sweep (0, or +inf for a bound), and at that "off" as a
#: separate run is built with it (None or False). Adam's eps and the
#: initialisation have no "off": their two levels are torch's (1e-8, its
#: nn.Linear init) and ppo2's, or SAC's own and another.
PPO_DETAILS = {
    "adam_eps": (1e-5, 1e-8, 1e-8),
    "max_grad_norm": (0.5, float("inf"), None),
    "clip_value_loss": (1, 0, False),
    "normalize_advantage": (1, 0, False),
    "normalize_observations": (1, 0, False),
    "observation_clip": (10.0, float("inf"), None),
    "normalize_rewards": (1, 0, False),
    "bootstrap_truncations": (1, 0, False),
    "torch_linear_init": (0, 1, True),
}
#: SAC's default clip is none (+inf in a sweep, None built), its layers
#: Xavier-uniform.
SAC_DETAILS = {
    "adam_eps": (1e-8, 1e-5, 1e-5),
    "max_grad_norm": (float("inf"), 1.0, 1.0),
    "normalize_observations": (1, 0, False),
    "normalize_rewards": (1, 0, False),
    "bootstrap_truncations": (1, 0, False),
    "torch_linear_init": (0, 1, True),
}


@pytest.mark.parametrize(
    "make, details",
    [(ppo_with_its_normalisers, PPO_DETAILS), (sac_with_its_normalisers, SAC_DETAILS)],
    ids=["PPO", "SAC"],
)
def test_implementation_details_train_at_each_level_as_separate_runs(
    make: Callable[..., Any], details: dict[str, tuple]
) -> None:
    """Catches a level a member reads otherwise than a separate run built
    with it: a +inf bound that still clips, a value-clip "off" that keeps
    the clipped error where collected + (V - collected) rounds above V, a
    normaliser switched off that still feeds normalised numbers (SAC's
    networks and replay apply them when read), a truncation that still
    bootstraps, an initialisation picked for some arrays only (the
    parameters' copies, the optimiser's state). Every detail at once, so a
    member at "off" is the run today's off settings build."""
    on = {name: levels[0] for name, levels in details.items()}
    off = {name: levels[1] for name, levels in details.items()}
    todays_off = {name: levels[2] for name, levels in details.items()}
    seeds = [0, 1]
    state, _ = make().train(
        seed=seeds, n_timesteps=96, sweep=[on, off], logging_config=None
    )
    for rows, built_with in ((slice(0, 2), {}), (slice(2, 4), todays_off)):
        separate, _ = make(**built_with).train(
            seed=seeds, n_timesteps=96, logging_config=None
        )
        # The normalisers' running sums reach tens, which round apart past
        # 1e-6 (tiny_ppo): the same allowance relative to them.
        assert_rows_match(state, rows, separate, rtol=ROUNDING)
