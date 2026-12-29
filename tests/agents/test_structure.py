"""When two states' static fields count as the same (ajax.agents.structure).

Contract: interchangeable(a, b) holds when a and b would do the same, two
update rules or network functions built by the same code from equal values;
it fails whenever a value one of them runs on differs, or cannot be read (a
trace's value). The bug each test names is a pair the comparison would
merge although they act differently: train would then hand a state another
run's update rule (base.kept_structure), and it would step with it.
"""

from __future__ import annotations

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.training.train_state import TrainState

from ajax.agents.structure import interchangeable, same_structure
from ajax.networks.utils import get_adam_tx


def test_update_rules_built_alike_are_interchangeable() -> None:
    """The case the comparison exists for: two programs each build Adam at
    the same rate (a fresh call and load_checkpoint's 0-step train)."""
    assert interchangeable(get_adam_tx(learning_rate=3e-4), get_adam_tx(3e-4))


def test_update_rules_of_other_rates_are_not() -> None:
    """The bug: comparing the rules' code alone would give a state resumed
    after a learning-rate change the old rate."""
    assert not interchangeable(get_adam_tx(learning_rate=3e-4), get_adam_tx(1e-3))


def test_a_clipped_rule_is_not_an_unclipped_one() -> None:
    """The bug: a rule whose chain holds another transformation (a gradient
    clip) taken for the plain one."""
    assert not interchangeable(get_adam_tx(max_grad_norm=0.5), get_adam_tx())


def test_network_functions_compare_by_their_modules() -> None:
    """A state's apply_fn is a bound method of its network: alike for equal
    modules, not for a module of another width."""
    assert interchangeable(nn.Dense(4).apply, nn.Dense(4).apply)
    assert not interchangeable(nn.Dense(4).apply, nn.Dense(5).apply)


def test_values_captured_in_two_traces_are_never_the_same() -> None:
    """The bug: a sweep member's rate is a traced value its rule closes
    over; a rule from another program would close over a dead trace."""
    captured: list[Any] = []

    def build(rate: Any) -> Any:
        captured.append(lambda: rate)
        return rate

    # Two shapes: JAX traces a function once per shape, whatever jit wraps it.
    jax.jit(build)(jnp.zeros(1))
    jax.jit(build)(jnp.zeros(2))

    assert not interchangeable(captured[0], captured[1])


def test_a_function_closing_over_itself_compares_without_end() -> None:
    """The bug: a recursive closure (its own cell holds it) walked forever."""

    def make() -> Any:
        def countdown(n: int) -> int:
            return 0 if n == 0 else countdown(n - 1)

        return countdown

    assert interchangeable(make(), make())


def test_train_states_are_one_structure_where_their_rules_are() -> None:
    """same_structure over treedefs: two train states built alike are one
    structure, though their rules are other objects; one whose rule steps
    at another rate is another, with the same leaves and nodes."""
    assert same_structure(train_state_structure(3e-4), train_state_structure(3e-4))
    assert not same_structure(train_state_structure(3e-4), train_state_structure(1e-3))


def train_state_structure(rate: float) -> Any:
    module = nn.Dense(2)
    params = module.init(jax.random.PRNGKey(0), jnp.zeros((1, 3)))
    return jax.tree.structure(
        TrainState.create(apply_fn=module.apply, params=params, tx=get_adam_tx(rate))
    )
