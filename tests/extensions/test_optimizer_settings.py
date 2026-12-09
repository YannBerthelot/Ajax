"""An extension sets its networks' optimiser settings.

Contract (Extension.optimizer_settings, ajax.extensions.base): an extension
returns OptimizerConfig fields per network, ``{"critic": {...}, "actor":
{...}}``; the agent applies each network's to that network's optimiser
alone, over its own reference settings, when it is built and when a train
call binds its extensions. Two extensions setting one field differently, a
network other than "actor" and "critic", or a network the agent lacks are
refused.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import jax
import numpy as np
import pytest

from ajax import DQN, SAC
from ajax.extensions.base import Extension, ExtensionStack
from ajax.networks.utils import CRITIC_OUTPUT_BIAS

TINY: dict[str, Any] = {"n_envs": 2, "buffer_size": 64, "batch_size": 8}
TINY.update({"learning_starts": 8})


@dataclass(frozen=True)
class Sets(Extension):
    """Sets what ``settings`` holds."""

    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    name: str = "sets"

    def __hash__(self) -> int:
        return hash(repr(self.settings))

    def optimizer_settings(self) -> dict[str, dict[str, Any]]:
        return self.settings


def test_a_critic_setting_reaches_the_critics_optimiser_alone() -> None:
    """Catches the critic's settings applied to both networks, or the
    agent's reference eps (SAC's adam_eps) written over the extension's."""
    plain = SAC("Pendulum-v1", **TINY)
    agent = SAC("Pendulum-v1", **TINY, extensions=(Sets({"critic": {"eps": 1e-3}}),))
    assert plain.critic_optimizer_args.eps != 1e-3
    assert agent.critic_optimizer_args.eps == 1e-3
    assert agent.actor_optimizer_args == plain.actor_optimizer_args


def test_a_train_calls_extensions_set_its_optimisers() -> None:
    """Catches a train call (a sweep member's stack) reading the agent's
    own extensions' settings instead of the call's."""
    agent = SAC("Pendulum-v1", **TINY, extensions=(Sets({"critic": {"eps": 1e-3}}),))
    _, context = agent.make_context(8, extensions=(Sets({"critic": {"eps": 1e-2}}),))
    assert context.critic_optimizer_args.eps == 1e-2


def test_conflicting_unknown_or_missing_networks_are_refused() -> None:
    """Catches a later extension silently overriding an earlier one, a
    misspelt network ignored, and an actor setting on DQN (no actor)
    changing nothing."""
    eps = (Sets({"critic": {"eps": 1e-3}}), Sets({"critic": {"eps": 1e-2}}))
    with pytest.raises(ValueError, match="critic's optimiser's eps differently"):
        ExtensionStack(eps).optimizer_settings()
    with pytest.raises(ValueError, match="'actor' and 'critic'"):
        ExtensionStack((Sets({"critics": {"eps": 1e-3}}),)).optimizer_settings()
    with pytest.raises(ValueError, match="DQN's actor"):
        DQN("CartPole-v1", n_envs=1, extensions=(Sets({"actor": {"eps": 1e-3}}),))


def test_a_frozen_output_bias_stays_at_its_initial_value_in_training() -> None:
    """Catches a critic optimiser built without the extension's settings
    (a second optimiser, a config dropped on the way to the update): after
    several SAC updates every member's output bias is bit for bit its
    initial value, and the critic's other arrays moved."""
    freeze = {"critic": {"rate_scales": ((CRITIC_OUTPUT_BIAS, 0.0),)}}
    agent = SAC("Pendulum-v1", **TINY, extensions=(Sets(freeze),))
    params: dict[int, dict[str, Any]] = {}
    for n_timesteps in (2, 32):  # before learning_starts, then past it
        state, _ = agent.train(seed=0, n_timesteps=n_timesteps, logging_config=None)
        leaves = jax.tree_util.tree_leaves_with_path(state.critic_state.params)
        params[n_timesteps] = {jax.tree_util.keystr(p): x for p, x in leaves}
    bias = [name for name in params[2] if name.endswith("['model']['bias']")]
    assert len(bias) == 1
    for name, initial in params[2].items():
        frozen = np.array_equal(params[32][name], initial)
        assert frozen == (name in bias), name
