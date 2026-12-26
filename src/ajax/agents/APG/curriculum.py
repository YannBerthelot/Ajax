"""Curriculum training for APG: successive stages resumed from one another.

Busetto et al. 2024 (Algorithm 2) train the contextual controller in
stages of increasing diversity: a single system with a fixed reference,
then the system class, then systems and references, then everything
including initial conditions. Each stage is an APG agent built
on its own environment / system class; train_curriculum chains
them through Ajax's resume path, carrying the learned parameters over
and (by default) restarting the optimizer and its schedule per stage.

The paper trains each stage to a loss tolerance; Ajax's training loop is
a fixed-length scan, so each stage gets an explicit n_timesteps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import jax
import jax.numpy as jnp

from ajax.agents.APG.APG import APG, APGAuxiliaries, APGState
from ajax.logging.wandb_logging import LoggingConfig


@dataclass
class CurriculumStage:
    agent: APG
    n_timesteps: int
    name: str = ""


def _check_compatible(first: APG, other: APG, name: str, reset_optimizer: bool) -> None:
    if other.env_args.n_envs != first.env_args.n_envs:
        raise ValueError(
            f"stage {name!r}: n_envs={other.env_args.n_envs} differs from the"
            f" first stage's {first.env_args.n_envs}; the resumed state is"
            " batched per env"
        )
    if other.network_args != first.network_args:
        raise ValueError(
            f"stage {name!r}: network configuration differs from the first"
            " stage's; parameters cannot be carried over"
        )
    if (other.pid, other.squash) != (first.pid, first.squash):
        raise ValueError(
            f"stage {name!r}: controller head (pid / squash) differs from the"
            " first stage's"
        )
    if other.controller_factory != first.controller_factory:
        raise ValueError(
            f"stage {name!r}: controller_factory differs from the first"
            " stage's; parameters cannot be carried over (pass the same"
            " factory to every stage)"
        )
    # A kept optimiser's schedule counts its updates, of n_envs x horizon
    # steps each, so it covers the curriculum only if every stage has the
    # first stage's horizon.
    if not reset_optimizer and other.horizon != first.horizon:
        raise ValueError(
            f"stage {name!r}: horizon={other.horizon} differs from the first"
            f" stage's {first.horizon}; with reset_optimizer=False one"
            " schedule spans the stages' updates"
        )


def train_curriculum(
    stages: Sequence[CurriculumStage],
    seed: int | Sequence[int] = 42,
    num_episode_test: int = 10,
    logging_config: Optional[LoggingConfig] = None,
    reset_optimizer: bool = True,
) -> list[tuple[APGState, APGAuxiliaries]]:
    """Train stages in order, each resumed from the previous one.

    Returns one (agent_state, aux) pair per stage (what train
    returns). reset_optimizer re-initialises the optimizer and its
    learning-rate schedule at every stage boundary; without it one
    optimiser and one schedule span all stages.
    """
    if not stages:
        raise ValueError("train_curriculum needs at least one stage")
    first = stages[0].agent
    for stage in stages[1:]:
        _check_compatible(first, stage.agent, stage.name, reset_optimizer)
    # A kept optimiser runs the schedule its first call builds, over the
    # run's total_timesteps: the whole curriculum, not the first stage.
    total_timesteps = sum(stage.n_timesteps for stage in stages)
    results: list[tuple[APGState, APGAuxiliaries]] = []
    state: Any = None
    for stage in stages:
        out: Any = stage.agent.train(
            seed=seed,
            n_timesteps=stage.n_timesteps,
            num_episode_test=num_episode_test,
            logging_config=logging_config,
            initial_state=state,
            reset_optimizer_on_resume=reset_optimizer,
            total_timesteps=None if reset_optimizer else total_timesteps,
        )
        # The resume path donates the incoming buffers; hand the next stage
        # a copy so every returned stage state stays readable.
        state = jax.tree.map(jnp.copy, out[0])
        results.append(out)
    return results


__all__ = ["CurriculumStage", "train_curriculum"]
