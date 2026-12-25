"""What DreamerV3 needs beside its algorithm: the options it shares with other
agents, what it declares to the framework and the extensions, its replay's
sizing and placement, its evaluation and logs, the train-ratio schedule, the
env's sizes and its state.

DreamerV3.py holds the algorithm and its hyperparameters;
docs/algorithms/dreamerv3.md gives each default's source.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from ajax.agents.DreamerV3.replay import (
    ReplayState,
    StreamReplay,
    count_held_rows,
    count_replay_bytes,
    grow_rings,
    place_latents,
    with_deter_dtype,
)
from ajax.agents.DreamerV3.state import DreamerV3Config
from ajax.agents.DreamerV3.world_model import make_initial_carry
from ajax.agents.families import OwnReplayAgent, TrainContext
from ajax.buffers.ring import count_ring_rows, size_ring
from ajax.controller import feature_width
from ajax.environments.row_collector import RowCollectorState
from ajax.environments.utils import get_action_dim, get_state_action_shapes
from ajax.evaluate import evaluate_policy
from ajax.log import MetricsAccumulator
from ajax.normalizers import ReturnNormalizer
from ajax.policy import PolicyParts, row_collector_policy
from ajax.state import BaseAgentState, EnvironmentConfig, LoadedTrainState

# Named after the agent's module, which is where a user looks for its logs.
logger = logging.getLogger("ajax.agents.DreamerV3.DreamerV3")


@dataclass(kw_only=True, eq=False, repr=False)
class DreamerV3Wiring(OwnReplayAgent):
    """DreamerV3's base: the family it belongs to, the generic options it
    exposes, its declarations, and how a run is set up, replayed, evaluated
    and logged."""

    #: Simulator steps per episode of a brax or playground env.
    episode_length: int = 1000
    #: Keep the replay's stored latents (deter, ~99% of its bytes) in pinned
    #: host memory instead of the accelerator's: the same numbers, a little
    #: slower, and seeds then share the device for their working sets only.
    replay_on_host: bool = False

    # -- Declarations: what the framework and the extensions read ------------
    name = "DreamerV3"
    refuses_sweeps = (
        "its settings are copied into model_config when it is built"
        " (DreamerV3Config.from_arguments), which no member rebuilds yet."
    )
    action_space = "any"
    capabilities = frozenset(
        {
            "actor",
            "discounted",
            "off_policy",
            "policy_density",
            "replay",
            "v_critic",
            "reward_learning",
        }
    )
    # Its row collector and evaluation append the observation features
    # (observe); they run no action stage or evaluation chooser yet. Its
    # optimiser is its own (optim.py), which no extension's settings reach.
    supported_extension_phases = OwnReplayAgent.supported_extension_phases.union(
        {"observe"}
    ).difference({"optimizer_settings"})
    extension_context = frozenset({"env_args", "gamma"})

    # -- Setting up a run ------------------------------------------------------
    def setup(self: Any) -> None:
        # The reference reads a float horizon, whatever the caller passed.
        arguments = dict(self.config)
        arguments.update({"return_horizon": float(self.return_horizon)})
        self.model_config = DreamerV3Config.from_arguments(arguments)
        # The values actually used, next to the constructor arguments (whose
        # None widths the preset resolves), for the loggers' run config.
        self.config.update(self.model_config.resolved())
        self.gamma = self.model_config.gamma
        self.schedule = TrainRatio(
            n_envs=self.n_envs,
            batch_size=self.batch_size,
            batch_length=self.batch_length,
            train_ratio=self.train_ratio,
        )
        self.spec = measure_env(self.env_args)  # refuses what it cannot encode
        #: Rows per env the capacity keeps (in rows, where the reference
        #: counts all workers' items together).
        self.capacity_rows = -(-int(self.replay_capacity) // self.n_envs)
        if self.capacity_rows < self.schedule.min_ring_rows():
            raise ValueError(
                f"replay_capacity={self.replay_capacity} keeps"
                f" {self.capacity_rows} rows per env, fewer than the"
                f" {self.schedule.min_ring_rows()} that hold the first batch's"
                f" {self.batch_size} windows of {self.batch_length + 1} rows."
            )
        #: The ring length C (rows per env) of the latest train() call.
        self.replay_rows_per_env: Optional[int] = None

    def set_compute_dtype(self: Any, dtype: str) -> None:
        """The model's layers, recurrent state and stored latents compute in
        dtype (DreamerV3Config.compute_dtype)."""
        self.model_config = dataclasses.replace(self.model_config, compute_dtype=dtype)

    # -- The replay's size and placement ---------------------------------------
    def prepare_replay(
        self: Any,
        start_tick: int,
        end_tick: int,
        agent_state: Optional[DreamerV3State],
    ) -> tuple[StreamReplay, Optional[DreamerV3State]]:
        """The replay of a call ending at tick end_tick, one ring of C rows
        per env (count_ring_rows), and the state it resumes from. A fresh run
        sizes the ring from its own length and records it, but for a 0-tick
        one (a checkpoint skeleton), which takes the ring the latest run
        recorded (the minimal ring before any) so that its shapes are that
        run's. A resumed run grows the state's ring to the uninterrupted
        run's (size_ring) and records it.
        """
        rows = count_ring_rows(
            end_tick, self.capacity_rows, self.schedule.min_ring_rows()
        )
        if agent_state is not None:
            replay_state = agent_state.replay_state
            held = count_held_rows(replay_state)
            rows = size_ring(held, start_tick, rows, "replay_capacity")
            if rows > held:
                logger.info(
                    "DreamerV3 replay: growing the state's ring from %d to %d"
                    " rows per env for the resumed run, which has seen %d.",
                    held,
                    rows,
                    start_tick,
                )
                replay_state = grow_rings(replay_state, start_tick, rows)
                agent_state = agent_state.replace(replay_state=replay_state)
            self._record_replay_rows(rows)
        elif end_tick > 0:
            self._record_replay_rows(rows)
        elif self.replay_rows_per_env is not None:
            rows = self.replay_rows_per_env
        if agent_state is not None:
            # A run resumed in another precision keeps its latents, stored
            # and acting, in this call's: reading them into the model would
            # round them so anyway.
            agent_state = self._in_compute_dtype(agent_state)
            placed = place_latents(agent_state.replay_state, self.replay_on_host)
            if placed is not agent_state.replay_state:
                agent_state = agent_state.replace(replay_state=placed)
        replay = StreamReplay(
            n_envs=self.n_envs,
            capacity=rows,
            batch_size=self.batch_size,
            batch_length=self.batch_length,
            latents_on_host=self.replay_on_host,
            deter_dtype=self.model_config.compute_dtype,
        )
        return replay, agent_state

    def _in_compute_dtype(self: Any, agent_state: DreamerV3State) -> DreamerV3State:
        """agent_state with its stored latents and its acting carry's latent
        in the model's compute dtype."""
        dtype = self.model_config.dtype
        replay = with_deter_dtype(
            agent_state.replay_state, self.model_config.compute_dtype
        )
        collector = agent_state.collector_state
        # A state without an acting carry (one built for the replay alone)
        # has only latents to convert.
        carry = getattr(collector, "policy_carry", None)
        if carry is not None and carry.deter.dtype != dtype:
            carry = carry._replace(
                deter=carry.deter.astype(dtype), stoch=carry.stoch.astype(dtype)
            )
            collector = collector.replace(policy_carry=carry)
        if (
            replay is agent_state.replay_state
            and collector is agent_state.collector_state
        ):
            return agent_state
        return agent_state.replace(replay_state=replay, collector_state=collector)

    def _record_replay_rows(self: Any, rows: int) -> None:
        self.replay_rows_per_env = rows
        self.config.update(
            replay_rows_per_env=rows, replay_bytes_per_seed=self.replay_bytes_per_seed
        )
        logger.info(
            "DreamerV3 replay: %d rows per env x %d envs, %.3f GB per seed"
            " (the replay rings; the training step's working set comes on top)",
            rows,
            self.n_envs,
            self.replay_bytes_per_seed / 1e9,
        )

    @property
    def replay_bytes_per_seed(self: Any) -> int:
        """Bytes of the resolved replay rings of one seed (0 before)."""
        if self.replay_rows_per_env is None:
            return 0
        spec = self.spec
        return count_replay_bytes(
            self.n_envs,
            self.replay_rows_per_env,
            spec.obs_dim,
            spec.action_dim,
            spec.discrete,
            self.model_config,
        )

    # -- Evaluation and logs ---------------------------------------------------
    def evaluation_metrics(
        self: Any,
        agent_state: DreamerV3State,
        key: jax.Array,
        context: TrainContext,
        num_episode_test: int,
    ) -> dict:
        """Sampled evaluation episodes from a zero carry (is_first first).

        The reference's policy samples in every mode; evaluate_policy runs
        one episode in each of num_episode_test freshly reset envs with the
        training action repeat, from key: fresh at each evaluation
        (ajax.log.evaluation_keys), so each draws new initial states and
        action noise.
        """
        config, spec = self.model_config, self.spec
        mean_return, mean_length = evaluate_policy(
            context.env_args,
            self.make_policy(agent_state),
            lambda n_envs: make_initial_carry(
                config, n_envs, spec.action_dim, spec.discrete
            ),
            num_episode_test,
            key,
            agent_state=agent_state,
        )
        return {
            "Eval/episodic mean reward": mean_return,
            "Eval/mean episodic length": mean_length,
        }

    def policy_parts(self: Any) -> Callable[[Any], PolicyParts]:
        """As its evaluation acts: the row collector's sampling policy, from
        a zero carry."""
        config, spec = self.model_config, self.spec

        def parts(agent_state: DreamerV3State) -> PolicyParts:
            return row_collector_policy(
                self.env_args,
                agent_state,
                self.make_policy(agent_state),
                lambda n_envs: make_initial_carry(
                    config, n_envs, spec.action_dim, spec.discrete
                ),
            )

        return parts

    def report(self: Any, agent_state: DreamerV3State, aux: Any) -> dict:
        """The logged training metrics.

        Train/episodic mean reward is the rolling mean of the training
        episodes' returns, the reference's score. env_frames, rows times the
        action repeat, is the reference's x-axis: its step clock counts reset
        rows too, so it runs one row per episode above the simulator's
        frames. Train/<metric> is each training metric's mean over the
        updates since the last log.
        """
        del aux
        timestep = agent_state.collector_state.timestep
        metrics = {
            "timestep": timestep,
            "env_frames": timestep * self.env_args.action_repeat,
            "Train/n_updates": agent_state.n_updates,
            "Train/episodic mean reward": agent_state.collector_state.episodic_mean_return,
        }
        metrics.update(
            {
                f"Train/{name}": value
                for name, value in agent_state.train_metrics.mean().items()
            }
        )
        return metrics

    def make_after_log(
        self: Any,
    ) -> Callable[[DreamerV3State, jax.Array], DreamerV3State]:
        return self.restart_train_metrics

    def restart_train_metrics(
        self: Any, agent_state: DreamerV3State, logged: jax.Array
    ) -> DreamerV3State:
        """The training metrics' means restart after each log, as the
        reference's do."""
        return agent_state.replace(
            train_metrics=agent_state.train_metrics.reset_where(logged)
        )


# -- When to train -------------------------------------------------------------
@dataclass(frozen=True)
class TrainRatio:
    """When to train: the reference's training-start gate and when.Ratio.

    After every transition (one env's row), the reference runs nothing while
    the replay holds fewer than batch_size items, and otherwise Ratio(step)
    updates, Ratio = when.Ratio(train_ratio / (batch_size * batch_length)).
    Ratio returns 1 on its first call; after it, the updates up to transition
    t number 1 + floor((t - t0) r), t0 the first call and r the ratio.

    Lockstep envs make both static: transition (tick i, env w) is step
    s = i n_envs + w + 1, and an env's stream yields its first item at its
    batch_length + 1-th row, so the replay holds s - batch_length n_envs
    items from then on and the gate opens at t0 = batch_length n_envs +
    batch_size (16 envs: step 1040, the last env of tick 64). The updates of
    tick i are the closed form's difference between the ends of ticks i and
    i - 1, all run after the tick's rows are added. The closed form is Ratio
    in exact arithmetic, r the exact fraction of train_ratio. The reference
    keeps its counter in float64, exact when 1 / r is (a power of two: every
    reference configuration); otherwise its rounding sometimes runs an
    update one transition late, and the closed form is then at most one
    update ahead. It reads the absolute, unbatched tick, so the update loop
    stays a real loop under the seed vmap and resumes correctly.

    The replay ring is sized so that the gate's batch_size items fit before
    any row is overwritten (min_ring_rows), which keeps the count above
    until the gate opens.
    """

    n_envs: int
    batch_size: int
    batch_length: int
    train_ratio: float

    def __post_init__(self) -> None:
        for name in ("n_envs", "batch_size", "batch_length"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not self.train_ratio > 0:
            raise ValueError(f"train_ratio must be > 0, got {self.train_ratio}")
        ratio = self.ratio
        if ratio.numerator * ratio.denominator >= 2**31:
            raise ValueError(
                f"train_ratio={self.train_ratio} gives the update ratio {ratio},"
                " whose numerator times denominator does not fit the int32"
                " schedule arithmetic; use a ratio with a small denominator"
                " (e.g. an integer train_ratio)."
            )

    @property
    def ratio(self) -> Fraction:
        """Updates per transition, train_ratio / (batch_size * batch_length),
        as an exact fraction (of the float's binary value)."""
        return Fraction(self.train_ratio) / (self.batch_size * self.batch_length)

    @property
    def first_update_step(self) -> int:
        """t0: the transition at which the replay reaches batch_size items."""
        return self.batch_length * self.n_envs + self.batch_size

    @property
    def first_update_tick(self) -> int:
        """The tick whose transitions include t0."""
        return (self.first_update_step - 1) // self.n_envs

    def min_ring_rows(self) -> int:
        """Rows per env the ring needs to hold batch_size items at once."""
        return self.batch_length + -(-self.batch_size // self.n_envs)

    def updates_until(self, steps: jax.Array) -> jax.Array:
        """Updates run up to and including transition steps (int32).

        0 before t0, then 1 + floor((steps - t0) r), the ratio r an exact
        fraction: computed as (since_first // denominator) numerator plus
        ((since_first % denominator) numerator) // denominator, so that no
        intermediate exceeds the number of updates or numerator times
        denominator (int32)."""
        numerator, denominator = self.ratio.numerator, self.ratio.denominator
        since_first = jnp.asarray(steps, jnp.int32) - self.first_update_step
        later = (since_first // denominator) * numerator + (
            (since_first % denominator) * numerator
        ) // denominator
        return jnp.where(since_first >= 0, 1 + later, 0)

    def updates_in_tick(self, tick: jax.Array) -> jax.Array:
        """Updates to run after tick tick's rows are added (int32)."""
        tick = jnp.asarray(tick, jnp.int32)
        return self.updates_until((tick + 1) * self.n_envs) - self.updates_until(
            tick * self.n_envs
        )

    def total_updates(self, ticks: int) -> int:
        """Updates after the first ticks ticks (host-side Python int)."""
        since_first = ticks * self.n_envs - self.first_update_step
        return 0 if since_first < 0 else 1 + int(since_first * self.ratio)


# -- The env's sizes -----------------------------------------------------------
class EnvSpec(NamedTuple):
    """The env's sizes as the agent reads them (static)."""

    obs_dim: int
    action_dim: int  # dimension, or number of discrete actions
    discrete: bool


def measure_env(env_args: EnvironmentConfig) -> EnvSpec:
    """The env's sizes for the model. Observations of rank 1 or 2 are
    flattened, as the reference's vector encoder concatenates its keys'
    features; images (rank 3) need the reference's CNN encoder, which Ajax
    does not have yet, and raise. The run's observation features
    (env_args.observers) widen the observation: the row collector stores
    them with it, so the encoder reads them and the decoder reconstructs
    them, as any other column."""
    obs_shape, _ = get_state_action_shapes(env_args.env)
    if len(obs_shape) > 2:
        raise ValueError(
            f"DreamerV3 takes vector observations (rank 1 or 2), got shape"
            f" {tuple(obs_shape)}: Ajax's DreamerV3 does not encode image"
            " observations yet (no CNN encoder). Flatten them, or use an agent"
            " with image support (docs/algorithms/dreamerv3.md)."
        )
    if len(obs_shape) == 2 and feature_width(env_args):
        raise ValueError(
            "DreamerV3 cannot take observation features with the rank-2"
            f" observation {tuple(obs_shape)} yet: the collector appends them on"
            " its last axis, which the encoder's flat width does not count."
        )
    return EnvSpec(
        obs_dim=int(np.prod(obs_shape)) + feature_width(env_args),
        action_dim=int(get_action_dim(env_args.env, env_args.env_params)),
        discrete=not env_args.continuous,
    )


# -- State ---------------------------------------------------------------------
@struct.dataclass(kw_only=True)
class DreamerV3State(BaseAgentState):
    """DreamerV3's state. Beside BaseAgentState's fields, critic_state's
    target_params is the slow critic, its step counting the slow critic's
    updates (update_slow_critic reads it).

    Attributes:
        collector_state: the row collector's state; its policy_carry is the
            acting posterior and previous action (PolicyCarry).
        world_model_state: the world model (enc, rssm, dec, rew, con) and
            its LaProp instance.
        retnorm: the return normaliser.
        replay_state: the replay rings and the online-queue counter
            (ReplayState).
        train_metrics: the training metrics since the last log.

    The schedule needs no state of its own: it is a function of the
    absolute tick, the scan input.
    """

    collector_state: RowCollectorState
    world_model_state: LoadedTrainState
    retnorm: ReturnNormalizer
    replay_state: ReplayState
    train_metrics: MetricsAccumulator
