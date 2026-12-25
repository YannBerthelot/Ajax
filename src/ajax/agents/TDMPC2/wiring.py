"""What TD-MPC2 needs beside its algorithm: what it declares to the
framework and the extensions, how its settings resolve and size the replay,
its evaluation and logs, the tick's schedules, the checks after a run, and
its state.

TDMPC2.py holds the algorithm and its hyperparameters;
docs/algorithms/tdmpc2.md gives each default's source.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from ajax.agents.families import OwnReplayAgent, TrainContext
from ajax.agents.TDMPC2 import core
from ajax.agents.TDMPC2.buffer import (
    EpisodeBuffer,
    EpisodeBufferState,
    EpisodicBuffer,
    EpisodicBufferState,
    make_episode_buffer,
    replay_capacity,
)
from ajax.agents.TDMPC2.state import TDMPC2Config
from ajax.controller import feature_width
from ajax.environments.row_collector import RowCollectorState
from ajax.environments.utils import (
    agent_episode_length,
    get_action_dim,
    get_state_action_shapes,
)
from ajax.evaluate import evaluate_policy
from ajax.normalizers import RunningScale
from ajax.policy import PolicyParts, row_collector_policy
from ajax.state import BaseAgentState, LoadedTrainState

# Named after the agent's module, which is where a user looks for its logs.
logger = logging.getLogger("ajax.agents.TDMPC2.TDMPC2")


@dataclass(kw_only=True, eq=False, repr=False)
class TDMPC2Wiring(OwnReplayAgent):
    """TD-MPC2's base: the family it belongs to, its declarations, and what
    turns its hyperparameters into a run."""

    #: Simulator steps per episode of a brax or playground env.
    episode_length: int = 1000

    # -- Declarations: what the framework and the extensions read ------------
    name = "TDMPC2"
    refuses_sweeps = (
        "its settings are copied into model_config when it is built"
        " (TDMPC2Config.from_arguments), which no member rebuilds yet."
    )
    capabilities = frozenset(
        {
            "actor",
            "critic_ensemble",
            "discounted",
            "next_action_target",
            "off_policy",
            "policy_density",
            "q_critic",
            "replay",
            "target_critic",
            "reward_learning",
            "warmup",
        }
    )
    # Its row collector and evaluation append the observation features; its
    # optimiser is its own (optim.py), which no extension's settings reach.
    supported_extension_phases = OwnReplayAgent.supported_extension_phases.union(
        {"observe"}
    ).difference({"optimizer_settings"})

    # -- The settings a run resolves -------------------------------------------
    def setup(self: Any) -> None:
        self.model_config = TDMPC2Config.from_arguments(self.config)
        env, params = self.env_args.env, self.env_args.env_params
        obs_shape, _ = get_state_action_shapes(env)
        if len(obs_shape) != 1:
            raise ValueError(
                f"TD-MPC2 takes flat state observations, got shape {obs_shape}"
            )
        # The env's columns, then the observation features the collector appends.
        self.obs_dim = int(obs_shape[0]) + feature_width(self.env_args)
        self.action_dim = int(get_action_dim(env, params))
        # T, in agent steps: never the episode_length argument directly.
        self.agent_episode_length = agent_episode_length(
            env, params, self.action_repeat
        )
        if self.agent_episode_length < self.horizon:
            raise ValueError(
                f"episodes of T = {self.agent_episode_length} agent steps are too"
                f" short for horizon {self.horizon}: a training slice needs"
                " horizon + 1 <= T + 1 rows"
            )
        #: The discount used: gamma, or derived from T (TDMPC2's docstring).
        self.resolved_gamma = (
            core.discount_from_episode_length(
                self.agent_episode_length,
                self.discount_denom,
                self.discount_min,
                self.discount_max,
            )
            if self.gamma is None
            else float(self.gamma)
        )
        if not 0.0 < self.resolved_gamma <= 1.0:
            raise ValueError(f"gamma must be in (0, 1], got {self.resolved_gamma}")
        #: The seed phase used: seed_steps, or derived from T.
        self.resolved_seed_steps = (
            max(1000, 5 * self.agent_episode_length)
            if self.seed_steps is None
            else int(self.seed_steps)
        )
        schedule = {
            "n_envs": self.n_envs,
            "episode_length": self.agent_episode_length,
            "seed_steps": self.resolved_seed_steps,
        }
        ratio = float(self.updates_per_step)
        self.schedule: FixedLengthSchedule | EpisodicSchedule = (
            EpisodicSchedule(**schedule, updates_per_step=ratio)
            if self.episodic
            else FixedLengthSchedule(**schedule, updates_per_step=ratio)
        )
        # The episodic mode's updates wait on each seed's ready episodes
        # (count_updates), so its seeds may update unequally; the paper-era
        # mode's follow the tick, in step.
        self.per_seed_update_counts = self.episodic
        #: The replay's capacity and bytes per seed of the latest train call.
        self.replay_capacity: Optional[int] = None
        self.replay_bytes_per_seed: Optional[int] = None
        # The values actually used, next to the constructor arguments (whose
        # None defaults are resolved above), for the loggers' run config.
        self.config.update(
            {
                "agent_episode_length": self.agent_episode_length,
                "resolved_gamma": self.resolved_gamma,
                "resolved_seed_steps": self.resolved_seed_steps,
            }
        )
        self.config.update(self.model_config.resolved(self.action_dim))

    def set_compute_dtype(self: Any, dtype: str) -> None:
        """The world model's and the policy prior's layers compute in dtype
        (TDMPC2Config.compute_dtype)."""
        self.model_config = self.model_config.replace(compute_dtype=dtype)

    def run_capabilities(self) -> frozenset[str]:
        """The shared run's capabilities, with warmup_steps: whatever
        seed_steps, its seed phase acts uniformly for at least one episode
        (both schedules' seed tick is at least the episode length), where
        the shared rule reads learning_starts."""
        return super().run_capabilities().union({"warmup_steps"})

    def extension_values(self: Any, configs: dict[str, Any]) -> dict[str, Any]:
        # The discount used, over the gamma field (None where it is derived).
        del configs
        return {"gamma": self.resolved_gamma}

    # -- The replay ------------------------------------------------------------
    def prepare_replay(
        self: Any, start_tick: int, end_tick: int, agent_state: Optional[TDMPC2State]
    ) -> tuple[EpisodeBuffer | EpisodicBuffer, Optional[TDMPC2State]]:
        """The replay of a call ending at tick end_tick, for the env steps
        (rows in the episodic mode) the run has taken by then, and the state
        it resumes from, its carried episodes moved into that replay (adopt).
        Records the replay's capacity and bytes, also in the run config."""
        # Per env, the rows the replay stores by then: env steps, or every
        # tick's row in the episodic mode (held ones included).
        per_env = (
            end_tick
            if isinstance(self.schedule, EpisodicSchedule)
            else self.schedule.steps_before(end_tick)
        )
        capacity = replay_capacity(self.buffer_size, per_env * self.n_envs)
        buffer = make_episode_buffer(
            capacity,
            self.n_envs,
            self.agent_episode_length,
            self.obs_dim,
            self.action_dim,
            self.episodic,
        )
        self.replay_capacity = capacity
        self.replay_bytes_per_seed = buffer.nbytes
        self.config.update(
            {"replay_capacity": capacity, "replay_bytes_per_seed": buffer.nbytes}
        )
        logger.info(
            "TD-MPC2 replay: capacity %d %s, %.1f MB per seed",
            capacity,
            "rows" if self.episodic else "env steps",
            buffer.nbytes / 1e6,
        )
        if agent_state is not None:
            # The carried ring is of this buffer's kind (episodic or not).
            replay = buffer.adopt(agent_state.buffer_state, start_tick)  # type: ignore[arg-type]
            agent_state = agent_state.replace(buffer_state=replay)
        return buffer, agent_state

    # -- Evaluation and logs ---------------------------------------------------
    def evaluation_metrics(
        self: Any,
        agent_state: TDMPC2State,
        key: jax.Array,
        context: TrainContext,
        num_episode_test: int,
    ) -> dict:
        """Mean return and length of num_episode_test episodes of the planner
        in eval_mode (no final exploration noise, everything else
        stochastic), on a rebuilt env, its carry from zeros, apart from the
        training one. The key is fresh at each evaluation
        (ajax.log.evaluation_keys), so each starts from new initial states,
        as the reference's resets of its env do."""
        horizon = self.model_config.horizon
        mean_return, mean_length = evaluate_policy(
            context.env_args,
            self.make_planner_policy(agent_state, self.resolved_gamma, eval_mode=True),
            lambda n_envs: jnp.zeros((n_envs, horizon, self.action_dim)),
            num_episode_test,
            key,
            agent_state=agent_state,
        )
        return {
            "Eval/episodic mean reward": mean_return,
            "Eval/mean episodic length": mean_length,
        }

    def policy_parts(self: Any) -> Callable[[Any], PolicyParts]:
        """As its evaluation acts: the planner in eval_mode, its carry from
        zeros."""
        horizon = self.model_config.horizon

        def parts(agent_state: TDMPC2State) -> PolicyParts:
            return row_collector_policy(
                self.env_args,
                agent_state,
                self.make_planner_policy(agent_state, self.resolved_gamma, True),
                lambda n_envs: jnp.zeros((n_envs, horizon, self.action_dim)),
            )

        return parts

    def report(self: Any, agent_state: TDMPC2State, aux: Any) -> dict:
        """The house keys, env_frames and the last update's quantities."""
        del aux
        collector_state = agent_state.collector_state
        metrics = {
            "timestep": collector_state.timestep,
            "env_frames": collector_state.env_steps * self.env_args.action_repeat,
            "Train/episodic mean reward": collector_state.episodic_mean_return,
            "Train/n_updates": agent_state.n_updates,
            "Train/offschedule_dones": collector_state.n_offschedule_dones,
            "Train/terminations": agent_state.n_terminations,
        }
        metrics.update(
            {
                f"Train/{name}": value
                for name, value in agent_state.update_metrics.items()
            }
        )
        return metrics

    # -- The run's length and its checks ---------------------------------------
    def steps_before(self: Any, tick: Any) -> Any:
        """The env steps, summed over envs, of the ticks before tick."""
        return self.schedule.steps_before(tick) * self.env_args.n_envs

    def count_ticks(self: Any, n_timesteps: int, start_tick: int) -> int:
        # The run ends on the tick of its last env step (the schedule's).
        return self.schedule.num_ticks(n_timesteps, start_tick)

    def check_run(self: Any, agent_state: TDMPC2State, end_tick: int) -> None:
        """Refuse a paper-era run whose env terminated: the paper-era TD-MPC2
        bootstraps through every episode end, so a terminating task would
        train on wrong targets; and an episodic run that never updated."""
        if not self.episodic:
            refuse_terminations(agent_state, self.agent_episode_length)
        elif end_tick > self.schedule.seed_tick + self.agent_episode_length:
            # By then every episode running at the seed tick has ended, so
            # an episode of horizon + 1 rows would have been drawn from.
            refuse_untrained(agent_state, self.horizon)


def refuse_untrained(state: Any, horizon: int) -> None:
    """Raise if an episodic run never updated: the replay only draws
    episodes of at least horizon + 1 rows (the reference's strict-length
    slices), and every episode ended within horizon agent steps (the state's
    per-seed update counts)."""
    n_updates = np.asarray(jax.device_get(state.n_updates)).reshape(-1)
    if np.any(n_updates == 0):
        raise ValueError(
            f"TD-MPC2 never updated (updates per seed {n_updates.tolist()}):"
            f" a training slice needs an episode of horizon + 1 = {horizon + 1}"
            f" rows, but every episode terminated within {horizon} agent steps."
            " Lower the horizon or lengthen the episodes."
        )


def refuse_terminations(state: Any, episode_length: int) -> None:
    """Raise if a paper-era run's env ended an episode off its
    episode_length-step schedule or terminated on its last step (the state's
    per-seed counters)."""
    offschedule = np.asarray(
        jax.device_get(state.collector_state.n_offschedule_dones)
    ).reshape(-1)
    terminations = np.asarray(jax.device_get(state.n_terminations)).reshape(-1)
    if np.any(offschedule > 0) or np.any(terminations > 0):
        raise ValueError(
            "TD-MPC2 needs fixed-length, non-terminating episodes, but the env"
            f" ended episodes off the T = {episode_length}-step"
            f" schedule {offschedule.tolist()} times and terminated on its"
            f" last step {terminations.tolist()} times (per seed):"
            " terminations are not supported in the paper-era mode. Pass"
            " episodic=True to train on terminating tasks, e.g."
            ' TDMPC2.preset("MuJoCo", "mujoco:Hopper-v5", episodic=True); see'
            " docs/algorithms/tdmpc2.md (deviation T10)."
        )


# -- The tick's schedules --------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class FixedLengthSchedule:
    """The paper-era mode's seed phase, burst and updates, for n lockstep
    envs, episodes of T agent steps, S seed steps and r updates per env step
    after the burst (the reference's 1).

    On the absolute tick i (period P = T + 1; stepping ticks i mod P < T
    advance every env by one step, the held tick does not):

    - the seed tick is the stepping tick of per-env step k_S = max(S div n,
      T), the first after which the total env steps n (k + 1) exceed S and at
      least one round (n episodes) is committed. For one env k_S = S (S >= T
      is the reference's max(1000, 5 T)): steps 0 .. S act randomly, as the
      reference's do;
    - actions are uniform random on every tick up to the seed tick, and on
      held ticks, whose action is discarded, so the planner never runs there;
    - n_updates(i) is S on the seed tick (the reference's pretraining
      burst), updates_per_tick on later stepping ticks and 0 otherwise.

    The methods take Python ints, NumPy arrays and traced (unbatched) ticks.
    """

    n_envs: int
    episode_length: int
    seed_steps: int
    updates_per_step: float = 1.0

    def __post_init__(self) -> None:
        if self.n_envs < 1 or self.episode_length < 1 or self.seed_steps < 0:
            raise ValueError(
                "need n_envs >= 1, episode_length >= 1 and seed_steps >= 0, got"
                f" {self.n_envs}, {self.episode_length}, {self.seed_steps}"
            )
        if not self.updates_per_step > 0:
            raise ValueError(
                f"updates_per_step must be > 0, got {self.updates_per_step}"
            )

    @property
    def updates_per_tick(self) -> int:
        """Updates per stepping tick after the burst: max(1, round(n r))
        (Python's round, halves to even); n for the reference's r = 1. At
        least one, so a small r never stops training."""
        return max(1, round(self.n_envs * self.updates_per_step))

    @property
    def period(self) -> int:
        """Ticks per episode, T + 1."""
        return self.episode_length + 1

    def tick_of_step(self, step: int) -> int:
        """The tick of per-env env step step, (step div T) P + step mod T:
        also the number of ticks from tick 0 that take step env steps per env
        (a trailing held tick included after a whole episode)."""
        length = self.episode_length
        return (step // length) * self.period + step % length

    def steps_before(self, tick: Any) -> Any:
        """Per-env env steps taken by ticks 0 .. tick - 1: all but the held
        ones, one in each period (a Python int or a traced tick)."""
        return tick - tick // self.period

    def num_ticks(self, n_timesteps: int, start_tick: int = 0) -> int:
        """Ticks of a run of n_timesteps env steps (n_timesteps div n per
        env) from the absolute tick start_tick (a resume). A split run covers
        exactly the ticks of an uninterrupted one: the run ends on the tick of
        its last env step, plus the held tick when that step ends an
        episode."""
        end_step = self.steps_before(start_tick) + n_timesteps // self.n_envs
        return self.tick_of_step(end_step) - start_tick

    @property
    def seed_step(self) -> int:
        """k_S: the per-env env step of the seed tick. At least T, so the seed
        tick follows the first committed round: the sampler never draws from
        an empty replay (committed rounds only grow with the tick)."""
        return max(self.seed_steps // self.n_envs, self.episode_length)

    @property
    def seed_tick(self) -> int:
        """The last random-action stepping tick, followed by the burst."""
        return self.tick_of_step(self.seed_step)

    def is_held(self, tick: Any) -> Any:
        return tick % self.period == self.episode_length

    def random_phase(self, tick: Any) -> Any:
        return (tick <= self.seed_tick) | self.is_held(tick)

    def n_updates(self, tick: Any) -> Any:
        after = jnp.where(tick > self.seed_tick, self.updates_per_tick, 0)
        stepping = jnp.where(tick == self.seed_tick, self.seed_steps, after)
        return jnp.where(self.is_held(tick), 0, stepping).astype(jnp.int32)


@dataclasses.dataclass(frozen=True)
class EpisodicSchedule:
    """The episodic mode's schedule.

    The dynamic reset mode holds an env for the tick of its final
    observation, so ticks are not env steps. With k_S = max(S div n, T):
    random actions on ticks 0 .. k_S (the seed phase counts rows, held ones
    included; at least T + 1 ticks, so every env has finished an episode);
    the burst of S on tick k_S, then, on a tick that stepped stepped > 0
    envs, max(1, round(stepped r)) updates (r = updates_per_step: one per
    env step by default); a run of n_timesteps rows lasts n_timesteps div n
    ticks.
    """

    n_envs: int
    episode_length: int
    seed_steps: int
    updates_per_step: float = 1.0

    def __post_init__(self) -> None:
        if self.n_envs < 1 or self.episode_length < 1 or self.seed_steps < 0:
            raise ValueError(
                "need n_envs >= 1, episode_length >= 1 and seed_steps >= 0, got"
                f" {self.n_envs}, {self.episode_length}, {self.seed_steps}"
            )
        if not self.updates_per_step > 0:
            raise ValueError(
                f"updates_per_step must be > 0, got {self.updates_per_step}"
            )

    @property
    def seed_tick(self) -> int:
        return max(self.seed_steps // self.n_envs, self.episode_length)

    def num_ticks(self, n_timesteps: int, start_tick: int = 0) -> int:
        del start_tick  # every tick is a row per env
        return n_timesteps // self.n_envs

    def steps_before(self, tick: Any) -> Any:
        """Rows per env of ticks 0 .. tick - 1: one each."""
        return tick

    def random_phase(self, tick: Any) -> Any:
        return tick <= self.seed_tick

    def n_updates(self, tick: Any, stepped: Any) -> Any:
        # jnp.round, like Python's round in FixedLengthSchedule, rounds halves
        # to even.
        per_tick = jnp.maximum(1, jnp.round(stepped * self.updates_per_step))
        after = jnp.where((tick > self.seed_tick) & (stepped > 0), per_tick, 0)
        return jnp.where(tick == self.seed_tick, self.seed_steps, after).astype(
            jnp.int32
        )


# -- State ---------------------------------------------------------------------
@struct.dataclass(kw_only=True)
class TDMPC2State(BaseAgentState):
    """The TD-MPC2 agent's state, keyword-only so the narrowed critic_state
    default can sit before the new required fields. It carries the four
    attributes of state.TDMPC2UpdateState, so core.update takes it directly.

    Attributes:
        critic_state: None; the Q ensemble belongs to the world model.
        collector_state: the row collector's state; its policy_carry is the
            planner's per-env warm-start mean prev_mean [n_envs, H, A], its
            timestep counts env (agent) steps.
        buffer_state: the episode ring (buffer.EpisodeBuffer; the episodic
            mode's buffer.EpisodicBuffer).
        update_metrics: the last update's logged quantities, kept across
            ticks without updates (held ticks, seed phase) for logging, as
            the reference keeps its last train_metrics.
        n_terminations: true terminations on scheduled episode ends
            (is_terminal rows), which with the collector's
            n_offschedule_dones make the agent refuse terminating tasks after
            train; every termination in the episodic mode.
    """

    critic_state: Optional[LoadedTrainState] = None  # type: ignore[assignment]
    world_model_state: LoadedTrainState
    q_scale: RunningScale
    pi_gradnorm_sq: jax.Array
    collector_state: RowCollectorState
    buffer_state: EpisodeBufferState | EpisodicBufferState
    update_metrics: dict[str, jax.Array]
    n_terminations: jax.Array
