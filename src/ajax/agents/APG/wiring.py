"""What APG needs beside its algorithm: what it declares to the framework
and the extensions, how its settings reach the controller and its
optimiser, the checks, the controller and its state, the closed-loop policy
its rollout acts with (through the run's transform, expert and features),
and its state and metrics.

APG.py holds the algorithm and its hyperparameters; docs/algorithms/apg.md
gives each default's source.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, ClassVar, Optional, Union

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax
from flax import struct

from ajax.agents.APG.networks import Controller, PIDHeadConfig
from ajax.agents.families import (
    ExpertGuided,
    GradientClipping,
    OwnIterationAgent,
    TrainContext,
)
from ajax.controller import (
    ActingState,
    ObserveInputs,
    feature_width,
    init_observers,
    observe_features,
    policy_action_dim,
    previous_action_input,
    reads_agent_expert,
    reads_previous_reward,
    restart_observers,
)
from ajax.environments.create import build_record_of
from ajax.environments.differentiable import (
    closed_loop_rollout,
    with_transition_gradients,
)
from ajax.environments.interaction import (
    act_through_expert,
    expert_step,
    init_collector_state,
)
from ajax.environments.system_class import FixedSystem, SystemClass
from ajax.environments.utils import (
    agent_action_to_env,
    check_env_is_gymnax,
    get_state_action_shapes,
)
from ajax.extensions.base import Extension
from ajax.extensions.capabilities import NotWired
from ajax.modules.pid_actor import PIDPolicy
from ajax.networks.memory import zeros_carry_like
from ajax.networks.utils import tx_from_config
from ajax.policy import PolicyCarry, PolicyParts
from ajax.schedule import warmup_cosine_schedule
from ajax.state import (
    BaseAgentState,
    EnvironmentConfig,
    LoadedTrainState,
    NetworkConfig,
    OptimizerConfig,
)

#: A transformer memory starts as the contextual controller's reference
#: starts its GPT: normal(0.02) kernels, the residual projections at
#: 0.02/sqrt(2 n_layer), zero biases. Its other kinds have no reference and
#: keep flax's.
APG_MEMORY_INITS = {"transformer": "nanogpt"}

#: A controller factory builds the policy network from the agent's context:
#: a flax module honouring the Controller contract (ajax.agents.APG.networks),
#: a static stateful attribute, initialize_carry(key, batch_size) when
#: stateful, and __call__ returning a distrax distribution (and the new carry
#: when stateful).
ControllerFactory = Callable[..., Any]


@dataclass(kw_only=True, eq=False, repr=False)
class APGWiring(GradientClipping, ExpertGuided, OwnIterationAgent):
    """APG's base: the families it belongs to and its declarations."""

    # -- Declarations: what the framework and the extensions read ------------
    name = "APG"
    # Its env must expose transition gradients (setup), which refuses a
    # discrete one with that reason.
    action_space = "any"
    capabilities = frozenset({"actor", "obs_networks", "reward_learning"})
    refuses_sweeps = (
        "APG differentiates through the simulator on its own loop, which no"
        " sweep test covers."
    )
    # Its rollout acts through the run's transform (transform_action,
    # actuate) and observes the features (observe) itself.
    supported_extension_phases = OwnIterationAgent.supported_extension_phases.union(
        {"actor_loss", "transform_action", "actuate", "observe"}
    )
    # Unannotated, as the whole contract, so the dataclass makes it no field.
    phase_batch_keys = {  # noqa: RUF012
        "actor_loss": frozenset(
            {
                "actor_state",
                "observations",
                "raw_observations",
                "pi_mean",
                "rollout",
                "returns",
            }
        ),
    }
    # Its rollout traces the env params (a system class's samples).
    supports_batched_env_params = True
    supports_memory = True
    returns_iterations = True

    # -- How the options reach the controller and its optimiser --------------
    def actor_critic_args(self: Any) -> dict[str, Any]:
        return {"actor_learning_rate": self.learning_rate}  # the only network

    def optimizer_settings(self: Any) -> dict[str, Any]:
        # Adam's eps is torch's default, 1e-8, which the reference's AdamW
        # keeps; Ajax's shared default is 1e-5.
        return {"beta_1": self.beta_1, "beta_2": self.beta_2, "eps": 1e-8}

    def configure_call(
        self: Any,
        context: TrainContext,
        n_iterations: int,
        reset_optimizer_on_resume: bool = True,
    ) -> tuple[TrainContext, Optional[Callable[[Any], Any]]]:
        """The call's optimiser, its learning-rate schedule, and whether a
        resume rebuilds the optimiser.

        The schedule counts the optimiser's steps and lives in the
        optimiser's update rule (tx), a static field of the state, so the
        call that builds the optimiser fixes the schedule. Two cases follow:

        - By default (reset_optimizer_on_resume=True, as each call is a
          curriculum stage), every call rebuilds the optimiser and restarts
          the schedule over its own updates.
        - With reset_optimizer_on_resume=False the optimiser is kept, so a
          resumed call runs the schedule of the state it is given, built by
          the run's first call or a checkpoint's 0-step skeleton. Given the
          flag and the run's total_timesteps, that first call spans the
          schedule over the whole run, and a resumed call's own schedule
          goes unused.
        """
        per_update = self.count_iteration_steps(context)[0]
        schedule_updates = (
            n_iterations
            if reset_optimizer_on_resume
            else max(context.total_timesteps // per_update, 1)
        )
        if self.lr_schedule == "warmup_cosine":
            peak = context.actor_optimizer_args.learning_rate
            assert isinstance(peak, (int, float))  # check refuses others
            schedule = warmup_cosine_schedule(
                float(peak),
                # keep at least one decay step for very short runs
                warmup_steps=min(self.warmup_steps, schedule_updates - 1),
                total_steps=schedule_updates,
                end_value_fraction=self.lr_end_fraction,
            )
            # The 1-D parameters keep the peak rate, as in the reference (see
            # contextual_controller).
            optimizer = context.actor_optimizer_args.replace(
                learning_rate=schedule, vector_learning_rate=float(peak)
            )
            context = dataclasses.replace(context, actor_optimizer_args=optimizer)
        if not reset_optimizer_on_resume:
            return context, None
        return context, partial(
            reset_optimizer, optimizer_args=context.actor_optimizer_args
        )

    def count_iteration_steps(self: Any, context: TrainContext) -> tuple[int, str]:
        return context.env_args.n_envs * self.horizon, "n_envs x horizon"

    # -- Refusing what cannot run --------------------------------------------
    def check(self: Any) -> None:
        # Refused at construction, before a train call starts anything (its
        # logging worker).
        if self.objective not in ("return", "reference_mse"):
            raise ValueError(
                f"objective must be 'return' or 'reference_mse', got {self.objective!r}."
            )
        if self.lr_schedule not in (None, "warmup_cosine"):
            raise ValueError(
                "lr_schedule is None (a constant rate) or 'warmup_cosine', got"
                f" {self.lr_schedule!r}."
            )
        if self.lr_schedule is not None and not isinstance(
            self.learning_rate, (int, float)
        ):
            raise ValueError("lr_schedule='warmup_cosine' needs a float learning_rate")

    def setup(self: Any) -> None:
        if build_record_of(self.env_args.env).physics == "warp":
            raise ValueError(
                "APG back-propagates the return through the simulator, and"
                " MuJoCo Warp physics cannot be differentiated through. APG"
                " needs a gymnax env."
            )
        if not check_env_is_gymnax(self.env_args.env):
            raise ValueError("APG needs a gymnax env (differentiable transitions).")
        if reads_previous_reward(self.env_args.observers):
            reason = "its closed-loop rollout passes the features no reward"
            raise NotWired(
                f"APG cannot run PreviousReward yet: {reason}.",
                {"PreviousReward": reason},
            )
        self.env_args = self.env_args.replace(
            env=with_transition_gradients(self.env_args.env)
        )

    def check_recurrent_options(self: Any, extensions: Sequence[Extension]) -> None:
        # Its rollout carries the controller's memory through the expert and
        # the extensions.
        del extensions

    # -- What a training call returns and logs -------------------------------
    def report(self: Any, agent_state: APGState, aux: APGAuxiliaries) -> dict:
        del agent_state
        metrics = {
            "timestep": aux.timestep,
            "Train/loss": aux.loss,
            "Train/matching_loss": aux.matching_loss,
            "Train/m_rmse": aux.m_rmse,
            "Train/grad_norm": aux.grad_norm,
        }
        metrics.update(aux.extensions)
        return metrics

    def policy_parts(self: Any) -> Callable[[Any], PolicyParts]:
        """As its evaluation's rollout acts (make_closed_loop_policy), its
        action mapped onto the env's bounds."""
        env_args, expert = self.env_args, self.expert

        def parts(agent_state: APGState) -> PolicyParts:
            def acting(n_envs: int) -> tuple:
                params = agent_state.actor_state.params
                return make_closed_loop_policy(
                    agent_state, params, env_args, n_envs, expert_policy=expert
                )

            def step(obs, carry, starts, reward, key):
                del reward, key  # it reads neither
                _, policy_step, observe = acting(obs.shape[0])
                memory = carry.memory
                if observe is not None:
                    obs, memory = observe(memory, obs, starts)
                action, memory = policy_step(memory, obs, starts)
                action = agent_action_to_env(action, env_args.env, env_args.env_params)
                return action, PolicyCarry(memory)

            return PolicyParts(lambda n_envs: PolicyCarry(acting(n_envs)[0]), step)

        return parts

    def make_iteration_output(
        self: Any, aux: APGAuxiliaries, evaluations: Optional[dict]
    ) -> APGAuxiliaries:
        """Every update's metrics, as train returns them, with what it
        evaluated and logged (NaN on the updates that do not evaluate; None
        without a logging config)."""
        return dataclasses.replace(aux, evaluations=evaluations)


# -- The controller, its optimiser and a fresh state ---------------------------
def make_controller(
    env_args: EnvironmentConfig,
    network_args: NetworkConfig,
    pid: Optional[PIDHeadConfig],
    squash: bool,
    factory: Optional[ControllerFactory] = None,
) -> nn.Module:
    """The controller: factory's module, or a Controller of the network's
    hidden layers and memory. A transformer memory caches its keys and
    values: every rollout starts from a fresh carry under one set of
    parameters, where that gives the same returns and gradients as caching
    the inputs, at a fraction of the cost (it re-projected the whole window
    at every step)."""
    action_dim = policy_action_dim(env_args)  # gain mode's gains
    if factory is not None:
        return factory(
            env_args=env_args,
            network_args=network_args,
            action_dim=action_dim,
            pid=pid,
            squash=squash,
        )
    architecture = network_args.actor_architecture
    if isinstance(architecture, PIDPolicy):
        raise TypeError(
            "APG's controller takes hidden layers, not a PIDPolicy: its PID is"
            " the output head, pid=PIDHeadConfig(...)."
        )
    return Controller(
        input_architecture=tuple(architecture),
        action_dim=action_dim,
        memory=network_args.memory,
        pid=pid,
        squash=squash,
        cache_keys_values=True,
        compute_dtype=network_args.compute_dtype,
    )


def make_optimizer(optimizer_args: OptimizerConfig) -> optax.GradientTransformation:
    """The controller's AdamW, its learning rate possibly scheduled."""
    return tx_from_config(optimizer_args)


def make_agent_state(
    key: jax.Array,
    env_args: EnvironmentConfig,
    actor_optimizer_args: OptimizerConfig,
    network_args: NetworkConfig,
    pid: Optional[PIDHeadConfig],
    squash: bool,
    controller_factory: Optional[ControllerFactory] = None,
    expert_policy: Any = None,
) -> APGState:
    """A fresh state: the controller, reading the observation and its
    features, its carry for a stateful one, its optimiser and a collector,
    holding expert_policy only for a feature reading it (the rollout
    carries the expert)."""
    training_key, params_key, carry_key, collector_key, evaluation_key = (
        jax.random.split(key, 5)
    )
    controller = make_controller(
        env_args, network_args, pid, squash, factory=controller_factory
    )
    obs_shape, _ = get_state_action_shapes(env_args.env)
    obs_shape = (*obs_shape[:-1], obs_shape[-1] + feature_width(env_args))
    if controller.stateful:
        carry = controller.initialize_carry(carry_key, env_args.n_envs)
        params = controller.init(
            params_key,
            jnp.zeros((1, env_args.n_envs, *obs_shape)),
            hidden_state=carry,
            done=jnp.zeros((1, env_args.n_envs), bool),
        )
    else:
        carry = None
        params = controller.init(params_key, jnp.zeros((1, *obs_shape)))
    actor_state = LoadedTrainState.create(
        params=params,
        tx=make_optimizer(actor_optimizer_args),
        apply_fn=controller.apply,
        hidden_state=carry,
    )
    collector_state = init_collector_state(
        collector_key, env_args=env_args, mode="gymnax", expert_policy=expert_policy
    )
    return APGState(
        rng=training_key,
        eval_rng=evaluation_key,
        actor_state=actor_state,
        critic_state=None,
        collector_state=collector_state,
    )


def reset_optimizer(agent_state: APGState, optimizer_args: OptimizerConfig) -> APGState:
    """A fresh optimiser (its config, zeroed moments, step 0) on the same
    parameters: between curriculum stages each stage runs its own
    learning-rate schedule from the top instead of inheriting the previous
    stage's step count and decayed rate."""
    optimizer = make_optimizer(optimizer_args)
    actor_state = agent_state.actor_state
    actor_state = actor_state.replace(
        tx=optimizer, opt_state=optimizer.init(actor_state.params), step=0
    )
    return agent_state.replace(actor_state=actor_state)


# -- The closed-loop policy the rollout acts with ------------------------------
def make_policy_step(
    actor_state: LoadedTrainState, params: Any, stateful: bool
) -> Callable:
    """(carry, obs, resets) -> (action, carry) for closed_loop_rollout.

    stateful is the static (trace-time) counterpart of actor_state.recurrent,
    which is a pytree leaf inside jit.
    """
    if stateful:

        def policy_step(carry, obs, resets):
            pi, carry = actor_state.apply(
                params, obs[None], hidden_state=carry, done=resets[None]
            )
            return pi.mean()[0], carry

    else:

        def policy_step(carry, obs, resets):
            del resets
            return actor_state.apply(params, obs).mean(), carry

    return policy_step


def make_step_through_expert(
    policy_step: Callable,
    transform: Any,
    expert_policy: Any,
    n_systems: int,
    env_args: Optional[EnvironmentConfig] = None,
) -> Callable:
    """policy_step acting through the run's transform (residual RL, gain
    mode) and the tracked expert, whose state rides in the carry, (actor
    carry, expert state, then, with env_args's features, the observers'
    states and the executed action a feature reads next step, the
    observations holding the env's own columns first). The expert is
    called every step its state is read, as collection calls it (None:
    nothing reads it). The return's gradient runs through the expert too:
    it is part of the loop the controller acts in."""
    env_width = None
    if env_args is not None:
        env_width = get_state_action_shapes(env_args.env)[0][-1]

    def step(carry, obs, resets):
        actor_carry, expert_state, *observed = carry
        action, actor_carry = policy_step(actor_carry, obs, resets)
        raw_obs = obs if env_width is None else obs[..., :env_width]
        if expert_policy is not None:
            acting = ActingState(
                obs=raw_obs, done=resets, timestep=None, expert_state=expert_state
            )
            action, _, expert_state = act_through_expert(
                transform,
                expert_policy,
                acting,
                raw_obs,
                action,
                n_systems,
                stop_gradient=False,
            )
        if env_args is not None:
            observer_states, _ = observed
            previous_action = previous_action_input(
                env_args.observers, action, n_systems, env_args.env, env_args.env_params
            )
            observed = [observer_states, previous_action]
        return action, (actor_carry, expert_state, *observed)

    return step


def make_rollout_observer(
    observers: tuple,
    expert_policy: Any,
    n_systems: int,
    timestep: Any,
    horizon: Any,
) -> Callable:
    """(carry, obs, resets) -> (policy observation, carry) for
    closed_loop_rollout: obs with the observers' features at the timestep
    and horizon the rollout holds, their states, the expert's and the last
    executed action in the carry (actor carry, expert state, observer
    states, previous action: make_step_through_expert's), fresh at each
    episode start. The features keep their gradient."""

    def observe(carry, obs, resets):
        actor_carry, expert_state, observer_states, previous_action = carry
        observer_states, expert_state = restart_observers(
            resets, observers, observer_states, expert_policy, expert_state, n_systems
        )
        inputs = ObserveInputs(
            obs,
            expert_policy,
            expert_state,
            timestep=timestep,
            horizon=horizon,
            differentiable=True,
            previous_action=previous_action,
        )
        observation, observer_states = observe_features(
            obs, inputs, observers, observer_states
        )
        return observation, (
            actor_carry,
            expert_state,
            observer_states,
            previous_action,
        )

    return observe


def make_closed_loop_policy(
    agent_state: APGState,
    params: Any,
    env_args: EnvironmentConfig,
    n_systems: int,
    stateful: Optional[bool] = None,
    expert_policy: Any = None,
) -> tuple[Any, Callable, Optional[Callable]]:
    """(carry, policy_step, observe) of the controller on params acting on
    n_systems envs, for closed_loop_rollout: through the run's transform and
    expert_policy where it has one, observing the run's features.

    stateful (a static flag) defaults to whether the actor carries a hidden
    state, which make_agent_state sets exactly for a stateful controller.
    """
    if stateful is None:
        stateful = agent_state.actor_state.hidden_state is not None
    carry = (
        zeros_carry_like(agent_state.actor_state.hidden_state, n_systems)
        if stateful
        else None
    )
    policy_step = make_policy_step(agent_state.actor_state, params, stateful)
    transform = next(iter(env_args.transforms), None)
    observers, observe = env_args.observers, None
    if transform is not None or observers:
        # The expert, tracked for the transform or a feature reading it.
        if transform is None and not reads_agent_expert(env_args):
            expert_policy = None
        expert_state = None
        if hasattr(expert_policy, "init_state"):
            expert_state = expert_policy.init_state(n_systems)
        carry = (carry, expert_state)
        if observers:
            previous_action = previous_action_input(
                observers, None, n_systems, env_args.env, env_args.env_params
            )
            carry = (*carry, init_observers(observers, n_systems), previous_action)
            collector = agent_state.collector_state
            observe = make_rollout_observer(
                observers,
                expert_policy,
                n_systems,
                collector.timestep,
                collector.max_timesteps,
            )
        policy_step = make_step_through_expert(
            policy_step,
            transform,
            expert_policy,
            n_systems,
            env_args if observers else None,
        )
    return carry, policy_step, observe


# -- The systems a rollout meets, and the expert's return on them -------------
def draw_systems(
    key: jax.Array,
    env_args: EnvironmentConfig,
    system_class: Optional[SystemClass],
    n_systems: int,
) -> tuple[Any, jax.Array]:
    """n_systems systems drawn from system_class (the env's own system
    without one) on key, and the key their rollout takes: a policy and an
    expert rolled out from the same key meet the same systems."""
    system_key, rollout_key = jax.random.split(key)
    if system_class is None:
        system_class = FixedSystem(env_args.env_params)
    return system_class.sample(system_key, n_systems), rollout_key


def compute_expert_returns(
    expert_policy: Any,
    key: jax.Array,
    env_args: EnvironmentConfig,
    system_class: Optional[SystemClass],
    horizon: int,
    n_systems: int,
) -> jax.Array:
    """expert_policy's closed-loop returns (n_systems,) acting alone, in
    agent units, on the systems compute_rollout_returns draws from key, its
    state fresh at each episode start."""
    env_params, rollout_key = draw_systems(key, env_args, system_class, n_systems)
    state = None
    if hasattr(expert_policy, "init_state"):
        state = expert_policy.init_state(n_systems)

    def act(state: Any, obs: jax.Array, resets: jax.Array) -> tuple:
        acting = ActingState(obs=obs, done=resets, timestep=None, expert_state=state)
        return expert_step(expert_policy, acting, obs, n_systems)

    rollout, _ = closed_loop_rollout(
        act,
        state,
        rollout_key,
        env_args.env,
        env_params,
        horizon,
        action_map=lambda action: agent_action_to_env(action, env_args.env, env_params),
    )
    return rollout.reward.sum(0)


# -- State and logged metrics -------------------------------------------------
@struct.dataclass(kw_only=True)
class APGState(BaseAgentState):
    """APG carries no value function: critic_state is None. Keyword-only so
    the narrowed default can sit before the base class's required fields."""

    critic_state: Optional[LoadedTrainState] = None  # type: ignore[assignment]
    # Its actor's hidden_state is the zero carry each rollout starts from,
    # never a live one: a checkpoint restores it from the agent's skeleton
    # (ajax.checkpoint._with_carry_template).
    actor_carry_is_template: ClassVar[bool] = True


@struct.dataclass
class APGAuxiliaries:
    loss: jax.Array  # objective actually minimised (incl. extension terms)
    matching_loss: jax.Array  # -mean_i sum_k r_k, the closed-loop cost
    # sqrt(max(matching_loss, 0) / horizon): the tracking RMSE on a
    # ModelReferenceWrapper task, a rescaled cost on other tasks, and 0 where
    # the mean return is positive.
    m_rmse: jax.Array
    grad_norm: jax.Array  # the gradient's global norm, before clipping
    timestep: Union[int, jax.Array]
    extensions: dict  # the extensions' training metrics
    # With a logging config, what the update evaluated and logged (NaN on
    # the updates that do not evaluate), returned whatever the backend;
    # None without one.
    evaluations: Optional[dict] = None
