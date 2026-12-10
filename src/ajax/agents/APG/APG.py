"""Analytic Policy Gradient (APG): a deterministic controller trained by
back-propagating the closed-loop return through a differentiable simulator.

One iteration on the own-iteration family's loop (OwnIterationAgent), each
line a method or function below::

    sample n_envs systems from the system class          (SystemClass.sample)
    roll the controller out in closed loop for horizon steps, gradients
        flowing through policy, memory carry and environment
                                   compute_rollout_returns (closed_loop_rollout)
    one AdamW step of the controller down -mean_i sum_k r_k       APG.iterate

On a model-reference tracking task (ajax.environments.model_reference) that
objective is the closed-loop matching cost of Busetto et al. 2024, eq. (9),
and sqrt(loss / horizon) is their M-RMSE. No critic, no replay, no
exploration noise: the environment must expose transition gradients (gymnax
with_transition_gradients). The controller is any Controller
(ajax.agents.APG.networks): an MLP, memory-augmented with memory=..., closed
by a learnable PID layer with pid=..., or a downstream module
(controller_factory).

Each evaluation draws num_episode_test systems (and, through the env's
reset, references and initial conditions) from the evaluation key, fresh at
each evaluation and apart from the training draws, and reports the
deterministic closed-loop return and M-RMSE, the paper's validation metric.

APG.contextual_controller is the configuration of Busetto, Breschi,
Forgione, Piga and Formentin, "One controller to rule them all"
(arXiv:2411.06482, 2024): a decoder-only transformer over the tracking
history with a PID output layer, trained on the model-reference matching
cost over a system class, with AdamW and a warmup-cosine schedule. Pair it
with ModelReferenceWrapper (ajax.environments.model_reference) for the task
and train_curriculum (ajax.agents.APG.curriculum) for the paper's staged
training.

What APG shares with other agents (its declarations, settings, checks,
closed-loop policy, state and metrics) is in wiring.py;
docs/algorithms/apg.md gives each default's source.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

import jax
import jax.numpy as jnp
import optax

from ajax.agents.APG.networks import PIDHeadConfig
from ajax.agents.APG.wiring import (
    APG_MEMORY_INITS,
    APGAuxiliaries,
    APGState,
    APGWiring,
    ControllerFactory,
    compute_expert_returns,
    draw_systems,
    make_agent_state,
    make_closed_loop_policy,
)

# Defined in wiring.py and still imported from here.
from ajax.agents.APG.wiring import make_controller as make_controller
from ajax.agents.APG.wiring import make_optimizer as make_optimizer
from ajax.agents.APG.wiring import make_policy_step as make_policy_step
from ajax.agents.APG.wiring import make_rollout_observer as make_rollout_observer
from ajax.agents.APG.wiring import make_step_through_expert as make_step_through_expert
from ajax.agents.APG.wiring import reset_optimizer as reset_optimizer
from ajax.agents.families import TrainContext
from ajax.agents.update_steps import apply_post_update
from ajax.controller import reads_agent_expert
from ajax.environments.differentiable import Rollout, closed_loop_rollout
from ajax.environments.system_class import SystemClass
from ajax.environments.utils import agent_action_to_env
from ajax.networks.memory import MemoryConfig, parse_memory_config, with_default_init
from ajax.state import EnvironmentConfig
from ajax.types import EnvType

# Identity at initialisation (K_P=1, K_I=K_D=0). The reference code
# initialises all three coefficients to 1.0 on an unbounded output; under
# Ajax's tanh-bounded action that init trained markedly worse (pendulum
# tracking, fresh-system M-RMSE 0.33 vs 0.25 for the identity init). These
# runs, and the deviations of contextual_controller, predate the map of
# actions onto the env's bounds: the torque was capped at +-1 of +-2.
_DEFAULT_PID = PIDHeadConfig()
# contextual_controller's: also the reference's first step, with no derivative
# term (PIDOutputHead.zero_first_derivative; owner's decision 2026-12-10).
_CONTEXTUAL_PID = PIDHeadConfig(zero_first_derivative=True)


@dataclass(kw_only=True, eq=False, repr=False)
class APG(APGWiring):
    """Analytic Policy Gradient through a differentiable simulator (the
    module's program).

    Args:
        horizon: The closed-loop rollout length differentiated through.
        learning_rate: AdamW's step size.
        beta_1: AdamW's first-moment decay.
        beta_2: AdamW's second-moment decay.
        lr_schedule: None (constant) or "warmup_cosine": linear warmup over
            warmup_steps updates, then cosine decay to learning_rate *
            lr_end_fraction at the call's last update, for the parameters of
            two or more dimensions; the others keep learning_rate, as in the
            reference (see contextual_controller). When train keeps the
            optimiser (reset_optimizer_on_resume=False), a resumed call runs
            the schedule of the call that built it, the run's first or a
            checkpoint's skeleton: given that flag, that call decays to the
            run's last update, at its total_timesteps.
        warmup_steps: The schedule's warmup, in updates.
        lr_end_fraction: The schedule's final rate, a fraction of the peak.
        max_grad_norm: Global-norm gradient clipping, on by default: BPTT
            over 100 steps of a nonlinear plant across a system class
            diverged without it in our runs (the loss rose 1.2 -> 1.7 M-RMSE
            within a stage) and was stable with it. None disables, as
            contextual_controller does by default (the reference code does
            not clip).
        actor_architecture: The MLP encoder in front of the memory and the
            output; () for a linear embedding only (the paper's choice).
        memory: A MemoryConfig (or its dict form) for a memory-augmented
            controller; None for a memoryless one.
        pid: A PIDHeadConfig to close the controller with a learnable PID
            layer; None for a plain output.
        squash: tanh-bound actions to [-1, 1] (Ajax's convention). Squashed
            or not, [-1, 1] is mapped onto the env's bounds (an unsquashed
            action is clipped there first).
        system_class: The distribution of env params to train across; None
            trains on the env's own params only.
        controller_factory: A builder of a custom policy module, called with
            the env_args, network_args, action_dim, pid and squash keywords;
            it must honour the Controller contract (ajax.agents.APG.networks).
            Downstream projects plug their own architectures into the same
            trainer without touching Ajax.
        objective: What the update descends. "return": minus the mean
            closed-loop return, sum_k r_k over the horizon. "reference_mse":
            the in-context controller's reference code's loss on a tracking
            task, MSELoss over the outputs y_0 .. y_{T-1}, the output stored
            before each step's control (buswayne/in-context-controller at
            7eb094ce17, transformer_onestep_CL.py:43,
            train_onestep_lin_CL.py:217): minus the rewards of steps 0 to
            T-2 (each scores the output after its action, y_1 .. y_{T-1})
            over T, the term of y_0, which no action moves, left out. It
            ignores the last step's reward. contextual_controller's default;
            matching_loss and m_rmse log the return either way.

    An expert_policy runs in the rollout alongside the controller: a
    residual policy or gain mode acts through it, and the observation
    features read it, its gradient included.
    """

    n_envs: int = 8
    horizon: int = 100
    learning_rate: float = 5e-4
    beta_1: float = 0.9
    beta_2: float = 0.999
    lr_schedule: Optional[str] = None
    warmup_steps: int = 0
    lr_end_fraction: float = 0.1
    max_grad_norm: Optional[float] = 1.0
    actor_architecture: Sequence[str] = ("128", "relu", "128", "relu")
    memory: Optional[Union[MemoryConfig, dict]] = None
    pid: Optional[PIDHeadConfig] = None
    squash: bool = True
    system_class: Optional[SystemClass] = None
    controller_factory: Optional[ControllerFactory] = None
    objective: str = "return"

    def __post_init__(self) -> None:
        if self.objective not in ("return", "reference_mse"):
            raise ValueError(
                f"objective must be 'return' or 'reference_mse', got {self.objective!r}."
            )
        # Resolved before the run config records them: the log keeps what runs.
        self.memory = with_default_init(
            parse_memory_config(self.memory), APG_MEMORY_INITS
        )
        self.actor_architecture = tuple(self.actor_architecture)
        super().__post_init__()

    @classmethod
    def contextual_controller(
        cls,
        env_id: str | EnvType,
        system_class: Optional[SystemClass] = None,
        n_envs: int = 1,
        horizon: int = 100,
        n_layers: int = 8,
        n_heads: int = 4,
        d_model: int = 128,
        context: int = 100,
        final_norm: bool = True,
        bias: bool = False,
        layer_norm_epsilon: float = 1e-5,
        mlp_ratio: int = 4,
        learning_rate: float = 5e-4,
        weight_decay: float = 0.0,
        warmup_steps: int = 5000,
        pid: Optional[PIDHeadConfig] = _CONTEXTUAL_PID,
        beta_2: float = 0.95,
        lr_schedule: Optional[str] = "warmup_cosine",
        max_grad_norm: Optional[float] = None,
        actor_architecture: Sequence[str] = (),
        objective: str = "reference_mse",
        **kwargs: Any,
    ) -> APG:
        """The in-context controller of Busetto et al. 2024.

        The sizes are the paper's (Table 2: 8 layers, 4 heads, context 100,
        width 128, one system per update, a horizon of 100), as the
        reference code records no closed-loop run's arguments. The training
        is the reference's: AdamW betas (0.9, 0.95), eps 1e-8, a 5,000-update
        warmup then cosine decay to a tenth of the rate, no gradient
        clipping. The schedule steps the matrices alone; the biases,
        LayerNorm scales and PID gains keep the peak rate, as the reference
        schedules its first parameter group only. Its transformer layers are
        the reference's too (no biases in attention, MLP or LayerNorm,
        LayerNorm epsilon 1e-5, an MLP 4x wide with the exact GELU of torch's
        nn.GELU()), started as its GPT
        (APG_MEMORY_INITS).

        Two deviations, each backed by runs on the pendulum tracking task:
        actions are tanh-bounded (the reference leaves them unbounded), and
        the PID head starts at the identity rather than the reference's
        all-ones gains (_CONTEXTUAL_PID); its first step has no derivative
        term, as the reference's. docs/algorithms/apg.md gives the
        sources. The update descends the reference's loss
        (objective="reference_mse", APG's objective).

        A checkpoint saved before 0.6.0 restores with bias=True,
        layer_norm_epsilon=1e-6 and mlp_ratio=2, the layers Ajax had then;
        final_norm=False rebuilds the transformer without its final
        LayerNorm, only to restore a checkpoint saved before it (see
        MemoryConfig), and goes with MemoryConfig.final_norm. Extra kwargs
        go to APG.
        """
        return cls(
            env_id,
            n_envs=n_envs,
            horizon=horizon,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            beta_2=beta_2,
            lr_schedule=lr_schedule,
            warmup_steps=warmup_steps,
            max_grad_norm=max_grad_norm,
            actor_architecture=actor_architecture,
            memory=MemoryConfig(
                kind="transformer",
                hidden_size=d_model,
                num_layers=n_layers,
                num_heads=n_heads,
                window=context,
                final_norm=final_norm,
                bias=bias,
                layer_norm_epsilon=layer_norm_epsilon,
                mlp_ratio=mlp_ratio,
                gelu_approximate=False,
            ),
            pid=pid,
            system_class=system_class,
            objective=objective,
            **kwargs,
        )

    def init(self, key: jax.Array, context: TrainContext) -> APGState:
        # The collector holds the expert only where a feature reads it.
        reads_expert = reads_agent_expert(context.env_args)
        return make_agent_state(
            key,
            context.env_args,
            context.actor_optimizer_args,
            context.network_args,
            self.pid,
            self.squash,
            controller_factory=self.controller_factory,
            expert_policy=self.expert if reads_expert else None,
        )

    def iterate(
        self, agent_state: APGState, context: TrainContext
    ) -> tuple[APGState, APGAuxiliaries]:
        """One update on a closed-loop rollout through the simulator, then
        the extensions' post_update."""
        rollout_key, extensions_key, agent_state = agent_state.get_keys_and_new_state(2)
        env_args = context.env_args
        horizon = self.horizon
        timestep = agent_state.collector_state.timestep

        def compute_loss(params: Any) -> tuple[jax.Array, tuple[jax.Array, dict]]:
            returns, rollout = compute_rollout_returns(
                agent_state,
                params,
                rollout_key,
                env_args,
                self.system_class,
                horizon,
                env_args.n_envs,
                expert_policy=self.expert,
            )
            matching_loss = -returns.mean()
            objective = matching_loss
            if self.objective == "reference_mse":  # the field's docstring
                objective = -(rollout.reward[:-1].sum(0) / horizon).mean()
            # Along the rollout: what the controller saw (the env's own
            # observations, which APG does not normalise, with their features)
            # and its actions.
            observations = rollout.obs
            if rollout.policy_observation is not None:
                observations = rollout.policy_observation
            actor_batch = {
                "rollout": rollout,
                "returns": returns,
                "actor_params": params,
                "actor_state": agent_state.actor_state,
                "observations": observations,
                "raw_observations": rollout.obs,
                "pi_mean": rollout.policy_action,
            }
            extra, metrics = context.extensions.compute_extensions_actor_loss(
                agent_state,
                actor_batch,
                timestep,
                extensions_key,
                context.total_timesteps,
            )
            return objective + extra, (matching_loss, metrics)

        (loss, (matching_loss, metrics)), grads = jax.value_and_grad(
            compute_loss, has_aux=True
        )(agent_state.actor_state.params)
        actor_state = agent_state.actor_state.apply_gradients(grads=grads)
        new_timestep = timestep + env_args.n_envs * horizon
        agent_state = agent_state.replace(
            actor_state=actor_state,
            collector_state=agent_state.collector_state.replace(timestep=new_timestep),
            n_updates=agent_state.n_updates + 1,
        )
        agent_state = apply_post_update(
            context.extensions,
            agent_state,
            agent_state.collector_state.timestep,
            context.total_timesteps,
        )
        return agent_state, APGAuxiliaries(
            loss=loss,
            matching_loss=matching_loss,
            m_rmse=jnp.sqrt(jnp.maximum(matching_loss, 0.0) / horizon),
            grad_norm=optax.global_norm(grads),
            timestep=new_timestep,
            extensions=metrics,
        )

    def evaluation_metrics(
        self,
        agent_state: APGState,
        key: jax.Array,
        context: TrainContext,
        num_episode_test: int,
    ) -> dict:
        """The deterministic closed-loop return and M-RMSE on
        num_episode_test fresh systems, over the training horizon, and the
        return of eval_expert_policy, else of the agent's expert, acting
        alone on the same systems (NaN without one), as every agent's
        evaluation logs it."""
        env_args = context.env_args
        returns, _ = compute_rollout_returns(
            agent_state,
            agent_state.actor_state.params,
            key,
            env_args,
            self.system_class,
            self.horizon,
            num_episode_test,
            expert_policy=self.expert,
        )
        expert = self._in_agent_units(self.eval_expert_policy) or self.expert
        expert_return = jnp.asarray(jnp.nan, jnp.float32)
        if expert is not None:
            expert_return = compute_expert_returns(
                expert, key, env_args, self.system_class, self.horizon, num_episode_test
            ).mean()
        return {
            "Eval/episodic mean reward": returns.mean(),
            "Eval/m_rmse": jnp.sqrt(jnp.maximum(-returns.mean(), 0.0) / self.horizon),
            "Eval/episodic mean expert reward": expert_return,
            "Eval/expert bias": returns.mean() - expert_return,
        }


# -- The closed-loop return the update differentiates ---------------------------


def compute_rollout_returns(
    agent_state: APGState,
    params: Any,
    key: jax.Array,
    env_args: EnvironmentConfig,
    system_class: Optional[SystemClass],
    horizon: int,
    n_systems: int,
    stateful: Optional[bool] = None,
    expert_policy: Any = None,
) -> tuple[jax.Array, Rollout]:
    """The controller's closed-loop returns (n_systems,) on n_systems fresh
    systems (the env's own system without a system_class), and the rollout.
    The controller acts in [-1, 1], mapped onto each system's action bounds
    (agent_action_to_env, differentiable): Rollout.action is what the env
    received, Rollout.policy_action the controller's, through the run's
    transform and expert_policy where it has one (make_closed_loop_policy).
    """
    env_params, rollout_key = draw_systems(key, env_args, system_class, n_systems)
    carry, policy_step, observe = make_closed_loop_policy(
        agent_state, params, env_args, n_systems, stateful, expert_policy
    )
    rollout, _ = closed_loop_rollout(
        policy_step,
        carry,
        rollout_key,
        env_args.env,
        env_params,
        horizon,
        action_map=lambda action: agent_action_to_env(action, env_args.env, env_params),
        observe=observe,
    )
    return rollout.reward.sum(0), rollout
