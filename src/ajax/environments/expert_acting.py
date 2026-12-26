"""An expert policy acting beside the agent during collection.

The expert's state tracked per env, its action at each step, the next action
a replay row stores (next_a_expert), and expert_collect_kwargs: the pipeline
and callbacks collect_experience takes when an agent stores its expert's
actions (residual RL, gain mode, JSRL, IBRL). Look here for the expert's side
of a step.
"""

from typing import Any, Callable, Optional, Tuple

import jax
import jax.numpy as jnp

from ajax.controller import (
    ActingState,
    TransformInputs,
    memory_tracker_of,
)
from ajax.environments.acting import (
    acts_on_the_choice,
    default_pipeline,
)
from ajax.environments.action_stage import apply_action_extensions
from ajax.networks.memory import tree_where_reset


def with_expert_state(collector_state: Any, expert_policy: Any, n_envs: int) -> Any:
    """collector_state holding a stateful expert's initial state (a PID's
    integrator), so the scan carry keeps one shape; unchanged for no expert
    or a stateless one. Collection resets it per env at episode starts."""
    if expert_policy is None or not hasattr(expert_policy, "init_state"):
        return collector_state
    return collector_state.replace(expert_state=expert_policy.init_state(n_envs))


def expert_state_at_step(expert_policy: Any, acting: ActingState, n_envs: int) -> Any:
    """A stateful expert's state for this step: the tracked one, reset to
    its initial state where the previous step ended an episode (the
    auto-reset has already advanced the observation)."""
    initial = expert_policy.init_state(n_envs)
    current = acting.expert_state if acting.expert_state is not None else initial
    return tree_where_reset(acting.done.astype(jnp.bool_), initial, current)


def expert_step(
    expert_policy: Any,
    acting: ActingState,
    raw_obs: jax.Array,
    n_envs: int,
    stop_gradient: bool = True,
) -> Tuple[jax.Array, Any]:
    """The expert's action at raw_obs and its state after the call: a
    stateful expert (with init_state) is called from its state for this
    step (expert_state_at_step), a stateless one on the observation
    alone (its state None). Both held constant, unless a differentiable
    rollout runs through them (stop_gradient False: APG's)."""
    hold = jax.lax.stop_gradient if stop_gradient else (lambda x: x)
    if hasattr(expert_policy, "init_state"):
        state = expert_state_at_step(expert_policy, acting, n_envs)
        action, new_state = expert_policy(state, raw_obs)
        return hold(action), hold(new_state)
    return hold(expert_policy(raw_obs)), None


def act_through_expert(
    transform: Any,
    expert_policy: Any,
    acting: ActingState,
    raw_obs: jax.Array,
    action: jax.Array,
    n_envs: int,
    stop_gradient: bool = True,
) -> Tuple[jax.Array, jax.Array, Any]:
    """(env_action, a_expert, expert_state) for a policy acting without
    a warm-up (UDRL, APG): its action through the run's transform
    (residual RL's transform_action, gain mode's actuate), the
    tracked expert called once from its state at this step (its state after
    the actuation under gain mode). APG differentiates through the expert
    (stop_gradient False): it is part of the loop its return's gradient
    runs through."""
    a_expert, new_state = expert_step(
        expert_policy, acting, raw_obs, n_envs, stop_gradient
    )
    if transform is None:
        return action, a_expert, new_state
    if "transform_action" in transform.implemented_phases():
        inputs = TransformInputs(raw_obs=raw_obs, expert_action=a_expert)
        return transform.transform_action(action, inputs), a_expert, new_state
    state = None
    if hasattr(expert_policy, "init_state"):
        state = expert_state_at_step(expert_policy, acting, n_envs)
    inputs = TransformInputs(expert_policy, state, raw_obs, a_expert)
    env_action, new_state = transform.actuate(action, inputs)
    return env_action, a_expert, new_state


def make_next_expert_fn(expert_policy: Any) -> Optional[Callable]:
    """next_expert_fn(post_step_state, raw_next_obs): the expert's action
    at s_{t+1} from its state after the call at s_t, the action it
    would take next (stored as next_a_expert); None without an expert,
    when collection stores zeros."""
    if expert_policy is None:
        return None
    expert_is_stateful = hasattr(expert_policy, "init_state")

    def next_expert_fn(post_step_expert_state, raw_next_obs):
        if expert_is_stateful and post_step_expert_state is not None:
            a_next, _ = expert_policy(post_step_expert_state, raw_next_obs)
            return a_next
        return expert_policy(raw_next_obs)

    return next_expert_fn


def expert_collect_kwargs(
    expert_policy: Any,
    action_pipeline: Optional[Callable],
    recurrent: bool,
    n_envs: int,
    transform: Any = None,
    warmups: tuple = (),
    extensions: Any = (),
    total_timesteps: int = 1,
) -> dict:
    """collect_experience's action_pipeline and next_expert_fn for an agent
    storing its expert's actions (a_expert at s, next_a_expert at s'), the
    expert called once per step from its state tracked along each
    trajectory (expert_step), before the action is chosen: action_pipeline
    (None: the policy's) reads its action on the acting state
    (expert_action), with the same draws, and the stored action and the
    expert's next state are the call's where the pipeline returns none of
    its own. The run's action extensions act on the pipeline's result (the
    action stage, apply_action_extensions, over total_timesteps). The run's
    transform: a residual one the default pipeline applies to the chosen
    action (a pipeline of the agent's applies it itself); an actuate one (gain
    mode) executes the chosen action through the expert, which that steps,
    and the chosen one is stored. The run's warm-up chooser (warmups) runs
    in the default pipeline; a pipeline of the agent's runs it itself. A
    tracker among extensions (BumplessTracking) gives a track_expert, which
    has the expert's next state follow the action applied, once the env has
    stepped. An actuated expert acts itself: it needs none.
    Without an expert, action_pipeline alone, in the action stage where an
    extension acts there with an expert of its own (IBRL)."""
    if expert_policy is None:
        inner = default_pipeline(action_pipeline, recurrent, n_envs)
        staged = apply_action_extensions(inner, extensions, n_envs, total_timesteps)
        return {"action_pipeline": action_pipeline if staged is inner else staged}
    inner = default_pipeline(
        action_pipeline,
        recurrent,
        n_envs,
        transform=transform,
        after_choice=acts_on_the_choice(transform),
        warmups=warmups,
    )
    inner = apply_action_extensions(inner, extensions, n_envs, total_timesteps)
    actuate = None
    if transform is not None and "actuate" in transform.implemented_phases():
        actuate = transform

    def pipeline(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key):
        a_expert, new_state = expert_step(expert_policy, acting, raw_obs, n_envs)
        acting = acting._replace(expert_action=a_expert)
        result = inner(agent_state, acting, raw_obs, rng, uniform, mix_key, action_key)
        if result.a_expert is None:
            result = result._replace(a_expert=a_expert)
        if result.new_expert_state is None:
            result = result._replace(new_expert_state=new_state)
        if actuate is None:
            return result
        state = None
        if hasattr(expert_policy, "init_state"):
            state = expert_state_at_step(expert_policy, acting, n_envs)
        inputs = TransformInputs(expert_policy, state, raw_obs, a_expert)
        env_action, new_state = actuate.actuate(result.env_action, inputs)
        return result._replace(
            env_action=env_action,
            buffer_action=result.env_action,
            new_expert_state=new_state,
        )

    kwargs: dict[str, Any] = {
        "action_pipeline": pipeline,
        "next_expert_fn": make_next_expert_fn(expert_policy),
    }
    tracker = memory_tracker_of(extensions)
    if tracker is not None and actuate is None:

        def track_expert(acting, raw_obs, command, applied):
            state = expert_state_at_step(expert_policy, acting, n_envs)
            tracked = tracker.track_memory(
                expert_policy, state, raw_obs, command, applied
            )
            return jax.lax.stop_gradient(tracked)

        kwargs["track_expert"] = track_expert
    return kwargs
