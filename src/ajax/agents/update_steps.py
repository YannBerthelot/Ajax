"""The steps an agent's update is written in: a loss's gradients
(compute_gradients), gradient steps with the extensions' loss terms added
(critic_step, which hands the extensions the Q critics' value readers,
critic_value_readers; policy_step; apply_gradients_clipped_together for two
networks clipped together), the extensions' target and post-update phases,
the gates (run_if, run_actor_if) and keys (derive_extensions_key) around
them, and the target critics' Polyak update (update_target_networks).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Union

import jax
import jax.numpy as jnp
import optax

from ajax.agents.recurrent import q_values
from ajax.buffers.utils import BEHAVIOUR_FIELDS, with_row_priorities
from ajax.extensions.base import ExtensionStack, largest_td_error, merge_metrics
from ajax.log import unevaluated
from ajax.networks.convolution import MIN_MULTIPLY_ADDS, one_seed_at_a_time
from ajax.networks.sharing import mirror_shared_encoder
from ajax.random_keys import EXTENSIONS_KEY_TAG, derive_key, fold_index
from ajax.user_warnings import renamed_names, warn_user

#: The keys of the extensions' batches the shared steps below build, which
#: an agent on them declares (ActorCritic.phase_batch_keys), with any it
#: adds: adjust_value_targets's, compute_extensions_critic_loss's, and
#: policy_step's (ACTOR_STEP_KEYS, and with them the rows' entries,
#: REPLAY_ACTOR_KEYS, of which an agent declares those its rows hold).
TARGET_KEYS = frozenset(
    {
        "observations",
        "actions",
        "next_observations",
        "rewards",
        "dones",
        "gamma",
        "reward_scale",
        "raw_next_observations",
        "next_a_expert",
        "next_action",
        "next_actions",
        "critic_subset",
        "next_values",
        "terminated",
        "predictions",
        "target_value_at",
    }
).union(BEHAVIOUR_FIELDS)


CRITIC_LOSS_KEYS = frozenset(
    {
        "observations",
        "actions",
        "next_observations",
        "targets",
        "critic_params",
        "critic_state",
        "actor_state",
        "return_to_go",
        "replay_slots",
        "importance_weights",
    }
).union(BEHAVIOUR_FIELDS)


#: The keys of a prioritised replay's phases' batches (weigh_rows's and
#: reprioritise's), which an agent folding them declares.
PRIORITY_BATCH_KEYS: dict[str, frozenset[str]] = {
    "importance_weights": frozenset({"replay_probabilities", "replay_slots"}),
    "replay_priority": CRITIC_LOSS_KEYS.union({"td_errors"}),
}


ACTOR_STEP_KEYS = frozenset({"pi_mean", "actor_params", "actor_state", "agent_loss"})


REPLAY_ACTOR_KEYS = ACTOR_STEP_KEYS.union(
    {"observations", "raw_observations", "actions", "a_expert", "critic_state"}
)


#: The batch keys a replay actor-critic declares on its three steps.
REPLAY_BATCH_KEYS: dict[str, frozenset[str]] = {
    "on_target": TARGET_KEYS,
    "critic_loss": CRITIC_LOSS_KEYS,
    "actor_loss": REPLAY_ACTOR_KEYS,
}


def apply_post_update(
    extensions: ExtensionStack, agent_state: Any, step: Any, total_steps: int
) -> Any:
    """Apply the extensions' post_update at step on a key derived from the
    updates' stream, which it leaves as it was: a run with extensions draws
    every other key as the run without them."""
    if not extensions:
        return agent_state
    post_update_key = derive_key(agent_state.rng, "post_update")
    return extensions.apply_post_update(agent_state, step, post_update_key, total_steps)


def derive_actor_key(agent_state: Any) -> jax.Array:
    """The key of an actor step that counts on some updates only (a policy
    delay, policy_update_start), derived from the updates' stream without
    advancing it: the stream's next keys are the same whether the step ran,
    or ran and was dropped, and a dropped step's keys are never drawn again."""
    return derive_key(agent_state.rng, "actor")


def scan_on_indexed_keys(
    step: Callable[[Any, Any], tuple[Any, Any]],
    agent_state: Any,
    length: int,
    last: Optional[Callable[[Any, Any], tuple[Any, Any]]] = None,
) -> tuple[Any, Any]:
    """length steps of step(agent_state, None) -> (agent_state, aux) and the
    last one's aux, the i-th step on the updates' stream restarted from one
    of its keys folded with i; then the stream goes on after that one key. It
    advances once whatever the length, so a count of steps (SAC's and REDQ's
    critic updates, DQN's gradient steps) moves no later draw. last, by
    default step, is the last step's function (a replay agent's gradient
    steps, whose earlier ones may leave the actor out)."""
    if length < 1:
        raise ValueError(f"A count of steps is at least 1, got {length}.")
    steps_key, agent_state = agent_state.get_keys_and_new_state()
    indices = jnp.arange(length)

    def step_on_its_key(
        state: Any, index: jax.Array, run: Callable = step
    ) -> tuple[Any, Any]:
        return run(state.replace(rng=fold_index(steps_key, index)), None)

    def step_keeping_no_aux(state: Any, index: jax.Array) -> tuple[Any, None]:
        return step_on_its_key(state, index)[0], None

    # The steps before the last keep no aux, so XLA computes none of it in
    # the loop: their logs, and what REDQ keeps of each step (its critics
    # before it, a copy of every parameter per step). The last step runs
    # alone, once more in the program.
    state = agent_state
    if length > 1:
        state, _ = jax.lax.scan(step_keeping_no_aux, state, indices[:-1])
    stepped, aux = step_on_its_key(state, indices[-1], last or step)
    return stepped.replace(rng=agent_state.rng), aux


def run_if(condition: Any, update: Callable[[Any], Any], state: Any) -> Any:
    """update(state) where condition holds, else state unchanged: a policy
    delay, a target refresh, a warm-up. state is any tree: an agent's
    state, or one network's (DQN's target refresh).

    update returns the new state, or the new state and its metrics.
    Skipped, the metrics have update's structure, read from its trace (with
    the names the extensions log): NaN, -1 in integer leaves
    (ajax.log.unevaluated), which the logger drops; an actor's step keeps
    its last metrics instead (run_actor_if). A
    condition that is the Python True runs update with no gate, the Python
    False (planned before the run) skips it with none. Under
    the seed vmap a condition read from per-seed state runs update every
    time and selects; one from unbatched counters runs it only where it
    holds.
    """
    if condition is True:  # no gate (all_of's, reached's): nothing traced
        return update(state)
    # The branches close over state rather than take it as an operand:
    # with state an operand, SAC's warm-ups (an update returning a state
    # computed outside) compiled to other float rounding than the
    # lax.cond they replaced.
    output_shape = jax.eval_shape(update, state)
    # PyTreeDef compares by structure; its stub does not declare __eq__.
    if jax.tree.structure(output_shape) == jax.tree.structure(state):  # type: ignore[operator]
        if condition is False:  # planned before the run: nothing traced
            return state
        return jax.lax.cond(condition, lambda: update(state), lambda: state)
    metrics = unevaluated(output_shape[1])
    if condition is False:
        return state, metrics
    return jax.lax.cond(condition, lambda: update(state), lambda: (state, metrics))


def reached(start: int, timestep: Any) -> Union[bool, jax.Array]:
    """Whether timestep has reached start, the env steps an update step
    waits for (policy_update_start): the Python True, with nothing traced,
    when start is 0 or less, so an agent without the wait runs the program
    it ran before it had one."""
    if start <= 0:
        return True
    return timestep >= start


def reaches_multiple(every: int, before: Any, count: int) -> Union[bool, Any]:
    """Whether a tick taking the env steps collected from before to before +
    count reaches a multiple of every, the rule of Ajax's other step
    schedules (log_frequency, JSRLCurriculum's gate): the Python True, with
    nothing traced, when every tick does (every <= count). before may be an
    int, a NumPy or a JAX array."""
    if every <= count:
        return True
    return (before + count) // every > before // every


def all_of(*conditions: Union[bool, jax.Array]) -> Union[bool, jax.Array]:
    """Whether every condition holds; the Python Trues among them (no gate)
    add nothing to the program, and with nothing else left it is True."""
    gates = [condition for condition in conditions if condition is not True]
    if not gates:
        return True
    combined = gates[0]
    for gate in gates[1:]:
        combined = jnp.logical_and(combined, gate)
    return combined


def run_actor_if(
    condition: Any,
    update: Callable[[Any], tuple[Any, Any]],
    agent_state: Any,
    keep: bool = False,
) -> tuple[Any, Any]:
    """update(agent_state) -> (agent_state, metrics), an actor's step, where
    condition holds (a policy delay, policy_update_start). Skipped,
    agent_state is unchanged and the metrics are those of the actor's last
    step that ran, which the state keeps (last_actor_metrics, whose slot
    the training loop gives it): a skipped update logs the last real step,
    not NaN or zeros, so curves show no gaps, and NaN, which the logger drops,
    before the first. Without a gate (condition the Python True) update
    runs as it is, its metrics kept only with keep: an agent that keeps
    them (keeps_actor_metrics) and whose gate is open at every update
    (ReplayAgent.from_update_start) keeps the state's slot, so its state,
    and a checkpoint of it, has the gated run's structure."""
    if condition is True:
        stepped, metrics = update(agent_state)
        if keep:
            stepped = stepped.replace(last_actor_metrics=metrics)
        return stepped, metrics
    kept = agent_state.last_actor_metrics
    if kept is None:  # a state the loop gave no slot (a direct call)
        kept = unevaluated(jax.eval_shape(update, agent_state)[1])

    def step_and_keep() -> tuple[Any, Any]:
        stepped, metrics = update(agent_state)
        return stepped.replace(last_actor_metrics=metrics), metrics

    def skip() -> tuple[Any, Any]:
        return agent_state.replace(last_actor_metrics=kept), kept

    # The branches close over the state, as run_if's do.
    return jax.lax.cond(condition, step_and_keep, skip)


def derive_extensions_key(key: jax.Array) -> jax.Array:
    """The extensions' key of a step on key, which the step's own draws
    (on key and the keys it splits off it) never get."""
    return jax.random.fold_in(key, EXTENSIONS_KEY_TAG)


def compute_gradients(
    loss: Callable[[Any], tuple[jax.Array, Any]],
    params: Any,
    min_multiply_adds: int = MIN_MULTIPLY_ADDS,
) -> tuple[Any, Any]:
    """The gradients of loss at params, and what loss returns beside its value.

    loss takes the parameters alone and returns (value, aux): the number to
    minimise and what to keep from computing it (its metrics). An agent fixes
    the loss's other inputs first, in a small local function. params is one
    network's parameters, or a tuple of several networks' (PPO's and APO's
    summed losses), and the gradients have the same structure. A caller that
    logs the loss's value puts it in aux.

    Seeds training together compute these gradients one seed after another
    when a convolution in them runs per seed (min_multiply_adds a call,
    ajax.networks.convolution): batched, every layer's outputs would be
    stacked and split again for the next layer. On octax's network that was
    faster for PPO and PQN, while MinAtar's small network ran slower one seed
    at a time, so other gradients stay batched (figures in
    PERFORMANCE_REPORT.md).
    """
    return one_seed_at_a_time(
        jax.grad(loss, has_aux=True), params, min_multiply_adds=min_multiply_adds
    )


def gradient_step(train_state: Any, loss_fn: Callable) -> tuple[Any, Any, jax.Array]:
    """One optimiser step down loss_fn(params) -> (loss, aux).

    Returns the stepped train state, the loss's aux and the global norm
    of the gradients, before any clipping the optimiser does (a caller that
    does not log it leaves it to dead-code elimination).
    """
    grads, aux = compute_gradients(loss_fn, train_state.params)
    return train_state.apply_gradients(grads=grads), aux, optax.global_norm(grads)


def adjust_value_targets(
    extensions: ExtensionStack,
    agent_state: Any,
    batch: Any,
    target_q: jax.Array,
    key: jax.Array,
    total_timesteps: int,
    *,
    rewards: jax.Array,
    dones: jax.Array,
    gamma: Optional[float],
    reward_scale: float,
    next_actions: Optional[jax.Array] = None,
    critic_subset: Optional[jax.Array] = None,
    next_values: Optional[jax.Array] = None,
    predictions: Optional[Callable] = None,
    target_value_at: Optional[Callable] = None,
) -> tuple[jax.Array, dict, Any]:
    """target_q as the extensions' on_target adjusts it, no gradient
    flowing back through it (stop_gradient), their metrics and agent_state
    with the extensions' states as on_target left them: critic_step's first
    half, which an agent whose target comes out of its own critic pass
    (CrossQ) calls inside its loss.

    batch is a Transition. rewards, dones (where the bootstrap is cut),
    gamma (None for an average-reward agent), reward_scale and next_actions
    (the next actions the target scored; None for a target scoring a state
    value, IQL's V(s')) and critic_subset (the indices of the target critics
    whose minimum it took, REDQ's random subset; None for a target over all
    its critics) are what the target used; next_values the value it
    bootstrapped at s', before gamma, the cut and the reward scale (a
    distributional target's mean); predictions() the critics' mean
    prediction at the batch's rows, which the loss regresses, and
    target_value_at(observations, actions) their mean value at the target's
    parameters (the step's where there is no target critic), each run only
    by an extension reading it. The phase draws on a key derived from key,
    the step's (derive_extensions_key).
    """
    target_batch = {
        "observations": batch.obs,
        "actions": batch.action,
        "next_observations": batch.next_obs,
        "rewards": rewards,
        "dones": dones,
        "gamma": gamma,
        "reward_scale": reward_scale,
        # The env's own s' and the agent's expert's action there, from its
        # state; None where the replay keeps neither (a run without an expert).
        "raw_next_observations": batch.raw_next_obs,
        "next_a_expert": batch.next_a_expert,
        # The dataset's action at s' (NaN where unknown); None unstored.
        "next_action": batch.next_action,
        "next_actions": next_actions,
        "critic_subset": critic_subset,
        "next_values": next_values,
        # The episode's own end, where dones may not cut (a continuing run).
        "terminated": batch.terminated,
        "predictions": predictions,
        "target_value_at": target_value_at,
        **behaviour_of(batch),
    }
    target_key, _ = jax.random.split(derive_extensions_key(key))
    timestep = agent_state.collector_state.timestep
    target_q, metrics, ext_state = extensions.adjust_value_targets(
        agent_state, target_batch, target_q, timestep, target_key, total_timesteps
    )
    agent_state = agent_state.replace(ext_state=ext_state)
    return jax.lax.stop_gradient(target_q), metrics, agent_state


def behaviour_of(batch: Any) -> dict:
    """The distribution each of batch's rows' actions was drawn from, as the
    replay keeps it (BEHAVIOUR_FIELDS): None where it does not."""
    return {name: getattr(batch, name) for name in sorted(BEHAVIOUR_FIELDS)}


def compute_extensions_critic_loss(
    extensions: ExtensionStack,
    agent_state: Any,
    batch: Any,
    params: Any,
    target_q: jax.Array,
    key: jax.Array,
    total_timesteps: int,
) -> tuple[jax.Array | float, dict]:
    """The extensions' critic_loss terms at the critic's params (the
    differentiated ones) on batch against target_q (no gradient flows
    back through it), and
    their metrics: critic_step's second half, on a key derived from
    key, the step's."""
    loss_batch = critic_loss_batch(agent_state, batch, params, target_q)
    _, loss_key = jax.random.split(derive_extensions_key(key))
    timestep = agent_state.collector_state.timestep
    return extensions.compute_extensions_critic_loss(
        agent_state, loss_batch, timestep, loss_key, total_timesteps
    )


def critic_loss_batch(
    agent_state: Any, batch: Any, params: Any, target_q: jax.Array
) -> dict:
    """The critic_loss phase's batch (CRITIC_LOSS_KEYS) of batch, a
    Transition, at the critic's params against target_q."""
    return {
        "observations": batch.obs,
        "actions": batch.action,
        "next_observations": batch.next_obs,
        "targets": target_q,
        "critic_params": params,
        "critic_state": agent_state.critic_state,
        "actor_state": agent_state.actor_state,
        "return_to_go": batch.return_to_go,
        "replay_slots": batch.replay_slot,
        "importance_weights": batch.importance_weight,
        **behaviour_of(batch),
    }


def bind_critic_objective(
    extensions: ExtensionStack,
    agent_state: Any,
    key: jax.Array,
    total_timesteps: int,
    weights: Optional[jax.Array] = None,
) -> Optional[Callable[[jax.Array, jax.Array], jax.Array]]:
    """The critics' regression loss an extension puts in place of the
    agent's (ExtensionStack.bind_critic_objective), bound before the update
    on key, so to the extension's state as the previous update left it, at
    the collector's step, with the batch's importance weights, weights
    (weigh_rows); None without one, or without weights the agent's mean
    squared error, which they weigh."""
    objective_key = derive_key(derive_extensions_key(key), "critic_objective")
    timestep = agent_state.collector_state.timestep
    return extensions.bind_critic_objective(
        agent_state, timestep, objective_key, total_timesteps, weights
    )


def weigh_rows(
    extensions: ExtensionStack,
    agent_state: Any,
    batch: Any,
    key: jax.Array,
    total_timesteps: int,
) -> Any:
    """batch, a replay's Transition, with each row's importance weight
    (Extension.importance_weights) at the collector's step, on a key
    derived from key, the update's; batch itself where no extension weighs
    the rows."""
    if "importance_weights" not in extensions.implemented_phases():
        return batch
    rows = {
        "replay_probabilities": batch.replay_probability,
        "replay_slots": batch.replay_slot,
    }
    weights_key = derive_key(derive_extensions_key(key), "importance_weights")
    timestep = agent_state.collector_state.timestep
    weights = extensions.apply_importance_weights(
        agent_state, rows, timestep, weights_key, total_timesteps
    )
    if weights is None:
        return batch
    return batch.replace(importance_weight=jax.lax.stop_gradient(weights))


def reprioritise(
    extensions: ExtensionStack,
    agent_state: Any,
    stepped: Any,
    batch: Any,
    target_q: jax.Array,
    key: jax.Array,
    total_timesteps: int,
) -> Any:
    """stepped, its replay's rows of batch given the priorities of their
    errors at agent_state's critics, before the step (Schaul et al. 2016,
    Algorithm 1, line 12): their largest absolute TD error
    (largest_td_error), or an extension's (Extension.replay_priority), on
    a key derived from key, the step's. stepped itself where the replay
    draws its rows uniformly."""
    prioritised = extensions.prioritised_replay
    if prioritised is None:
        return stepped
    critic = agent_state.critic_state
    predictions = q_values(critic, critic.params, batch.obs, batch.action)
    td_errors = jax.lax.stop_gradient(predictions - target_q)
    rows = critic_loss_batch(agent_state, batch, critic.params, target_q)
    priority_key = derive_key(derive_extensions_key(key), "replay_priority")
    errors = extensions.apply_replay_priority(
        agent_state,
        {**rows, "td_errors": td_errors},
        agent_state.collector_state.timestep,
        priority_key,
        total_timesteps,
    )
    if errors is None:
        errors = largest_td_error(td_errors)
    leaves = prioritised.priority_leaves(jax.lax.stop_gradient(errors))
    collector = stepped.collector_state
    replay = with_row_priorities(collector.buffer_state, batch.replay_slot, leaves)
    return stepped.replace(collector_state=collector.replace(buffer_state=replay))


def critic_value_readers(
    critic_state: Any, observations: jax.Array, actions: jax.Array
) -> tuple[Callable, Callable]:
    """adjust_value_targets's predictions and target_value_at for an ensemble of Q
    critics: their mean prediction at the batch's rows (observations,
    actions) at the step's parameters, which the loss regresses, and their
    mean value at given observations and actions at the target's (the
    step's where there are no target critics). No gradient flows back, and
    each reads the critics only where an extension calls it."""

    def mean_value(params: Any, obs: jax.Array, taken: jax.Array) -> jax.Array:
        values = q_values(critic_state, params, obs, taken)
        return jax.lax.stop_gradient(jnp.mean(values, axis=0))

    def predictions() -> jax.Array:
        return mean_value(critic_state.params, observations, actions)

    def target_value_at(obs: jax.Array, taken: jax.Array) -> jax.Array:
        target_params = critic_state.target_params
        if target_params is None:
            target_params = critic_state.params
        return mean_value(target_params, obs, taken)

    return predictions, target_value_at


def critic_step(
    agent_state: Any,
    batch: Any,
    target_q: jax.Array,
    value_loss: Callable[[Any, jax.Array], tuple[jax.Array, Any]],
    extensions: ExtensionStack,
    key: jax.Array,
    total_timesteps: int,
    **target_args: Any,
) -> tuple[Any, Any, jax.Array, dict]:
    """A replay agent's critic step on batch (a Transition).

    Applies the extensions' on_target to target_q, no gradient flowing
    back through it (adjust_value_targets, which target_args reach: what the target
    used), then steps the critic down value_loss(params, target_q) ->
    (loss, aux) plus their critic_loss terms
    (compute_extensions_critic_loss). The value readers on_target may call,
    predictions and target_value_at, are the Q critics' at the batch's rows
    (critic_value_readers) unless target_args holds the agent's. The phases
    draw on keys derived from key, the step's, on which the agent may draw
    too. A prioritised replay's rows of batch then take their new
    priorities (reprioritise). Returns agent_state with the stepped critic,
    the extensions' states as on_target left them and the replay's
    priorities, aux, the gradients' norm (gradient_step) and the two phases'
    metrics.
    """
    if "predictions" not in target_args:
        predictions, target_value_at = critic_value_readers(
            agent_state.critic_state, batch.obs, batch.action
        )
        target_args.update(predictions=predictions, target_value_at=target_value_at)
    target_q, target_metrics, agent_state = adjust_value_targets(
        extensions,
        agent_state,
        batch,
        target_q,
        key,
        total_timesteps,
        **target_args,
    )

    def total_critic_loss(params: Any) -> tuple[jax.Array, Any]:
        loss, aux = value_loss(params, target_q)
        extra, loss_metrics = compute_extensions_critic_loss(
            extensions, agent_state, batch, params, target_q, key, total_timesteps
        )
        return loss + extra, (aux, loss_metrics)

    critic_state, (aux, loss_metrics), grad_norm = gradient_step(
        agent_state.critic_state, total_critic_loss
    )
    metrics = merge_metrics(target_metrics, loss_metrics)
    # An actor reading the critic's encoder steps on it as this step left it
    # (SAC-AE's and DrQ's order: the critic, then the actor).
    stepped = mirror_shared_encoder(agent_state.replace(critic_state=critic_state))
    stepped = reprioritise(
        extensions, agent_state, stepped, batch, target_q, key, total_timesteps
    )
    return stepped, aux, grad_norm, metrics


def bootstrap_cuts(terminated: jax.Array, extensions: ExtensionStack) -> jax.Array:
    """Where a replay target cuts its bootstrap: at the terminations, unless
    an extension has it go on through them into the reset observation the
    replay stores there (ResetCost)."""
    if extensions.continues_through_terminations:
        return jnp.zeros_like(terminated)
    return terminated


def policy_step(
    agent_state: Any,
    policy_loss: Callable[[Any], tuple[jax.Array, Any, Optional[jax.Array]]],
    extensions: ExtensionStack,
    key: jax.Array,
    total_timesteps: int,
    batch: Any,
    critic_state: Any = None,
) -> tuple[Any, Any, jax.Array, dict]:
    """A replay agent's actor step on batch (a Transition).

    Steps the actor down policy_loss(params) -> (loss, aux, pi_mean)
    (pi_mean: the policy's mean action at the rows, None for a discrete
    policy) plus the extensions' actor_loss terms, on a key
    derived from key, the step's (derive_extensions_key). Their batch holds
    the rows' entries (REPLAY_ACTOR_KEYS: their observations, raw
    observations, actions and the expert's stored actions a_expert, and
    critic_state, the critics the agent's loss reads, None where it reads
    none), with the differentiated actor_params, the actor_state, pi_mean
    and agent_loss. An extension reads only the keys the agent declares
    (phase_batch_keys), those its rows hold.
    Returns agent_state with the stepped actor, aux, the gradients' norm
    (gradient_step) and the phase's metrics: the same order as critic_step,
    so an update chains the two steps on one agent state.
    """
    actor_state = agent_state.actor_state
    rows = {
        "observations": batch.obs,
        # None where the replay keeps none (a run without an expert), never
        # the observations passed off as raw.
        "raw_observations": batch.raw_obs,
        "actions": batch.action,
        "a_expert": batch.a_expert,
        "critic_state": critic_state,
    }

    def total_actor_loss(params: Any) -> tuple[jax.Array, Any]:
        loss, aux, pi_mean = policy_loss(params)
        actor_batch = dict(rows)
        actor_batch.update(
            {
                "pi_mean": pi_mean,
                "actor_params": params,
                "actor_state": actor_state,
                "agent_loss": loss,
            }
        )
        timestep = agent_state.collector_state.timestep
        extra, metrics = extensions.compute_extensions_actor_loss(
            agent_state,
            actor_batch,
            timestep,
            derive_extensions_key(key),
            total_timesteps,
        )
        return loss + extra, (aux, metrics)

    actor_state, (aux, metrics), grad_norm = gradient_step(
        actor_state, total_actor_loss
    )
    return agent_state.replace(actor_state=actor_state), aux, grad_norm, metrics


def actor_step(*args: Any, **kwargs: Any) -> tuple[Any, Any, jax.Array, dict]:
    """policy_step, returning the stepped actor state alone instead of the
    agent state: the form agents written before policy_step call. It goes
    in a later release (CLAUDE.md, refactoring rule 10: expand, then
    contract)."""
    warn_user(
        "ajax.agents.update_steps.actor_step is now policy_step, which returns"
        " the agent state; actor_step still works and goes in a later release.",
        FutureWarning,
    )
    agent_state, aux, grad_norm, metrics = policy_step(*args, **kwargs)
    return agent_state.actor_state, aux, grad_norm, metrics


def clip_global_norm(grads: Any, max_norm: Optional[float], eps: float = 0.0) -> Any:
    """grads (any tree) times min(1, max_norm / (norm + eps)), their
    global norm taken over every leaf at once; None leaves them.

    With eps 0 it is tf.clip_by_global_norm, ppo2's (baselines
    ppo2/model.py:105-107); torch's clip_grad_norm_, which APO's
    reference code calls, adds 1e-6 to the norm (torch 1.5.1,
    torch/nn/utils/clip_grad.py:33-37). max_norm +inf, a sweep's "no clip",
    scales them by exactly 1, a zero norm included; only a norm past
    float32's range would give inf / inf, NaN."""
    if max_norm is None:
        return grads
    scale = jnp.minimum(1.0, max_norm / (optax.global_norm(grads) + eps))
    return jax.tree.map(lambda gradient: gradient * scale, grads)


def apply_gradients_clipped_together(
    actor: Any,
    critic: Any,
    actor_grads: Any,
    critic_grads: Any,
    max_grad_norm: Optional[float],
    norm_eps: float = 0.0,
) -> tuple[Any, Any, jax.Array, jax.Array]:
    """One step of each network's optimiser, their gradients first clipped
    together to one global norm (clip_global_norm), as ppo2's single
    optimiser and APO's reference code clip every parameter's gradient at
    once. With Adam (PPO, APO), which works per coordinate, the two
    optimisers act as one over the whole model.

    Returns the stepped actor and critic, then each one's gradient norm
    before the clip."""
    clipped_actor_grads, clipped_critic_grads = clip_global_norm(
        (actor_grads, critic_grads), max_grad_norm, norm_eps
    )
    actor = actor.apply_gradients(grads=clipped_actor_grads)
    critic = critic.apply_gradients(grads=clipped_critic_grads)
    actor_grad_norm = optax.global_norm(actor_grads)
    critic_grad_norm = optax.global_norm(critic_grads)
    return actor, critic, actor_grad_norm, critic_grad_norm


def update_target_networks(agent_state: Any, tau: float) -> Any:
    """Polyak-average the target critics towards the critics."""
    return agent_state.replace(
        critic_state=agent_state.critic_state.soft_update(tau=tau)
    )


# The names these had before 0.9.0, with a warning until a later release.
__getattr__ = renamed_names(__name__, {"apply_on_target": adjust_value_targets})
