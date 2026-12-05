"""Proximal Policy Optimization (Schulman, Wolski, Dhariwal, Radford and
Klimov, 2017), as its reference code, OpenAI Baselines' ppo2, runs it.

One iteration of the paper's Algorithm 1. The on-policy family runs the
policy for n_steps in each of n_envs envs; each line after that is a
function below::

    A_t = GAE(gamma, lambda) of V; V_targ = A_t + V(s_t)         compute_gae
    for each of n_epochs, for each minibatch of the rollout:      PPO.update
        r_t = pi(a_t | s_t) / pi_old(a_t | s_t)
        L_clip = -mean min(r_t A_t, clip(r_t, 1 - eps, 1 + eps) A_t)
                 - ent_coef mean H(pi(. | s_t))              compute_policy_loss
        L_V = vf_coef mean max((V(s_t) - V_targ)^2,
                  (V_old + clip(V(s_t) - V_old, -eps, eps) - V_targ)^2) / 2
                                                              compute_value_loss
        one Adam step of each network down L_clip + L_V, the two
        gradients clipped together to max_grad_norm         PPO.minibatch_step

How the rollout is cut into minibatches is ajax.agents.minibatch's
MinibatchScheme. What PPO shares with other agents (its options,
declarations, state and metrics) is in wiring.py; docs/algorithms/ppo.md
gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Optional, Tuple, Union

import distrax
import jax
import jax.numpy as jnp

from ajax.agents.diagnostics import approximate_kl, explained_variance, mean_policy_std
from ajax.agents.families import TrainContext
from ajax.agents.minibatch import (
    MinibatchScheme,
    choose_minibatch_scheme,
    get_actions_and_log_probs,
    rollout_steps_and_envs,
    train_on_minibatches_for_epochs,
)
from ajax.agents.PPO.presets import PRESETS as PRESETS  # read by PPO.preset
from ajax.agents.PPO.wiring import (
    PPO_HIDDEN_INIT,
    AuxiliaryLogs,
    PolicyAuxiliaries,
    PPOState,
    PPOWiring,
    ValueAuxiliaries,
    adjust_value_targets_by_extensions,
    make_extensions_actor_loss,
    make_extensions_critic_loss,
)
from ajax.agents.recurrent import (
    compute_rollout_values,
    policy_and_values_on_minibatch,
)
from ajax.agents.returns import compute_gae
from ajax.agents.update_steps import (
    apply_gradients_clipped_together,
    compute_gradients,
    derive_extensions_key,
)
from ajax.buffers.utils import as_read
from ajax.environments.utils import check_if_environment_has_continuous_actions
from ajax.extensions.base import merge_metrics
from ajax.networks.distributions import policy_entropy, recompute_log_prob
from ajax.networks.memory import MemoryConfig
from ajax.networks.networks import predict_value
from ajax.networks.sharing import use_critic_encoder
from ajax.schedule import Schedule, schedule_value_at
from ajax.state import Transition
from ajax.types import Architecture, FloatOrCallable, InitializationFunction


@dataclass(kw_only=True, eq=False, repr=False)
class PPO(PPOWiring):
    """Proximal Policy Optimization, for discrete and continuous actions.

    The defaults are ppo2's MuJoCo configuration; docs/algorithms/ppo.md
    lists them with their sources and the few places Ajax differs.
    """

    n_envs: int = 1
    actor_learning_rate: FloatOrCallable = 3e-4
    critic_learning_rate: FloatOrCallable = 3e-4
    actor_architecture: Architecture = ("64", "tanh", "64", "tanh")
    critic_architecture: Architecture = ("64", "tanh", "64", "tanh")
    gamma: float = 0.99
    gae_lambda: float = 0.95
    #: One global norm over both networks' gradients; None leaves them unclipped.
    max_grad_norm: Optional[float] = 0.5
    ent_coef: float = 0
    clip_range: Schedule = 0.2  # or a function of the timestep
    n_steps: int = 2048
    n_epochs: int = 10
    #: With num_minibatches at 0, sets the number of minibatches, not their
    #: size: max(batch_size, n_steps) // min(batch_size, n_steps).
    batch_size: int = 64
    #: When > 0, the minibatches of each epoch (brax's convention).
    num_minibatches: int = 0
    adam_eps: float = 1e-5
    #: The critic's loss is vf_coef * 0.5 * MSE, as ppo2's; SB3's vf_coef
    #: weighs the whole MSE, so its 0.5 is 1.0 here.
    vf_coef: float = 0.5
    #: Keep each new value within clip_range of the one the rollout was
    #: collected with. None clips, except with unroll_length.
    clip_value_loss: Optional[bool] = None
    normalize_advantage: bool = True
    #: brax's minibatches: fragments of unroll_length steps, each in time
    #: order, GAE recomputed in each minibatch. None: GAE once on the
    #: rollout, its single steps shuffled.
    unroll_length: Optional[int] = None
    #: A memory block, MemoryConfig("gru", 64) or {"kind": "lstm",
    #: "hidden_size": 64}: PPO then trains with BPTT (docs/guide/memory.md).
    memory: Optional[Union[MemoryConfig, dict]] = None
    #: A recurrent policy's sequence length; None derives it from the
    #: minibatches. Each sequence starts from the memory recomputed with the
    #: current parameters, never a zero one mid-episode.
    bptt_length: Optional[int] = None
    #: The hidden layers' initialiser, with or without memory; None is the same.
    encoder_kernel_init: Optional[Union[str, InitializationFunction]] = PPO_HIDDEN_INIT
    #: One learned log-std per action dimension, starting at std 1, never
    #: clipped. False and log_std_init -1.0 give a state-dependent head.
    log_std_state_independent: bool = True
    log_std_init: float = 0.0
    log_std_bounds: Optional[Tuple[float, float]] = None
    #: Squashed or not, the action is read in [-1, 1] and mapped onto the
    #: env's bounds, clipped there first.
    squash: bool = False
    #: "env" reads the Gaussian's sample in the env's own units, only
    #: clipped to its box, as stable-baselines3's PPO does.
    action_units: str = "unit"
    #: Observations and discounted returns normalised by running statistics
    #: and clipped at 10, as ppo2's VecNormalize wrapper.
    normalize_observations: bool = True
    observation_clip: Optional[float] = 10.0
    normalize_rewards: bool = True

    def init(self, key: jax.Array, context: TrainContext) -> PPOState:
        """The initial actor, critic and collector (holding a stateful
        expert's initial state)."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        env_args = context.env_args
        continuous = check_if_environment_has_continuous_actions(
            env_args.env, env_params=env_args.env_params
        )
        actor_state, critic_state = context.make_actor_critic(
            init_key,
            continuous=continuous,
            action_value=False,
            squash=context.network_args.squash,
            num_critics=1,
        )
        return PPOState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            collector_state=context.make_collector(collector_key),
            n_updates=0,
        )

    def update(
        self,
        agent_state: PPOState,
        rollout: Transition,
        agent_state_at_rollout_start: PPOState,
        context: TrainContext,
    ) -> tuple[PPOState, AuxiliaryLogs]:
        """One PPO update on the rollout collected from
        agent_state_at_rollout_start: n_epochs passes over its minibatches."""
        n_steps, n_envs = rollout_steps_and_envs(rollout)
        minibatch_scheme = choose_minibatch_scheme(
            self, n_steps, n_envs, context.recurrent
        )
        actions, log_probs = get_actions_and_log_probs(rollout)
        # The update's key shuffles the rollout. The extensions' reward and
        # on_target phases draw on keys derived from it apart, so they never
        # reuse the shuffle's randomness.
        shuffle_key, agent_state = agent_state.get_keys_and_new_state()
        reward_key, target_key = jax.random.split(derive_extensions_key(shuffle_key))
        # The rewards learned from: the env's, unless an extension replaces
        # them (GAIL's discriminator).
        rewards = rollout.reward
        reward_metrics: dict[str, Any] = {}
        if "reward" in context.extensions.implemented_phases():
            agent_state, rewards, reward_metrics = context.extensions.apply_reward(
                agent_state,
                {
                    "observations": as_read(rollout.obs),
                    "raw_observations": rollout.raw_obs,
                    "actions": actions,
                },
                rewards,
                agent_state.collector_state.timestep,
                reward_key,
                context.total_timesteps,
            )
        batch = {
            "obs": rollout.obs,
            "actions": actions,
            "log_probs": log_probs,
            "raw_actions": rollout.raw_action,
            # The environment's own observations, which only an expert reads
            # (ImitationLoss, in actor_loss); jit drops them where none does.
            "raw_obs": rollout.raw_obs,
        }
        # What GAE reads of each step beside its observation, on the rollout
        # or in each minibatch.
        outcomes = {
            "next_obs": rollout.next_obs,
            "terminated": rollout.terminated,
            "truncated": rollout.truncated,
            "rewards": rewards,
        }
        rollout_metrics: dict = {}  # the extensions' on the rollout's targets
        memories = None  # a recurrent policy's, at the start of each sequence

        if minibatch_scheme.advantages_per_minibatch:
            # GAE is computed in each minibatch, with the critic as it is at
            # that step (brax's PPO), so each minibatch carries what GAE reads.
            batch.update(outcomes)
        else:
            # GAE once, on the whole rollout, with the critic that collected it.
            # A CNN critic's activations are large, so it values the rollout
            # one minibatch's worth of steps at a time; an MLP's are small
            # and one pass is faster.
            num_value_chunks = (
                minibatch_scheme.num_minibatches
                if self.cnn_image_shape is not None
                else 1
            )
            agent_state, values, next_values, memories = compute_rollout_values(
                agent_state,
                rollout,
                agent_state_at_rollout_start,
                minibatch_scheme.length,
                num_chunks=num_value_chunks,
            )
            gae, value_targets, rollout_metrics, extension_states = (
                self.compute_advantages(
                    agent_state,
                    {**batch, **outcomes},
                    values,
                    next_values,
                    target_key,
                    context,
                )
            )
            agent_state = agent_state.replace(ext_state=extension_states)
            batch.update({"targets": value_targets, "gae": gae})
            if self.clips_value_loss():
                # compute_value_loss keeps each new value near the one the
                # rollout was collected with (ppo2's OLDVPRED).
                batch["collected_values"] = values

        agent_state, aux = train_on_minibatches_for_epochs(
            agent_state,
            shuffle_key,
            cut_into_minibatches=partial(
                minibatch_scheme.cut_into_minibatches, batch, memories=memories
            ),
            gradient_step=partial(
                self.minibatch_step, minibatch_scheme=minibatch_scheme, context=context
            ),
            n_epochs=self.n_epochs,
        )
        # on_target ran once, over the rollout, unless the advantages are per minibatch.
        aux = aux.replace(
            extensions=merge_metrics(reward_metrics, rollout_metrics, aux.extensions)
        )
        agent_state = agent_state.replace(n_updates=agent_state.n_updates + 1)
        return agent_state, aux

    def compute_advantages(
        self,
        agent_state: PPOState,
        steps: dict,
        values: jax.Array,
        next_values: jax.Array,
        key: jax.Array,
        context: TrainContext,
    ) -> tuple[jax.Array, jax.Array, dict, tuple]:
        """GAE and the value targets A + V on steps (the whole rollout's or a
        minibatch's: obs, next_obs, rewards, terminated and truncated), the
        targets as the extensions' on_target adjusts them on key. Returns the
        advantages, the targets, the extensions' metrics and their states.

        The advantages and targets enter the losses as fixed inputs: no
        gradient flows back through them."""
        gae, value_targets = compute_gae(
            values=values,
            next_values=next_values,
            rewards=steps["rewards"],
            terminateds=steps["terminated"],
            truncateds=steps["truncated"],
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
        )
        if not context.extensions:
            return gae, value_targets, {}, agent_state.ext_state
        # An extension may reshape the targets (value centering, a reset's
        # cost), from more of the steps than GAE reads.
        value_targets, metrics, extension_states = adjust_value_targets_by_extensions(
            agent_state,
            steps,
            gae,
            values,
            next_values,
            value_targets,
            self.gamma,
            key,
            context,
        )
        return gae, value_targets, metrics, extension_states

    def minibatch_step(
        self,
        agent_state: PPOState,
        minibatch: dict,
        minibatch_scheme: MinibatchScheme,
        context: TrainContext,
    ) -> tuple[PPOState, AuxiliaryLogs]:
        """One gradient step of both networks on the minibatch, down the sum
        of the policy and value losses, the two gradients clipped together.
        With separate encoders the sum changes nothing, as each network's
        gradient is that of its own loss; a shared encoder takes both."""
        # The minibatch's key: a squashed policy's entropy is sampled with it,
        # and the extensions' keys below are derived from it.
        entropy_key = minibatch["entropy_key"]
        target_metrics: dict = {}
        critic, actor = agent_state.critic_state, agent_state.actor_state
        # The extensions' target and loss terms, each on a key of its own.
        target_key, critic_key, actor_key = jax.random.split(
            derive_extensions_key(entropy_key), 3
        )

        if minibatch_scheme.advantages_per_minibatch:
            # brax's PPO: GAE again, on this minibatch, with the current
            # critic. unroll_length refuses a memory, so this critic is
            # feedforward and each value reads its own observation alone.
            values = predict_value(
                critic_state=critic, critic_params=critic.params, x=minibatch["obs"]
            ).squeeze(0)
            next_values = predict_value(
                critic_state=critic,
                critic_params=critic.params,
                x=minibatch["next_obs"],
            ).squeeze(0)
            gae, value_targets, target_metrics, extension_states = (
                self.compute_advantages(
                    agent_state, minibatch, values, next_values, target_key, context
                )
            )
            agent_state = agent_state.replace(ext_state=extension_states)
        else:
            gae, value_targets = minibatch["gae"], minibatch["targets"]

        clip_range = schedule_value_at(
            self.clip_range, agent_state.collector_state.timestep
        )
        value_clip_range = clip_range if self.clips_value_loss() else None

        def compute_total_loss(params: tuple) -> tuple:
            actor_params, critic_params = params
            policy, value_preds = policy_and_values_on_minibatch(
                actor, actor_params, critic, critic_params, minibatch
            )
            value_loss, value_out = compute_value_loss(
                value_preds,
                minibatch,
                value_targets,
                vf_coef=self.vf_coef,
                compute_extensions_loss=make_extensions_critic_loss(
                    context.extensions,
                    agent_state,
                    critic_key,
                    context.total_timesteps,
                    critic_params,
                    critic,
                ),
                clip_range=value_clip_range,
            )
            policy_loss, policy_out = compute_policy_loss(
                policy,
                minibatch,
                gae,
                clip_coef=clip_range,
                ent_coef=self.ent_coef,
                normalize_advantage=self.normalize_advantage,
                compute_extensions_loss=make_extensions_actor_loss(
                    context.extensions,
                    agent_state,
                    actor_key,
                    context.total_timesteps,
                    actor_params,
                    # An actor sharing the critic's encoder reads it from
                    # critic_params, so an extension's actor term trains it too.
                    use_critic_encoder(actor, critic_params),
                    minibatch["raw_obs"],
                ),
                entropy_key=entropy_key,
            )
            return policy_loss + value_loss, (policy_out, value_out)

        (policy_grads, value_grads), (policy_out, value_out) = compute_gradients(
            compute_total_loss, (actor.params, critic.params)
        )
        (policy_aux, policy_metrics), (value_aux, value_metrics) = policy_out, value_out
        actor, critic, policy_grad_norm, value_grad_norm = (
            apply_gradients_clipped_together(
                actor, critic, policy_grads, value_grads, self.max_grad_norm
            )
        )
        agent_state = agent_state.replace(critic_state=critic, actor_state=actor)
        metrics = merge_metrics(target_metrics, value_metrics, policy_metrics)
        # Each network's gradient norm is the one before the joint clip.
        return agent_state, AuxiliaryLogs(
            policy=policy_aux.replace(grad_norm=policy_grad_norm),
            value=value_aux.replace(grad_norm=value_grad_norm),
            extensions=metrics,
        )


# -- PPO's equations, in the order the update calls them ---------------------
# Not jitted on their own: gamma and gae_lambda may be a sweep member's traced
# values (ActorCritic.train's sweep); the training program compiles them.
def compute_value_loss(
    value_preds: jax.Array,
    minibatch: dict,
    value_targets: jax.Array,
    vf_coef: float = 1.0,
    compute_extensions_loss: Optional[Callable] = None,
    clip_range: Optional[float] = None,
) -> Tuple[jax.Array, Tuple[ValueAuxiliaries, dict]]:
    """vf_coef * 0.5 * MSE(V(s), value_targets), value_preds the critic's
    values V(s) at the minibatch's observations, plus the extensions' term
    (compute_extensions_loss: (observations, value_targets) -> (term,
    metrics)). With clip_range, each squared error is the larger of its own
    and that of V(s) clipped to clip_range around the minibatch's
    collected_values, so the loss stops pulling a value once it has moved
    clip_range towards its target."""
    squared_errors = (value_preds - value_targets) ** 2
    if clip_range is not None:
        collected = minibatch["collected_values"]  # used twice in the clip below
        clipped = collected + jnp.clip(value_preds - collected, -clip_range, clip_range)
        squared_errors = jnp.maximum(squared_errors, (clipped - value_targets) ** 2)
    loss = vf_coef * 0.5 * jnp.mean(squared_errors)
    metrics: dict = {}
    if compute_extensions_loss is not None:
        extensions_loss, metrics = compute_extensions_loss(
            minibatch["obs"], value_targets
        )
        loss = loss + extensions_loss

    aux = ValueAuxiliaries(
        critic_loss=loss,
        predictions=value_preds.mean().flatten(),
        targets=value_targets.mean().flatten(),
        explained_variance=explained_variance(value_preds, value_targets),
    )
    return loss, (aux, metrics)


def compute_policy_loss(
    policy: distrax.Distribution,
    minibatch: dict,
    gae: jax.Array,
    clip_coef: float,
    ent_coef: float,
    normalize_advantage: bool,
    compute_extensions_loss: Optional[Callable] = None,
    entropy_key: Optional[jax.Array] = None,
) -> Tuple[jax.Array, Tuple[PolicyAuxiliaries, dict]]:
    """The clipped surrogate minus ent_coef times the entropy bonus, plus the
    extensions' term (compute_extensions_loss: (observations, pi_mean) ->
    (term, metrics)); with normalize_advantage the advantages are normalised
    per minibatch. policy is the actor's at the minibatch's observations;
    the minibatch also holds the actions taken, their log-probabilities when
    collected, and a squashed policy's actions before the squash
    (raw_actions)."""
    actions, log_probs = minibatch["actions"], minibatch["log_probs"]
    new_log_probs = recompute_log_prob(policy, actions, minibatch["raw_actions"])
    ratio = jnp.exp(new_log_probs - log_probs)

    if normalize_advantage:
        gae = (gae - gae.mean()) / (gae.std() + 1e-8)
    surrogate, clip_fraction = clipped_surrogate(ratio, gae, clip_coef)
    loss_actor = surrogate.mean()
    entropy = policy_entropy(policy, entropy_key).mean()

    total_loss = loss_actor - ent_coef * entropy
    metrics: dict = {}
    if compute_extensions_loss is not None:
        # A discrete policy has no mean action.
        pi_mean = None if isinstance(policy, distrax.Categorical) else policy.mean()
        extensions_loss, metrics = compute_extensions_loss(minibatch["obs"], pi_mean)
        total_loss = total_loss + extensions_loss

    aux = PolicyAuxiliaries(
        policy_loss=total_loss,
        log_probs=new_log_probs.mean(),
        old_log_probs=log_probs.mean(),
        clip_fraction=clip_fraction,
        entropy=entropy,
        approx_kl=approximate_kl(new_log_probs - log_probs),
        policy_std=mean_policy_std(policy),
    )
    return total_loss, (aux, metrics)


def clipped_surrogate(
    ratio: jax.Array, advantages: jax.Array, clip_coef: float
) -> tuple[jax.Array, jax.Array]:
    """The per-sample clipped surrogate loss -min(r A, clip(r) A) and
    the fraction of samples whose ratio is clipped."""
    loss = -jnp.minimum(
        ratio * advantages,
        jnp.clip(ratio, 1.0 - clip_coef, 1.0 + clip_coef) * advantages,
    )
    return loss, (jnp.abs(ratio - 1) > clip_coef).mean()
