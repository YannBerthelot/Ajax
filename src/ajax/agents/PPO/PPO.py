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

from dataclasses import dataclass, replace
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
from ajax.agents.sweep import swept, switch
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
from ajax.networks.networks import predict_value, with_torch_linear_layers
from ajax.networks.sharing import use_critic_encoder
from ajax.schedule import Schedule, schedule_value_at
from ajax.state import Transition
from ajax.types import Architecture, FloatOrCallable, InitializationFunction


@dataclass(kw_only=True, eq=False, repr=False)
class PPO(PPOWiring):
    """Proximal Policy Optimization, for discrete and continuous actions.
    The defaults are ppo2's MuJoCo configuration (sources in
    docs/algorithms/ppo.md).

    Args:
        max_grad_norm: One gradient-norm clip over both networks together;
            None (or +inf) turns it off.
        clip_range: The ratio clip, a float or a function of the timestep.
        batch_size: With num_minibatches at 0, sets the number of
            minibatches (max(batch_size, n_steps) // min(batch_size,
            n_steps)), not their size.
        num_minibatches: Minibatches per epoch, when positive.
        vf_coef: The critic loss is vf_coef * 0.5 * MSE, so SB3's
            vf_coef=0.5 is 1.0 here.
        clip_value_loss: Limit how far each value moves from its value at
            collection in one update. None: on, except with unroll_length.
        unroll_length: Minibatch fragments of this many consecutive steps,
            advantages recomputed in each (brax). None: single steps.
        memory: A memory block (MemoryConfig or dict); trains with BPTT.
        bptt_length: A recurrent policy's sequence length; None derives it
            from the minibatches.
        log_std_state_independent: One learned log-std per action dimension
            (True) or one computed from the observation (False).
        squash: Bound the Gaussian with tanh.
        action_units: "env" sends the Gaussian's sample to the env in its
            own units, clipped to its box (SB3); "unit" maps [-1, 1] onto it.
        normalize_observations: Running normalisation of the observations,
            clipped at observation_clip (ppo2's VecNormalize; None or +inf:
            unclipped).
        normalize_rewards: Rewards divided by the discounted return's
            running spread, clipped at 10 (ppo2's VecNormalize).
        bootstrap_truncations: A truncated episode's last step bootstraps on
            the value of its final state; False ends the return there as a
            termination does, as ppo2 and CleanRL read gym's time limits.
        torch_linear_init: Every dense layer, a CNN's too, at torch
            nn.Linear's default init (kernel and bias uniform in
            +-1/sqrt(fan_in)), as Stable-Baselines3 with ortho_init=False,
            in place of the kernel and bias inits set.

    Each implementation detail above can vary in one program (train's
    sweep, PPOWiring.sweepable); a normaliser only when the agent is built
    with it on, which keeps its statistics for every member.
    """

    n_envs: int = 1
    actor_learning_rate: FloatOrCallable = 3e-4
    critic_learning_rate: FloatOrCallable = 3e-4
    actor_architecture: Architecture = ("64", "tanh", "64", "tanh")
    critic_architecture: Architecture = ("64", "tanh", "64", "tanh")
    gamma: float = 0.99
    gae_lambda: float = 0.95
    max_grad_norm: Optional[float] = 0.5
    ent_coef: float = 0
    clip_range: Schedule = 0.2
    n_steps: int = 2048
    n_epochs: int = 10
    batch_size: int = 64
    num_minibatches: int = 0
    adam_eps: float = 1e-5
    vf_coef: float = 0.5
    clip_value_loss: Optional[bool] = None
    normalize_advantage: bool = True
    unroll_length: Optional[int] = None
    memory: Optional[Union[MemoryConfig, dict]] = None
    bptt_length: Optional[int] = None
    encoder_kernel_init: Optional[Union[str, InitializationFunction]] = PPO_HIDDEN_INIT
    log_std_state_independent: bool = True
    log_std_init: float = 0.0
    log_std_bounds: Optional[Tuple[float, float]] = None
    squash: bool = False
    action_units: str = "unit"
    normalize_observations: bool = True
    observation_clip: Optional[float] = 10.0
    normalize_rewards: bool = True
    bootstrap_truncations: bool = True
    torch_linear_init: bool = False

    def init(self, key: jax.Array, context: TrainContext) -> PPOState:
        """The initial actor, critic and collector (holding a stateful
        expert's initial state)."""
        training_key, init_key, collector_key, evaluation_key = jax.random.split(key, 4)
        env_args = context.env_args
        continuous = check_if_environment_has_continuous_actions(
            env_args.env, env_params=env_args.env_params
        )
        actor_state, critic_state = self.initial_networks(
            init_key, context, continuous=continuous
        )
        return PPOState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            collector_state=context.make_collector(collector_key),
            n_updates=0,
        )

    def initial_networks(
        self, key: jax.Array, context: TrainContext, continuous: bool
    ) -> tuple[Any, Any]:
        """The actor and critic as initialised: with the inits set, or every
        layer torch's (torch_linear_init). A sweep member's 0 or 1 picks
        between both initialisations, drawn with the same key; their
        networks differ only in their parameters' values."""

        def initialise(network_args: Any) -> tuple[Any, Any]:
            return replace(context, network_args=network_args).make_actor_critic(
                key,
                continuous=continuous,
                action_value=False,
                squash=network_args.squash,
                num_critics=1,
            )

        torch_args = with_torch_linear_layers(context.network_args)
        if not swept(self.torch_linear_init):
            chosen = torch_args if self.torch_linear_init else context.network_args
            return initialise(chosen)
        # Every array each train state holds (the parameters, their copies,
        # the optimiser's state), in the configured networks' structure: the
        # two differ only in their modules' init settings, which their apply
        # functions do not read.
        return tuple(
            jax.tree.unflatten(
                jax.tree.structure(network),
                switch(
                    self.torch_linear_init,
                    jax.tree.leaves(torch),
                    jax.tree.leaves(network),
                ),
            )
            for network, torch in zip(
                initialise(context.network_args), initialise(torch_args), strict=True
            )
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
        # The extensions get keys of their own, split off apart from PPO's,
        # so that adding or removing an extension leaves PPO's own random
        # draws (the shuffle, the entropy samples) unchanged: runs with and
        # without it differ only by what the extension does.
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
            agent_state, values, next_values, memories = compute_rollout_values(
                agent_state,
                rollout,
                agent_state_at_rollout_start,
                minibatch_scheme.length,
                num_minibatches=minibatch_scheme.num_minibatches,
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
            clips = self.clips_value_loss()
            if swept(clips) or clips:
                # The clipped value loss limits how far each value may move,
                # within one update, from its value at collection (ppo2's
                # OLDVPRED), so it needs those values.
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
        """The advantages (GAE) and value targets (advantage + value) of steps:
        the whole rollout or one minibatch, with obs, next_obs, rewards,
        terminated and truncated. Extensions with an on_target phase may then
        modify the targets, drawing on key. Returns the advantages, the
        targets, the extensions' metrics and their updated states.

        The advantages and targets enter the losses as fixed inputs: no
        gradient flows back through them."""
        # Without bootstrap_truncations a time limit ends the return: every
        # reader of the steps sees it as a termination, as under an env
        # reporting its time limits so.
        ends = {"terminated": steps["terminated"], "truncated": steps["truncated"]}
        time_limits_end = {
            "terminated": jnp.maximum(ends["terminated"], ends["truncated"]),
            "truncated": jnp.zeros_like(ends["truncated"]),
        }
        steps = {
            **steps,
            **switch(self.bootstrap_truncations, ends, time_limits_end),
        }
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
        # Else, an extension may modify the targets (value centering, a
        # reset's cost), using more of the steps than GAE does.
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
        """One gradient step of the actor and the critic on the minibatch.

        Both gradients come from one loss, the policy loss plus the value
        loss. With separate networks this is the same as each network
        minimising its own loss; a shared encoder gets the gradient of both.
        The two gradients are then clipped by one global norm, computed
        over both, before each network's optimiser applies its own."""
        # The minibatch's key: a squashed policy's entropy is sampled with it,
        # and the extensions' keys below are derived from it.
        entropy_key = minibatch["entropy_key"]
        target_metrics: dict = {}
        critic, actor = agent_state.critic_state, agent_state.actor_state
        # Kept apart from PPO's own draws, as in update.
        target_key, critic_key, actor_key = jax.random.split(
            derive_extensions_key(entropy_key), 3
        )

        if minibatch_scheme.advantages_per_minibatch:
            # brax's PPO: GAE again, on this minibatch, with the current
            # critic. This path never has memory (check_minibatch_scheme
            # refuses unroll_length with one), so the critic values each
            # observation alone, without replaying a sequence.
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
        clips = self.clips_value_loss()
        value_clip_range = clip_range if swept(clips) or clips else None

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
                clips=clips,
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
def compute_value_loss(
    value_preds: jax.Array,
    minibatch: dict,
    value_targets: jax.Array,
    vf_coef: float = 1.0,
    compute_extensions_loss: Optional[Callable] = None,
    clip_range: Optional[float] = None,
    clips: Any = True,
) -> Tuple[jax.Array, Tuple[ValueAuxiliaries, dict]]:
    """vf_coef * 0.5 * MSE(V(s), value_targets), value_preds the critic's
    values V(s) at the minibatch's observations, plus the extensions' term
    (compute_extensions_loss: (observations, value_targets) -> (term,
    metrics)). With clip_range, each squared error is the larger of its own
    and that of V(s) clipped to clip_range around the minibatch's
    collected_values, so the loss stops pulling a value once it has moved
    clip_range towards its target; a sweep member's clips at 0 keeps the
    unclipped one.

    A clip range of +inf would not do for "off": collected + (V(s) -
    collected) rounds away from V(s) in float32 (in about one value in ten
    on normal draws), so the larger error is not always V(s)'s own."""
    squared_errors = (value_preds - value_targets) ** 2
    if clip_range is not None:
        collected = minibatch["collected_values"]  # used twice in the clip below
        clipped = collected + jnp.clip(value_preds - collected, -clip_range, clip_range)
        squared_errors = switch(
            clips,
            jnp.maximum(squared_errors, (clipped - value_targets) ** 2),
            squared_errors,
        )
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
    normalize_advantage: Any,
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

    gae = switch(normalize_advantage, (gae - gae.mean()) / (gae.std() + 1e-8), gae)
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
