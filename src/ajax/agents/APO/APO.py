"""APO (Ma et al., 2021, https://arxiv.org/pdf/2106.03442): PPO for the
average-reward criterion, as its reference code, xtma/apo (on the authors'
rlpyt fork), runs it.

One update on the (n_steps, n_envs) rollout the on-policy family
collects (OnPolicyAgent); each line is a function below, or PPO's::

    rho <- (1 - alpha) rho + alpha mean r_t                        APO.update
    b <- (1 - alpha) b + alpha mean V(s_t)  (the first update sets both
         to the rollout's means)
    A_t = GAE(gamma = 1, lambda) of the differential TD error
          r_t - rho + V(s_{t+1}) - V(s_t), cut at every episode end
                                                                returns.compute_gae
    for each of n_epochs, for each minibatch of shuffled single steps:
        L = clipped surrogate - ent_coef H(pi)           compute_policy_loss
            + vf_coef 0.5 (V(s_t) - (V_targ - nu b))^2    compute_value_loss
        one step of both networks down L, its gradient clipped over both
        at once (torch's clip_grad_norm_)               APO.minibatch_step

A row that hit a time limit leaves both losses (valid_mean). What APO
shares with other agents (its options, declarations, state and metrics) is
in wiring.py; docs/algorithms/apo.md gives each default's source.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Optional, Tuple, Union

import distrax
import jax
import jax.numpy as jnp

from ajax.agents.APO.wiring import (
    TORCH_CLIP_EPS,
    APOState,
    APOWiring,
    ValueAuxiliaries,
    adjust_value_targets_by_extensions,
)
from ajax.agents.diagnostics import (
    explained_variance,
    kl_estimate_terms,
    mean_policy_std,
)
from ajax.agents.families import TrainContext
from ajax.agents.minibatch import (
    get_actions_and_log_probs,
    get_minibatches_from_batch,
    resolve_num_minibatches,
    train_on_minibatches_for_epochs,
)
from ajax.agents.policy_gradient import (
    AuxiliaryLogs,
    PolicyAuxiliaries,
    extensions_actor_term,
    extensions_critic_term,
)
from ajax.agents.PPO.PPO import clipped_surrogate
from ajax.agents.recurrent import policy_and_values_on_minibatch
from ajax.agents.returns import compute_gae
from ajax.agents.update_steps import (
    apply_gradients_clipped_together,
    compute_gradients,
    derive_extensions_key,
)
from ajax.environments.utils import check_if_environment_has_continuous_actions
from ajax.extensions.base import merge_metrics
from ajax.networks.distributions import policy_entropy, recompute_log_prob
from ajax.networks.networks import predict_value
from ajax.networks.sharing import use_critic_encoder
from ajax.networks.utils import TORCH_LINEAR
from ajax.schedule import Schedule, schedule_value_at
from ajax.state import Transition
from ajax.types import Architecture, FloatOrCallable, InitializationFunction


@dataclass(kw_only=True, eq=False, repr=False)
class APO(APOWiring):
    """APO for discrete and continuous actions. The defaults are its
    reference code's MuJoCo configuration (sources in docs/algorithms/apo.md).

    An expert feeds the CloningPretrain extension and the evaluation's
    expert-bias metric; online cloning is the ImitationLoss extension, which
    reads the expert's actions that collection stores at each row.

    Args:
        actor_learning_rate: The reference steps the whole model with one
            Adam; Adam acts per coordinate, so the two networks' Adams,
            stepped together on one gradient, are that Adam, each at its
            own rate.
        max_grad_norm: One gradient-norm clip over both networks together;
            None turns it off.
        ent_coef: The entropy bonus's weight; the Gaussian's entropy is
            summed over the action dimensions.
        vf_coef: The value loss's weight in the summed loss.
        clip_range: The ratio clip, a float or a function of the timestep.
        batch_size: With num_minibatches at 0, sets the number of
            minibatches (max(batch_size, n_steps) // min(batch_size,
            n_steps)), not their size.
        num_minibatches: Minibatches of shuffled single steps per epoch,
            when positive; n_steps * n_envs must be a multiple of it.
        alpha: The rate of the reward rate's and the value bias's moving
            averages.
        nu: The value-bias penalty's weight (compute_value_loss).
        normalize_advantage: Normalise the advantages once over the
            rollout's trained rows.
        encoder_kernel_init: The hidden layers' initialiser, torch's Linear
            default as the reference's.
        log_std_bounds: The (low, high) clip of the continuous actor's
            log-std; None, no clip.
    """

    n_envs: int = 10
    n_steps: int = 200
    actor_learning_rate: FloatOrCallable = 3e-4
    critic_learning_rate: FloatOrCallable = 3e-4
    # The output layers are not the reference's: the mean layer's
    # initialiser is in actor_critic_args, the value layer's orthogonal(1.0),
    # both biases zero.
    actor_architecture: Architecture = ("64", "tanh", "64", "tanh")
    critic_architecture: Architecture = ("64", "tanh", "64", "tanh")
    max_grad_norm: Optional[float] = 10.0
    ent_coef: float = 0.01
    vf_coef: float = 1.0
    clip_range: Schedule = 0.2
    batch_size: int = 64
    n_epochs: int = 10
    num_minibatches: int = 20
    adam_eps: float = 1e-8
    # The authors' run grid sweeps gae_lambda, alpha and nu per task; the
    # paper does not say which values won.
    gae_lambda: float = 0.95
    alpha: float = 0.1
    nu: float = 1.0
    normalize_advantage: bool = False
    encoder_kernel_init: Optional[Union[str, InitializationFunction]] = TORCH_LINEAR
    log_std_bounds: Optional[Tuple[float, float]] = None

    def init(self, key: jax.Array, context: TrainContext) -> APOState:
        """PPO's initial actor, critic and collector, on PPO's key layout,
        and the reward rate and the value bias at 0."""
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
        return APOState(
            rng=training_key,
            eval_rng=evaluation_key,
            actor_state=actor_state,
            critic_state=critic_state,
            collector_state=context.make_collector(collector_key),
            n_updates=0,
            average_reward=0.0,
            b=0.0,
        )

    def update(
        self,
        agent_state: APOState,
        rollout: Transition,
        agent_state_at_rollout_start: APOState,
        context: TrainContext,
    ) -> tuple[APOState, AuxiliaryLogs]:
        """One APO update (the module docstring); with an expert, the
        rollout's a_expert reaches the actor-loss extensions.

        The GAE is PPO's with gamma = 1 on r - rho, the discount of the
        authors' run grid. V(s') is dropped at every episode end, a time
        limit included (the reference's done, gym's, includes them), and
        the lambda-carry is cut there; a time-limited row then leaves the
        loss.
        """
        # A feedforward policy: nothing to replay from it.
        del agent_state_at_rollout_start
        critic = agent_state.critic_state
        values = predict_value(critic, critic.params, rollout.obs).squeeze(0)
        next_values = predict_value(critic, critic.params, rollout.next_obs).squeeze(0)

        average_reward = (
            1 - self.alpha
        ) * agent_state.average_reward + self.alpha * jnp.mean(rollout.reward)

        value_bias = (1 - self.alpha) * agent_state.b + self.alpha * jnp.mean(values)
        # The first update sets both to the rollout's means, as the reference
        # does: an EMA from 0 would leave rho a fraction 0.9^k too small after
        # k updates.
        first = agent_state.n_updates == 0
        average_reward = jnp.where(first, jnp.mean(rollout.reward), average_reward)
        value_bias = jnp.where(first, jnp.mean(values), value_bias)
        agent_state = agent_state.replace(average_reward=average_reward, b=value_bias)

        ends = jnp.maximum(rollout.terminated, rollout.truncated)
        # A time-out as gym's TimeLimit flags it: the limit hit, no termination.
        valid = 1.0 - rollout.truncated * (1.0 - rollout.terminated)
        gae, value_targets = compute_gae(
            rewards=rollout.reward - average_reward,
            values=values,
            next_values=next_values,
            terminateds=ends,
            truncateds=rollout.truncated,
            gamma=1.0,
            gae_lambda=self.gae_lambda,
        )

        # The update's key: it shuffles the rollout, and on_target draws on a
        # key derived from it.
        shuffle_key, agent_state = agent_state.get_keys_and_new_state()
        target_metrics: dict = {}
        if context.extensions:
            value_targets, target_metrics, extension_states = (
                adjust_value_targets_by_extensions(
                    agent_state,
                    rollout,
                    gae,
                    values,
                    average_reward,
                    value_targets,
                    derive_extensions_key(shuffle_key),
                    context,
                )
            )
            agent_state = agent_state.replace(ext_state=extension_states)

        # Normalised once over the rollout, by the trained rows' mean and
        # torch's unbiased std, floored at 1e-6.
        if self.normalize_advantage:
            n_trained = valid.sum()
            mean = (gae * valid).sum() / n_trained
            std = jnp.sqrt(((gae - mean) ** 2 * valid).sum() / (n_trained - 1))
            gae = (gae - mean) / jnp.maximum(std, 1e-6)

        actions, log_probs = get_actions_and_log_probs(rollout)
        batch = {
            "obs": rollout.obs,
            "actions": actions,
            "targets": value_targets,
            "gae": gae,
            "log_probs": log_probs,
            "valid": valid,
            "raw_obs": rollout.raw_obs,
            "raw_actions": rollout.raw_action,
            # None leaves the minibatches as they were without an expert.
            "a_expert": rollout.a_expert if self.expert is not None else None,
        }
        # APO always cuts the rollout one way: shuffled single steps, as the
        # reference does.
        num_minibatches = resolve_num_minibatches(self)
        agent_state, aux = train_on_minibatches_for_epochs(
            agent_state,
            shuffle_key,
            cut_into_minibatches=partial(
                get_minibatches_from_batch, batch, num_minibatches=num_minibatches
            ),
            gradient_step=partial(
                self.minibatch_step, value_bias=value_bias, context=context
            ),
            n_epochs=self.n_epochs,
        )
        aux = aux.replace(extensions=merge_metrics(target_metrics, aux.extensions))
        return agent_state.replace(n_updates=agent_state.n_updates + 1), aux

    def minibatch_step(
        self,
        agent_state: APOState,
        minibatch: dict,
        value_bias: jax.Array,
        context: TrainContext,
    ) -> tuple[APOState, AuxiliaryLogs]:
        """One step of both networks on the minibatch, as the reference
        takes it: one Adam over the whole model down the clipped surrogate
        plus vf_coef times the value loss minus ent_coef times the entropy,
        its gradient clipped to global norm max_grad_norm over every
        parameter. Here, the two networks' Adams on that one gradient.

        The extensions' critic and actor terms join the sum, on two keys
        derived from the minibatch's entropy key.
        """
        actor_state, critic_state = agent_state.actor_state, agent_state.critic_state
        critic_key, actor_key = jax.random.split(
            derive_extensions_key(minibatch["entropy_key"])
        )
        clip_coef = schedule_value_at(
            self.clip_range, agent_state.collector_state.timestep
        )

        def compute_total_loss(params: tuple) -> Tuple[jax.Array, AuxiliaryLogs]:
            actor_params, critic_params = params
            policy, value_preds = policy_and_values_on_minibatch(
                actor_state, actor_params, critic_state, critic_params, minibatch
            )
            policy_loss, (policy_aux, pi_mean) = compute_policy_loss(
                policy,
                actions=minibatch["actions"],
                log_probs=minibatch["log_probs"],
                gae=minibatch["gae"],
                clip_coef=clip_coef,
                ent_coef=self.ent_coef,
                raw_actions=minibatch["raw_actions"],
                entropy_key=minibatch["entropy_key"],
                valid=minibatch.get("valid"),
            )
            value_loss, value_aux = compute_value_loss(
                value_preds,
                minibatch["targets"],
                self.nu,
                value_bias,
                self.vf_coef,
                minibatch.get("valid"),
            )
            critic_extra, critic_metrics = extensions_critic_term(
                context.extensions,
                agent_state,
                minibatch["obs"],
                minibatch["targets"],
                critic_params,
                critic_state,
                critic_key,
                context.total_timesteps,
            )
            actor_extra, actor_metrics = extensions_actor_term(
                context.extensions,
                agent_state,
                minibatch["obs"],
                minibatch["raw_obs"],
                pi_mean,
                actor_params,
                # An actor sharing the critic's encoder reads it from
                # critic_params, so the extensions' policy terms train it too.
                use_critic_encoder(actor_state, critic_params),
                actor_key,
                context.total_timesteps,
                # The expert's action collection stored at each row (None
                # without an expert), which the imitation terms read.
                stores_expert_actions=self.stores_expert_actions,
                a_expert=minibatch["a_expert"],
            )
            loss = policy_loss + value_loss + critic_extra + actor_extra
            metrics = merge_metrics(critic_metrics, actor_metrics)
            return loss, AuxiliaryLogs(
                policy=policy_aux, value=value_aux, extensions=metrics
            )

        (actor_grads, critic_grads), aux = compute_gradients(
            compute_total_loss, (actor_state.params, critic_state.params)
        )
        actor_state, critic_state, actor_grad_norm, critic_grad_norm = (
            apply_gradients_clipped_together(
                actor_state,
                critic_state,
                actor_grads,
                critic_grads,
                self.max_grad_norm,
                norm_eps=TORCH_CLIP_EPS,
            )
        )
        # Each network's gradient norm before the joint clip, as PPO logs them.
        aux = AuxiliaryLogs(
            policy=aux.policy.replace(grad_norm=actor_grad_norm),
            value=aux.value.replace(
                grad_norm=critic_grad_norm, average_reward=agent_state.average_reward
            ),
            extensions=aux.extensions,
        )
        return agent_state.replace(
            actor_state=actor_state, critic_state=critic_state
        ), aux


# -- APO's equations, in the order the update calls them ---------------------
def valid_mean(row_values: jax.Array, valid: Optional[jax.Array]) -> jax.Array:
    """The mean over the rows trained on, rlpyt's valid_mean; every row when
    valid is None. A minibatch with no row to train on gives 0, not rlpyt's
    0 / 0."""
    if valid is None:
        return jnp.mean(row_values)
    valid = valid.reshape(row_values.shape)
    return jnp.sum(row_values * valid) / jnp.maximum(jnp.sum(valid), 1.0)


def compute_policy_loss(
    policy: distrax.Distribution,
    actions: jax.Array,
    log_probs: jax.Array,
    gae: jax.Array,
    clip_coef: float,
    ent_coef: float,
    raw_actions: Optional[jax.Array] = None,
    entropy_key: Optional[jax.Array] = None,
    valid: Optional[jax.Array] = None,
) -> Tuple[jax.Array, Tuple[PolicyAuxiliaries, Optional[jax.Array]]]:
    """PPO's clipped surrogate with PPO's entropy bonus (APO's Gaussian's,
    exact; a squashed policy's executed action's, sampled with
    entropy_key), each averaged over the valid rows, as are the logged
    diagnostics; also returns the
    policy mean for extensions (None for a discrete policy, which has no
    mean action). policy is the actor's at the minibatch's observations
    (policy_and_values_on_minibatch)."""
    new_log_probs = recompute_log_prob(policy, actions, raw_actions)
    entropy = policy_entropy(policy, entropy_key)
    ratio = jnp.exp(new_log_probs - log_probs)
    assert ratio.shape[0] == gae.shape[0], (
        f"Mismatch between ratio shape ({ratio.shape}) and gae shape ({gae.shape})"
    )
    loss_actor, _ = clipped_surrogate(ratio, gae, clip_coef)
    total_loss = valid_mean(loss_actor, valid) - ent_coef * valid_mean(entropy, valid)
    # The diagnostics over the rows the losses train on, as the losses are.
    clipped = (jnp.abs(ratio - 1) > clip_coef).astype(jnp.float32)
    aux = PolicyAuxiliaries(
        policy_loss=total_loss,
        log_probs=valid_mean(new_log_probs, valid),
        old_log_probs=valid_mean(log_probs, valid),
        clip_fraction=valid_mean(clipped, valid),
        entropy=valid_mean(entropy, valid),
        approx_kl=valid_mean(kl_estimate_terms(new_log_probs - log_probs), valid),
        policy_std=mean_policy_std(policy),
    )
    pi_mean = None if isinstance(policy, distrax.Categorical) else policy.mean()
    return total_loss, (aux, pi_mean)


def compute_value_loss(
    value_preds: jax.Array,
    value_targets: jax.Array,
    nu: float,
    value_bias: float | jax.Array,
    vf_coef: float = 1.0,
    valid: Optional[jax.Array] = None,
) -> Tuple[jax.Array, ValueAuxiliaries]:
    """The differential value loss vf_coef 0.5 (V(s) - (target - nu b))^2,
    b the value bias, value_preds the critic's values V(s) at the
    minibatch's observations (policy_and_values_on_minibatch), the mean
    over the valid rows.

    The reference subtracts nu b from the critic's target, so with b the
    mean value each fit pulls the values back towards zero mean (the
    paper's value bias penalty); adding it would push them away and let
    |b| grow.
    """
    targets = value_targets - nu * value_bias
    loss = vf_coef * 0.5 * valid_mean((value_preds - targets) ** 2, valid)
    return loss, ValueAuxiliaries(
        critic_loss=loss,
        predictions=value_preds.mean().flatten(),
        targets=value_targets.mean().flatten(),
        explained_variance=explained_variance(value_preds, value_targets),
        value_bias=jnp.asarray(value_bias),
    )
