"""Ensemble members held for whole episodes, beside a soft actor-critic
that stays the scored learner.

* HeldMembers — num_members member actors, each with its own temperature
  and, by default, one critic of its own with a fixed random prior and its
  own target; all learn from the agent's replay batches. At each training
  episode's start, each env runs the agent's own actor with probability
  scored_share, else a member drawn uniformly, and the drawn actor's
  sampled actions run the whole episode, as bootstrapped DQN acts
  (Osband, Blundell, Pritzel and Van Roy, NeurIPS 2016).

Member k is a SAC of one critic Q_k = f_k + beta p_k, p_k a fixed network of
the critic's architecture (Osband, Aslanides and Cassirer, NeurIPS 2018),
on the agent's batch::

    a' ~ pi_k(. | s')
    y_k = scale r + gamma (1 - d) (Qbar_k(s', a') - alpha_k log pi_k(a' | s'))
    f_k <- argmin E[(Q_k(s, a) - y_k)^2]
    pi_k <- argmin E[alpha_k log pi_k(a | s) - Q_k(s, a)]
    alpha_k <- argmin log alpha_k sg(-log pi_k(a | s) - H_target)
    Qbar_k <- tau Q_k + (1 - tau) Qbar_k

Qbar_k adds the same prior to its target network, and H_target is SAC's,
minus the action's width. Without member critics (member_critics=False),
each pi_k ascends the agent's critics' mean instead, so the members differ
only by their initialisation, temperature and samples.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any, ClassVar, Optional

import jax
import jax.numpy as jnp
from flax import struct
from flax.training.train_state import TrainState

from ajax.agents.critics import compute_q_regression_loss
from ajax.agents.recurrent import actor_dist, q_values
from ajax.agents.update_steps import gradient_step
from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.base import Extension, ExtensionContext
from ajax.extensions.episodes import (
    EpisodeRing,
    empty_ring,
    episode_ends,
    record_episodes,
    ring_metrics,
)
from ajax.extensions.exploration import refuse_other_choosers
from ajax.networks.networks import get_initialized_actor_critic
from ajax.random_keys import derive_key, split_by_index
from ajax.state import LoadedTrainState


@struct.dataclass
class MemberState:
    """The members' networks, each leaf stacked on the members' axis: their
    actors, their critics (target parameters included) and the critics'
    fixed priors (both None without member critics), their temperatures."""

    actor: LoadedTrainState
    critic: Optional[LoadedTrainState]
    prior: Optional[Any]
    temperature: TrainState


@struct.dataclass
class HeldMembersState:
    """The members; the actor of each env's episode, (n_envs,): a member's
    index, or num_members for the agent's own; the ended episodes' records
    (end_step, env, actor)."""

    members: MemberState
    acting: jax.Array
    records: EpisodeRing


@dataclass(frozen=True)
class HeldMembers(Extension):
    """num_members member actors, held for whole training episodes (the
    module docstring). The members step once with each critic step of the
    agent, on its batch, before the agent's critics; without member critics
    their actors ascend the agent's critics as that step finds them.

    After the warm-up, each env acts with its episode's actor: the agent's
    own sample (the step's action), or a sample of the member drawn at
    the episode's start. Evaluation keeps the agent's mean action, and the
    replay stores the executed one. Its training metrics are the members'
    means (held_members/critic_loss, policy_loss, alpha); each evaluation
    logs every member's temperature (held_members/member_alpha) and the
    last capacity training episodes' records, as TrainingEpisodes's
    (ajax.extensions.episodes): end_step, env and actor.

    Args:
        num_members: The member actors.
        critic_prior_scale: beta, the scale of each member critic's prior.
        scored_share: The chance an episode runs the agent's own actor.
        member_critics: Whether each member learns a critic of its own;
            False: the members' actors ascend the agent's critics' mean.
        tau: The member critics' Polyak rate.
        capacity: The episodes each evaluation logs, at least n_envs.
    """

    num_members: int = 10
    critic_prior_scale: float = 1.0
    scored_share: float = 0.5
    member_critics: bool = True
    tau: float = 0.005
    capacity: int = 256
    name: str = "held_members"
    env_args: Any = None
    network_args: Any = None
    actor_optimizer_args: Any = None
    critic_optimizer_args: Any = None
    soft_target_fn: Any = None
    temperature_loss_fn: Any = None
    requires: ClassVar[frozenset[str]] = frozenset(
        {
            "actor",
            "policy_density",
            "q_critic",
            "critic_ensemble",
            "continuous_actions",
            "entropy_temperature",
            "replay",
        }
    )
    context: ClassVar[frozenset[str]] = frozenset(
        {
            "env_args",
            "network_args",
            "actor_optimizer_args",
            "critic_optimizer_args",
            "soft_target_fn",
            "temperature_loss_fn",
        }
    )
    batch_keys: ClassVar[dict[str, frozenset[str]]] = {
        "on_target": frozenset({"actions", "dones", "reward_scale"})
    }
    action_slot: ClassVar[str] = "pre_warmup"

    def __post_init__(self) -> None:
        if self.num_members < 1:
            raise ValueError(
                f"HeldMembers.num_members is at least 1, got {self.num_members}."
            )

    def check_stack(self, stack: Any) -> None:
        """The member critics are built as the agent's but regress by the mean
        squared error of their values, so they cannot follow a critic head."""
        refuse_other_choosers(self, stack, "HeldMembers")
        heads = [e.name for e in stack if "critic_head" in e.implemented_phases()]
        if heads and self.member_critics:
            raise ValueError(
                f"HeldMembers' member critics regress by the mean squared error,"
                f" and {heads[0]} replaces that loss: set member_critics=False to"
                " score the members by the agent's critics."
            )

    def bind_to_agent(self, **agent_context: Any) -> "HeldMembers":
        """Copy the agent's configs, each member built as its networks, and
        its equations: its soft Bellman target (soft_target_fn) and its
        temperature's loss (temperature_loss_fn)."""
        if self.env_args is not None or agent_context.get("env_args") is None:
            return self
        network_args = agent_context["network_args"]
        if network_args.memory is not None or network_args.share_encoder:
            raise ValueError(
                "HeldMembers builds feedforward members with encoders of their"
                " own: the agent's networks have memory or share an encoder."
            )
        if agent_context["env_args"].n_envs > self.capacity:
            raise ValueError(
                f"HeldMembers.capacity ({self.capacity}) holds at least one"
                f" episode per env ({agent_context['env_args'].n_envs})."
            )
        return replace(self, **{name: agent_context[name] for name in self.context})

    # -- the members --------------------------------------------------------
    def build_member(self, key: jax.Array) -> tuple:
        """A member's actor and critic, as the agent's, on key, and its
        prior: the variables of a critic built on key's critic_prior branch."""
        build = partial(
            get_initialized_actor_critic,
            env_config=self.env_args,
            actor_optimizer_config=self.actor_optimizer_args,
            critic_optimizer_config=self.critic_optimizer_args,
            network_config=self.network_args,
            continuous=True,
            action_value=True,
            squash=True,
            num_critics=1,
        )
        actor, critic = build(key)
        _, prior = build(derive_key(key, "critic_prior"))
        return actor, critic, prior.params

    def init_state(self, agent_state: Any, rng: jax.Array) -> HeldMembersState:
        """The members, each on its own key, their temperatures at the
        agent's; each env's first episode's actor."""
        if self.env_args is None:
            raise ValueError("HeldMembers acts once bound to its agent.")
        actor, critic, prior = jax.vmap(self.build_member)(
            split_by_index(derive_key(rng, "member_networks"), self.num_members)
        )
        if not self.member_critics:
            critic = prior = None
        temperature = jax.tree.map(
            lambda leaf: jnp.broadcast_to(leaf, (self.num_members, *jnp.shape(leaf))),
            agent_state.alpha,
        )
        return HeldMembersState(
            members=MemberState(actor, critic, prior, temperature),
            acting=self.draw(derive_key(rng, "first_held_actor")),
            records=empty_ring(self.capacity, ("end_step", "env", "actor"), ()),
        )

    def target_entropy(self) -> float:
        _, (width,) = get_state_action_shapes(self.env_args.env)
        return -float(width)

    def member_values(
        self, critic: LoadedTrainState, prior: Any, params: Any, obs, actions
    ) -> jax.Array:
        """Q_k = f_k + beta p_k at (obs, actions), (1, batch, 1)."""
        trained = q_values(critic, params, obs, actions)
        return trained + self.critic_prior_scale * q_values(critic, prior, obs, actions)

    def step_member(
        self,
        member: MemberState,
        key: jax.Array,
        batch: dict,
        agent_state: Any,
    ) -> tuple[MemberState, dict]:
        """One member's critic, actor, temperature and target steps on
        batch, in SAC's order (the module docstring)."""
        obs = batch["observations"]
        actor = member.actor.replace(
            obs_norm_info=agent_state.actor_state.obs_norm_info
        )
        alpha = jnp.exp(member.temperature.params["log_alpha"])
        metrics = {}
        critic = member.critic
        if critic is not None:
            own = critic.replace(obs_norm_info=agent_state.critic_state.obs_norm_info)
            value = partial(self.member_values, own, member.prior)
            next_obs = batch["next_observations"]
            next_actions, next_log_probs = actor_dist(
                actor, actor.params, next_obs
            ).sample_and_log_prob(seed=derive_key(key, "member_next_action"))
            target = self.soft_target_fn(
                value(own.target_params, next_obs, next_actions)[0],
                next_log_probs.sum(-1, keepdims=True),
                batch["rewards"],
                batch["dones"],
                batch["gamma"],
                alpha,
                batch["reward_scale"],
            )
            target = jax.lax.stop_gradient(target)
            own, aux, _ = gradient_step(
                own,
                lambda params: compute_q_regression_loss(
                    value(params, obs, batch["actions"]), target
                ),
            )
            metrics["critic_loss"] = aux.critic_loss
            # Back without the agent's statistics, which the next step reads anew.
            critic = own.soft_update(self.tau).replace(
                obs_norm_info=critic.obs_norm_info
            )

            def score(actions: jax.Array) -> jax.Array:
                return value(own.params, obs, actions)[0]

        else:
            scored = agent_state.critic_state

            def score(actions: jax.Array) -> jax.Array:
                return q_values(scored, scored.params, obs, actions).mean(axis=0)

        def policy_loss(params: Any) -> tuple[jax.Array, jax.Array]:
            policy = actor_dist(actor, params, obs)
            actions, log_probs = policy.sample_and_log_prob(
                seed=derive_key(key, "member_actor_sample")
            )
            loss = (alpha * log_probs.sum(-1, keepdims=True) - score(actions)).mean()
            return loss, loss

        actor, metrics["policy_loss"], _ = gradient_step(actor, policy_loss)
        # The temperature reads a fresh sample of the stepped actor, as SAC's.
        _, log_probs = actor_dist(actor, actor.params, obs).sample_and_log_prob(
            seed=derive_key(key, "member_temperature_sample")
        )
        temperature, _, _ = gradient_step(
            member.temperature,
            lambda params: self.temperature_loss_fn(
                params, log_probs.sum(-1), jnp.asarray(self.target_entropy())
            ),
        )
        metrics["alpha"] = jnp.exp(temperature.params["log_alpha"])
        actor = actor.replace(obs_norm_info=member.actor.obs_norm_info)
        return MemberState(actor, critic, member.prior, temperature), metrics

    def on_target(
        self,
        agent_state: Any,
        ext_state: HeldMembersState,
        batch: Any,
        target: jax.Array,
        context: ExtensionContext,
    ) -> tuple[jax.Array, dict, HeldMembersState]:
        """Every member's step on the batch; the agent's target as it is."""
        missing = [k for k in ("actions", "dones", "gamma") if batch.get(k) is None]
        if missing:
            raise ValueError(
                f"HeldMembers: the agent passes no {missing} to on_target."
            )
        step = partial(self.step_member, batch=batch, agent_state=agent_state)
        keys = split_by_index(context.rng, self.num_members)
        members, metrics = jax.vmap(step)(ext_state.members, keys)
        metrics = {f"{self.name}/{k}": v.mean() for k, v in metrics.items()}
        return (
            target,
            metrics,
            HeldMembersState(members, ext_state.acting, ext_state.records),
        )

    # -- acting -------------------------------------------------------------
    def draw(self, key: jax.Array) -> jax.Array:
        """Each env's next episode's actor: num_members (the agent's own)
        with probability scored_share, else a member drawn uniformly."""
        n_envs = self.env_args.n_envs
        share = jax.random.uniform(derive_key(key, "held_actor_share"), (n_envs,))
        member_key = derive_key(key, "held_actor_member")
        member = jax.random.randint(member_key, (n_envs,), 0, self.num_members)
        scored = share < self.scored_share
        return jnp.where(scored, self.num_members, member).astype(jnp.int32)

    def action(
        self,
        agent_state: Any,
        ext_state: HeldMembersState,
        obs: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array:
        """Each env's episode actor's sample at obs["observations"]: a
        member's, drawn on rng, or the step's own action."""
        del context
        observations = obs["observations"]
        norm = agent_state.actor_state.obs_norm_info

        def sample(actor: LoadedTrainState, key: jax.Array) -> jax.Array:
            actor = actor.replace(obs_norm_info=norm)
            return actor_dist(actor, actor.params, observations).sample(seed=key)

        keys = split_by_index(rng, self.num_members)
        samples = jax.vmap(sample)(ext_state.members.actor, keys)
        candidates = jnp.concatenate([samples, obs["post_warmup_action"][None]])
        return candidates[ext_state.acting, jnp.arange(observations.shape[0])]

    def after_collect(
        self,
        agent_state: Any,
        ext_state: HeldMembersState,
        transition: Any,
        context: ExtensionContext,
    ) -> HeldMembersState:
        """A record of each episode the step ended, and its env's next
        episode's actor drawn."""
        del agent_state
        ended = episode_ends(transition)
        records = record_episodes(
            ext_state.records,
            ended,
            {
                "end_step": jnp.broadcast_to(context.step, ended.shape),
                "env": jnp.arange(ended.shape[0]),
                "actor": ext_state.acting,
            },
        )
        acting = jnp.where(ended, self.draw(context.rng), ext_state.acting)
        return HeldMembersState(ext_state.members, acting, records)

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: HeldMembersState,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        del agent_state, rng, context
        temperature = ext_state.members.temperature
        metrics = ring_metrics(ext_state.records, self.name)
        metrics[f"{self.name}/member_alpha"] = jnp.exp(temperature.params["log_alpha"])
        return metrics


__all__ = ["HeldMembers", "HeldMembersState", "MemberState"]
