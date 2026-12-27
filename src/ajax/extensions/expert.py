"""Expert-guidance research features as composable Extensions.

* OnlineBC              — value-weighted decaying BC loss term.
* ImitationLoss         — plain BC loss term towards the expert.
* ResidualPolicy        — execute clip(a_expert + scale·a_pi).
* ExpertGains           — the action sets the expert's gains (gain mode).
* ExpertWarmup          — the expert acts on a share of the warm-up steps.
* StorePolicyAction     — the replay stores the policy's action, not the executed one.
* JSRLCurriculum        — jump-start RL: the expert rolls in, the learner takes over.
* ExpertValueMetrics    — the critic at the expert's actions, logged.

Each extension carries only frozen config on self; the maths are the
functions below. The expert is the agent's expert_policy: OnlineBC,
ResidualPolicy and JSRLCurriculum read the expert action the agent computes.
ImitationLoss holds its own expert, and reads the actions the agent stored
when that expert is the agent's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Optional

import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.cloning import zero_output_head
from ajax.agents.update_steps import reaches_multiple
from ajax.controller import call_expert, make_run_controller
from ajax.environments.interaction import env_keys, reset, step
from ajax.environments.utils import (
    agent_action_to_env,
    agent_episode_length,
    critic_action_units,
)
from ajax.evaluate import setup_environment
from ajax.extensions.base import (
    BUILT_INTO_THE_CONTROLLER,
    NOT_SHOWN_TO_TRAIN,
    Extension,
    ExtensionContext,
)
from ajax.extensions.observe import ExpertActionInput
from ajax.networks.networks import phi_star_critic_state, predict_value
from ajax.networks.q_networks import q_network_value
from ajax.policy import evaluation_policy
from ajax.random_keys import derive_key, fold_index
from ajax.schedule import progress


def residual_action_transform(
    actions: jax.Array,
    a_expert: jax.Array,
    scale: float = 1.0,
) -> jax.Array:
    """Residual RL: executed action is clip(a_expert + scale * a_pi, -1, 1).

    The critic was trained on (s, executed_action) tuples, so the policy
    gradient must flow through Q(s, executed_action), not Q(s, a_pi).
    scale follows Johannink et al. 2019; values < 1 keep the initial
    behaviour close to the expert when the policy is randomly initialised.
    """
    return jnp.clip(a_expert + scale * actions, -1.0, 1.0)


def online_bc_weight(train_frac: jax.Array, critic_warmup_frac: float) -> jax.Array:
    """The online BC term's schedule: 1 at the start, falling linearly to 0
    at critic_warmup_frac of training."""
    return jnp.maximum(1.0 - train_frac / critic_warmup_frac, 0.0)


def compute_online_bc_loss(
    pi_mean: jax.Array,
    a_expert: jax.Array,
    critic_state,
    expert_critic_params,
    observations: jax.Array,
    train_frac: jax.Array,
    critic_warmup_frac: float,
    expert_v_min: jax.Array,
    expert_v_max: jax.Array,
    bc_coef: float,
) -> jax.Array:
    """Online decaying BC term — value-weighted, warmup-decaying.

    Decays to zero after train_frac exceeds critic_warmup_frac.
    Value-weighting ensures BC is strongest in high-value states.
    """
    bc_weight = online_bc_weight(train_frac, critic_warmup_frac)
    v_star = jax.lax.stop_gradient(
        jnp.min(
            predict_value(
                critic_state=phi_star_critic_state(critic_state),
                critic_params=expert_critic_params,
                x=jnp.concatenate([observations, a_expert], axis=-1),
            ),
            axis=0,
        )
    )
    v_weight = (
        jnp.clip(
            (v_star - expert_v_min) / (expert_v_max - expert_v_min + 1e-6),
            0.0,
            1.0,
        )
        ** 2
    )
    return (
        bc_coef
        * bc_weight
        * (
            v_weight
            * jnp.sum(
                (pi_mean - jax.lax.stop_gradient(a_expert)) ** 2,
                axis=-1,
                keepdims=True,
            )
        ).mean()
    )


def reads_stored_expert_actions(ext: Any, agent_context: dict) -> bool:
    """Whether an extension that carries an expert of its own (IBRL,
    LCBGatedBootstrap, CriticBlend, PhiRefresh) reads that expert's actions
    as collection stored them (next_a_expert): when it is the agent's
    expert_policy, whose state collection tracks along each trajectory.
    Another expert is called on the raw observations the extension is
    given, without a state (a stateful one is refused at construction,
    check_extension_experts)."""
    return ext.expert_policy is agent_context.get("expert_policy")


def extension_expert_actions(ext: Any, raw_observations: Any, stored: Any) -> jax.Array:
    """The extension's expert's actions at raw_observations (a replayed
    batch's s', or the step collection acts on): the stored ones
    (reads_stored_expert_actions) where the batch has them, else its call
    on the raw observations."""
    if ext.reads_stored_expert and stored is not None:
        return jax.lax.stop_gradient(stored)
    return jax.lax.stop_gradient(ext.expert_policy(raw_observations))


@dataclass(frozen=True)
class OnlineBC(Extension):
    """Online, value-weighted, warmup-decaying behavioural-cloning term.

    A bc_coef · w(s) · ||μ_θ(s) - a_expert||² penalty
    (compute_online_bc_loss) that decays to zero once the training
    fraction exceeds critic_warmup_frac. It reads the actor's mean
    action (pi_mean), the expert's action (a_expert, which the agent puts
    in its actor-loss batch) and the observations from the batch, and the
    frozen expert critic phi* with its value range
    (expert_critic_params, expert_v_min, expert_v_max) and the
    critic phi* is applied with from the agent's state, which
    MCPretrain fits (refused without it). The expert's action is
    the agent's expert_policy's, so an agent without one refuses it
    (requires agent_expert). Until phi* exists the term is 0.
    """

    unsweepable: ClassVar[Mapping[str, str]] = {
        "bc_coef": NOT_SHOWN_TO_TRAIN,
        "critic_warmup_frac": (
            "a Python branch reads it while the program is built (critic_warmup_frac "
            "<= 0)."
        ),
    }

    bc_coef: float = 1.0
    critic_warmup_frac: float = 0.15
    name: str = "online_bc"
    requires: ClassVar[frozenset[str]] = frozenset(
        {"agent_expert", "continuous_actions", "phi_star", "q_critic"}
    )
    batch_keys: ClassVar[Mapping[str, frozenset[str]]] = {
        "actor_loss": frozenset({"a_expert", "observations", "pi_mean"})
    }

    def uses_expert_actions_as_policy_actions(self) -> bool:
        return True

    def actor_loss(
        self,
        agent_state: Any,
        ext_state: Any,
        batch: Any,
        context: ExtensionContext,
    ) -> Any:
        del ext_state
        a_expert = batch["a_expert"]
        if agent_state.expert_critic_params is None or self.critic_warmup_frac <= 0:
            return 0.0
        train_frac = progress(context.step, context.total_steps)
        term = compute_online_bc_loss(
            batch["pi_mean"],
            a_expert,
            agent_state.critic_state,
            agent_state.expert_critic_params,
            batch["observations"],
            train_frac,
            self.critic_warmup_frac,
            agent_state.expert_v_min,
            agent_state.expert_v_max,
            self.bc_coef,
        )
        weight = online_bc_weight(train_frac, self.critic_warmup_frac)
        return term, {"online_bc/term": term, "online_bc/weight": weight}


def anneal_weight(step: jax.Array, total_steps: int, anneal_frac: float) -> jax.Array:
    """1 at the start of training, falling linearly to 0 at anneal_frac
    of total_steps, 0 after."""
    return jnp.clip(1.0 - progress(step, anneal_frac * total_steps), 0.0, 1.0)


def q_filter_weight(
    critic_state: Any,
    observations: jax.Array,
    a_expert: jax.Array,
    a_policy: jax.Array,
) -> jax.Array:
    """The Q-filter of Nair et al. 2018 (eq. 8), (batch, 1): 1 where the
    critic's ensemble minimum rates the expert's action above the policy's,
    min_k Q_k(s, a_E) > min_k Q_k(s, π(s)), else 0; held constant."""

    def q_min(a: jax.Array) -> jax.Array:
        x = jnp.concatenate([observations, a], axis=-1)
        return jnp.min(predict_value(critic_state, critic_state.params, x), axis=0)

    keep = q_min(a_expert) > q_min(a_policy)
    return jax.lax.stop_gradient(keep.astype(jnp.float32))


def td3bc_lambda(
    critic_state: Any, observations: jax.Array, pi_mean: jax.Array, alpha: float
) -> jax.Array:
    """TD3+BC's lambda = alpha / mean|Q_1(s, pi(s))|, held constant,
    with Q_1 the first critic, the one TD3's actor follows
    (sfujim/TD3_BC@8791ad7, TD3_BC.py:141-143: lmbda = alpha /
    Q.abs().mean().detach(), actor loss -lmbda * Q.mean() +
    mse_loss(pi, action))."""
    x = jnp.concatenate([observations, jax.lax.stop_gradient(pi_mean)], axis=-1)
    q1 = predict_value(critic_state, critic_state.params, x)[0]
    return jax.lax.stop_gradient(alpha / jnp.mean(jnp.abs(q1)))


def squared_action_error(
    pi_mean: jax.Array, target: jax.Array, action_scale: Optional[tuple]
) -> jax.Array:
    """The cloning error per row, the mean over action dims of
    (mu(s) - a)^2. With action_scale, the env's half-ranges, the actions
    are compared in the env's units, as TD3+BC's actor reads them."""
    diff = pi_mean - target
    if action_scale is not None:
        diff = diff * jnp.asarray(action_scale, diff.dtype)
    return jnp.mean(jnp.square(diff), axis=-1, keepdims=True)


def env_action_half_ranges(agent_context: Mapping[str, Any]) -> Optional[tuple]:
    """The env's action half-ranges, None on a [-1, 1] box or without
    env_args: what squared_action_error scales by to compare env actions."""
    env_args = agent_context.get("env_args")
    if env_args is None:
        return None
    units = critic_action_units(env_args.env, env_args.env_params)
    return None if units is None else units[1]


@dataclass(frozen=True)
class ImitationLoss(Extension):
    """Behavioural-cloning regulariser: coef · mean((μ(s) - a_E(s))²) / 4.

    Same form as the actor-side BC term of TD3+BC (Fujimoto & Gu, 2021),
    with a frozen expert's action as the target: μ(s) is the actor's mean action
    (pi.mean(), which is TD3's deterministic action), a_E(s) the
    expert's action, held constant: its call on the raw observation, or,
    when it is the agent's expert_policy, the action collection stored
    from its tracked state (which a stateful expert, a PID with its
    integral, needs). The mean runs over
    batch and action dims; the division by 4 maps the squared distance of two
    actions in [-1, 1] to [0, 1]. Unlike OnlineBC the term
    is unweighted and needs no pre-trained expert critic.

    q_filter=True counts only the rows where the critic rates the
    expert's action above the policy's (q_filter_weight, at
    μ(s)) and still divides by every row, as the paper's fixed λ2 =
    1/N_D does: the Q-filtered BC of Nair, McGrew, Andrychowicz, Zaremba
    and Abbeel (ICRA 2018, Sec. IV-C, eq. 8). Deviations: replay rows
    labelled with the expert's action, not a demonstration buffer (the
    replay's expert flags would restore it); coef on the BC term, not
    the paper's λ1 = 1e-3 on the RL term and λ2; the policy's mean
    action and the minimum over the agent's critics (TD3's actor reads its
    first, REDQ's the mean of its ensemble), not DDPG's one critic. The
    filter needs a Q critic, which the off-policy actor-critics (SAC, TD3,
    REDQ, CrossQ, TQC, ASAC, RVI-SAC, AVG and IQL) put in their actor-loss
    batch (critic_state); a state-value critic (PPO, APO) cannot rate
    an action. It refuses ResidualPolicy, whose
    critic reads the executed action. imitation/q_filter_frac logs, at
    each evaluation, the share of a replay batch the filter keeps (every
    agent but AVG, which keeps no replay).

    With anneal_frac the term is multiplied by a weight falling
    linearly from 1 to 0 at that fraction of training (anneal_weight),
    as in kickstarting (Schmitt et al., 2018, *Kickstarting Deep
    Reinforcement Learning*, arXiv:1803.03835, eqs. 2-3), whose distillation
    weight on the teacher decays so the student ends on its own RL loss.
    Deviations from kickstarting: a squared error on the mean action
    instead of the cross-entropy between the teacher's and the student's
    policies (the expert is deterministic: it gives an action, not a
    distribution); a linear schedule set by anneal_frac instead of the
    weights population-based training tunes. None keeps the weight at 1.

    target="replay" clones the replayed rows' own actions (actions,
    which the replay actor-critics, SAC, TD3, REDQ, CrossQ, TQC, ASAC,
    RVI-SAC and IQL, put in their actor-loss batch) instead of
    an expert's: logged data needs no expert, and expert_policy may be
    None. alpha makes the actor loss TD3+BC's (Fujimoto and Gu, 2021), the
    loss the TD3BC extension (ajax.extensions.offline) computes on its own;
    this earlier form stays for the code built on it:
    λ · (the agent's own) + coef · mean((μ(s) - a)²) with λ = alpha /
    mean|Q_1(s, μ(s))| (td3bc_lambda), the actions compared in
    the env's units and without the division by 4: the term adds (λ - 1) times
    the agent's own loss (agent_loss in its actor batch), already
    counted. On TD3, whose own loss is -mean Q_1, that is the paper's
    -λ mean Q + mean((π(s) - a)²); anneal_frac and the filter act
    on the cloning part only. With both, on TD3, a transition
    dataset trained offline (train_offline) and
    normalize_observations=True (the dataset's statistics, sqrt(var +
    1e-8) in place of the reference's std + 1e-3), it is TD3+BC.

    The agents it runs on, with continuous actions (the off-policy
    actor-critics, APO, DAgger, PPO, APG and UDRL), put pi_mean and
    raw_observations in their actor-loss batch, and those storing their
    expert's actions (stores_expert_actions) the stored a_expert,
    which the term reads when its expert is the agent's. An agent whose
    batch has no pi_mean (a discrete-action policy) raises at trace
    time.
    """

    expert_policy: Optional[Callable]
    coef: float = 1.0
    q_filter: bool = False
    anneal_frac: Optional[float] = None
    target: str = "expert"
    alpha: Optional[float] = None
    # Agent context, bound by bind_to_agent.
    reads_stored_expert: bool = False
    buffer: Any = None  # the Q-filter's logged share samples it
    action_scale: Optional[tuple] = None  # with alpha: the env's half-ranges
    name: str = "imitation_loss"
    requires: ClassVar[frozenset[str]] = frozenset({"continuous_actions"})
    batch_keys: ClassVar[Mapping[str, frozenset[str]]] = {
        "actor_loss": frozenset({"observations", "pi_mean"})
    }
    expert_fields: ClassVar[frozenset[str]] = frozenset({"expert_policy"})
    reads_agent_expert_actions: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.anneal_frac is not None and not 0.0 < self.anneal_frac <= 1.0:
            raise ValueError(
                "ImitationLoss's anneal_frac is the fraction of training at"
                f" which its weight reaches 0, in (0, 1]; got {self.anneal_frac}."
            )
        if self.target not in ("expert", "replay"):
            raise ValueError(
                f"ImitationLoss's target is 'expert' or 'replay', got {self.target!r}."
            )
        if self.target == "expert" and self.expert_policy is None:
            raise ValueError(
                "ImitationLoss clones its expert_policy: give it one, or"
                " target='replay' to clone the replayed actions."
            )
        if self.alpha is not None and self.alpha <= 0:
            raise ValueError(f"ImitationLoss's alpha is positive, got {self.alpha}.")

    def experts(self) -> tuple:
        return () if self.expert_policy is None else (self.expert_policy,)

    def uses_expert_actions_as_policy_actions(self) -> bool:
        # The replayed target clones the stored actions, the policy's own.
        return self.target == "expert"

    def needs(self) -> frozenset[str]:
        """The filter and alpha also read the Q critic; the replayed
        target needs a replay."""
        q = {"q_critic"} if self.q_filter or self.alpha is not None else set()
        replay = {"replay"} if self.target == "replay" else set()
        return super().needs().union(q, replay)

    def reads(self) -> Mapping[str, frozenset[str]]:
        """The filter and alpha also read the critic from the actor-loss
        batch, the replayed target its rows' actions."""
        keys = self.batch_keys["actor_loss"]
        if self.q_filter or self.alpha is not None:
            keys = keys.union({"critic_state"})
        if self.alpha is not None:
            keys = keys.union({"agent_loss"})
        if self.target == "replay":
            keys = keys.union({"actions"})
        return {"actor_loss": keys}

    def bind_to_agent(self, **agent_context: Any) -> "ImitationLoss":
        """Read the expert's stored actions when it is the agent's; with
        alpha, the env's action half-ranges (TD3+BC compares env actions);
        with the filter, bind the agent's replay buffer (its logged share
        samples it) and SAC's observation augmentation."""
        expert = self.target == "expert"
        stored = expert and reads_stored_expert_actions(self, agent_context)
        bound = dataclasses.replace(self, reads_stored_expert=stored)
        if self.alpha is not None and agent_context.get("env_args") is not None:
            scale = env_action_half_ranges(agent_context)
            bound = dataclasses.replace(bound, action_scale=scale)
        if not self.q_filter:
            return bound
        exts = agent_context.get("extensions", ())
        if any("transform_action" in e.implemented_phases() for e in exts):
            raise ValueError(
                "ImitationLoss(q_filter=True) reads the critic at the policy's"
                " mean action; ResidualPolicy's critic reads the executed one."
            )
        return dataclasses.replace(
            bound, buffer=agent_context.get("buffer", self.buffer)
        )

    def actor_loss(
        self,
        agent_state: Any,
        ext_state: Any,
        batch: Any,
        context: ExtensionContext,
    ) -> Any:
        del agent_state, ext_state
        pi_mean = batch.get("pi_mean")
        if pi_mean is None:
            raise ValueError(
                "ImitationLoss pulls the actor's mean action ('pi_mean') towards"
                " the expert's, and this actor-loss batch has none: a discrete"
                " policy has no mean action (the term has no cross-entropy form"
                " yet)."
            )
        obs = batch.get("raw_observations")
        if obs is None:
            obs = batch["observations"]
        if self.target == "replay":
            a_expert = jax.lax.stop_gradient(batch["actions"])
        else:
            a_expert = extension_expert_actions(self, obs, batch.get("a_expert"))
        scale = None if self.alpha is None else self.action_scale
        sq = squared_action_error(pi_mean, a_expert, scale)
        mse = jnp.mean(sq)  # before the filter and the schedule
        if self.q_filter:
            if "critic_state" not in batch:
                raise ValueError(
                    "ImitationLoss(q_filter=True) needs the agent's Q-critic"
                    " ('critic_state') in the actor-loss batch, and this one"
                    " has none."
                )
            sq = sq * q_filter_weight(
                batch["critic_state"],
                batch["observations"],
                a_expert,
                jax.lax.stop_gradient(pi_mean),
            )
        if self.anneal_frac is not None:
            sq = sq * anneal_weight(context.step, context.total_steps, self.anneal_frac)
        if self.alpha is None:
            term = self.coef * jnp.mean(sq) / 4.0
        else:
            lam = td3bc_lambda(
                batch["critic_state"], batch["observations"], pi_mean, self.alpha
            )
            term = (lam - 1.0) * batch["agent_loss"] + self.coef * jnp.mean(sq)
        return term, {"imitation/term": term, "imitation/mse": mse}

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        """imitation/q_filter_frac, the share of a replay batch the
        Q-filter keeps (an agent with a replay, which it binds)."""
        from ajax.buffers.utils import get_batch_from_buffer
        from ajax.environments.interaction import get_pi

        del ext_state, context
        if self.buffer is None:
            return {}
        batch = get_batch_from_buffer(
            self.buffer, agent_state.collector_state.buffer_state, rng
        )
        obs = batch.obs  # with the agent's observation features
        actor = agent_state.actor_state  # get_pi applies its observation norm
        pi_mean = get_pi(actor, actor.params, obs)[0].mean()
        a_expert = (
            batch.action
            if self.target == "replay"
            else extension_expert_actions(self, batch.raw_obs, batch.a_expert)
        )
        keep = q_filter_weight(agent_state.critic_state, obs, a_expert, pi_mean)
        return {"imitation/q_filter_frac": keep.mean()}


@dataclass(frozen=True)
class ResidualPolicy(Extension):
    """Residual RL (Johannink et al. 2019; Silver et al. 2018).

    The executed action is clip(a_expert + scale·a_pi, -1, 1), from the
    agent's tracked expert, at every step: the warm-up draws uniform
    residuals, not uniform executed actions. The replay stores the executed
    action, the critics score it (the TD-target bootstrap at
    next_a_expert and the actor's policy gradient flow through the same
    transform, ajax.controller.executed_actions), and evaluation
    acts through it. Its presence alone turns residual RL on, with the
    agent's expert policy.

    zero_start puts the actor's output head at 0, so that the policy
    starts as the expert: its mean residual is 0 at every observation. It is
    Silver et al.'s (Sec. IV-A), not Johannink et al.'s.

    critic_reads_residual is both papers' critic: the replay stores the
    residual and the critics read it (Johannink et al.'s Algorithm 1 stores
    u_t; Silver et al.'s residual MDP holds the expert in its
    transitions). The default, the critics scoring the executed action, is
    neither's. It needs a Q critic, and refuses what puts an expert's action
    where a residual goes (uses_expert_actions_as_policy_actions, rows seeded
    in the replay).
    """

    unsweepable: ClassVar[Mapping[str, str]] = {
        "scale": (
            "construction builds it into the agent's actions, which no member rebuilds."
        ),
    }

    scale: float = 1.0
    zero_start: bool = False
    critic_reads_residual: bool = False
    name: str = "residual_policy"
    # Its base is the agent's expert, which an agent learning from that
    # expert's labels alone (DAgger) would learn to cancel, and which an
    # imagined latent state cannot be handed (obs_networks).
    requires: ClassVar[frozenset[str]] = frozenset(
        {"agent_expert", "obs_networks", "reward_learning"}
    )

    def implemented_phases(self) -> frozenset[str]:
        """Its pretraining only with a zero start."""
        phases = super().implemented_phases()
        return phases if self.zero_start else phases.difference({"pretrain"})

    def needs(self) -> frozenset[str]:
        needs = super().needs()
        return needs.union({"q_critic"}) if self.critic_reads_residual else needs

    def check_stack(self, stack: Any) -> None:
        if not self.critic_reads_residual:
            return
        mixing = [
            extension.name
            for extension in stack
            if extension.uses_expert_actions_as_policy_actions()
            or "seeded_replay" in extension.provides
        ]
        if mixing:
            raise ValueError(
                f"ResidualPolicy(critic_reads_residual=True) cannot run with"
                f" {mixing}: each puts an expert's action where the critics read"
                " a residual, and the two are not the same space."
            )

    def pretrain(
        self, agent_state: Any, ext_state: Any, context: ExtensionContext
    ) -> tuple[Any, Any]:
        del context
        if not self.zero_start:
            return agent_state, ext_state
        actor = agent_state.actor_state.replace(
            params=zero_output_head(agent_state.actor_state.params)
        )
        if actor.target_params is not None:  # TD3's target actor starts equal
            actor = actor.replace(target_params=zero_output_head(actor.target_params))
        return agent_state.replace(actor_state=actor), ext_state

    def transform_action(self, actions: jax.Array, inputs: Any) -> jax.Array:
        """clip(a_expert + scale·a_pi, -1, 1) — the residual mix."""
        return residual_action_transform(
            actions, inputs.expert_action, scale=self.scale
        )

    def policy_action_for_expert(self, policy_actions: jax.Array) -> jax.Array:
        # A residual of 0 executes clip(a_expert), the expert's own action.
        return jnp.zeros_like(policy_actions)


@dataclass(frozen=True)
class ExpertGains(Extension):
    """Gain mode: the policy's action sets the agent's expert's learnable
    gains, anchor_gains times max_factor^a per gain, and the expert acts with
    them (its step_with_gains, which advances its state). The replay and
    the critics hold the policy's action, the gains: the agent acts in a space
    as wide as the expert's learnable gains, and the warm-up draws uniform
    gains. The expert needs learnable_fields and anchor_gains
    (register_learnable_gains, or a GainScheduledLaw, whose gains are
    multipliers).
    """

    unsweepable: ClassVar[Mapping[str, str]] = {
        "max_factor": BUILT_INTO_THE_CONTROLLER,
    }

    max_factor: float = 10.0
    name: str = "expert_gains"
    requires: ClassVar[frozenset[str]] = frozenset(
        {"agent_expert", "obs_networks", "reward_learning"}
    )

    def __post_init__(self) -> None:
        # The gains span anchor / max_factor to anchor * max_factor: a factor
        # of 1 fixes them, and one below 1 flips the action's sign.
        if not self.max_factor > 1.0:
            raise ValueError(
                f"ExpertGains' max_factor is above 1, got {self.max_factor}."
            )

    def policy_action_dim(self, env_args: Any, expert: Any) -> int:
        if not (hasattr(expert, "learnable_fields") and hasattr(expert, "init_state")):
            raise ValueError(
                "ExpertGains needs a stateful expert with learnable_fields"
                " (registered via register_learnable_gains)."
            )
        if any(isinstance(e, ExpertActionInput) for e in env_args.observers):
            raise ValueError(
                "Gain mode cannot take the expert's action as an observation"
                " feature (ExpertActionInput): the actor's output sets the"
                " gains the expert acts with, so the expert's action does not"
                " exist before the actor reads its observation."
            )
        return len(expert.learnable_fields)

    def actuate(self, actions: jax.Array, inputs: Any) -> tuple[jax.Array, Any]:
        expert = inputs.expert
        gains = expert.anchor_gains * jnp.exp(jnp.log(self.max_factor) * actions)
        return expert.step_with_gains(inputs.expert_state, inputs.raw_obs, gains)

    def policy_action_for_expert(self, policy_actions: jax.Array) -> jax.Array:
        # An action of 0 sets the anchor gains: the expert's own behaviour.
        return jnp.zeros_like(policy_actions)


@dataclass(frozen=True)
class ExpertWarmup(Extension):
    """During the warm-up, the agent's expert acts on a share fraction of the
    steps and uniform random actions on the others (SAC's former
    expert_fraction). One draw decides each step for every env, as SAC drew
    it. It acts in the controller only: no state and no key in the learner.
    The replay flags the steps the expert took, where it keeps is_expert."""

    unsweepable: ClassVar[Mapping[str, str]] = {
        "fraction": BUILT_INTO_THE_CONTROLLER,
    }

    fraction: float
    name: str = "expert_warmup"
    requires: ClassVar[frozenset[str]] = frozenset({"agent_expert"})

    def __post_init__(self) -> None:
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(
                f"ExpertWarmup's fraction is a share in [0, 1], got {self.fraction}."
            )

    def choose_warmup_action(
        self, uniform_actions: jax.Array, inputs: Any
    ) -> tuple[jax.Array, jax.Array]:
        # A key of its own, derived by name: a small index would be one of
        # the counters the uniform actions' draw on that key uses.
        decision_key = derive_key(inputs.key, "warmup_decision")
        expert_took = jax.random.uniform(decision_key) < self.fraction
        actions = jnp.where(expert_took, inputs.expert_action, uniform_actions)
        return actions, expert_took


@dataclass(frozen=True)
class StorePolicyAction(Extension):
    """An off-policy correctness ablation (SAC's former store_policy_action):
    the replay stores the action the policy chose, not the one executed, so
    the rows an expert, a warm-up or a residual acted in no longer hold the
    action that produced their reward and next observation. It acts in the
    controller only: no state and no key in the learner. An agent learning
    from an expert's labels alone (DAgger) learns from no stored action:
    there is nothing to ablate (reward_learning)."""

    name: str = "store_policy_action"
    requires: ClassVar[frozenset[str]] = frozenset({"reward_learning"})

    def choose_replay_action(
        self, executed_actions: jax.Array, policy_actions: jax.Array
    ) -> jax.Array:
        del executed_actions
        return policy_actions


@struct.dataclass
class JSRLState:
    """JSRLCurriculum's state: the run's root of JSRL-Random's per-episode
    draws, the curriculum's stage, the best moving average of its evaluations,
    the latest evaluations, newest first, and how many it has run."""

    key: jax.Array
    stage: jax.Array
    best: jax.Array
    recent: jax.Array
    evaluations: jax.Array


def next_stage(
    state: JSRLState,
    value: jax.Array,
    n_stages: int,
    tolerance: float,
    threshold: Optional[float] = None,
) -> JSRLState:
    """state after an evaluation of the combined policy reading value. The
    next stage comes where the moving average of the latest evaluations clears
    threshold or, without one, the paper's rule (Uchendu et al. 2023, A.4):
    it is within tolerance, a share of its size, of the best previous moving
    average. The first evaluation has no best to fall short of."""
    recent = jnp.roll(state.recent, 1).at[0].set(value)
    evaluations = state.evaluations + 1
    window = jnp.minimum(evaluations, recent.shape[0])
    average = jnp.sum(recent[:, None] * (jnp.arange(recent.shape[0]) < window)[:, None])
    average = average / window
    best = state.best
    # 0 * inf is NaN: a tolerance of 0 before the first evaluation.
    allowance = tolerance * jnp.abs(jnp.where(jnp.isfinite(best), best, 0.0))
    target = best - allowance if threshold is None else threshold
    stage = state.stage + (average >= target).astype(state.stage.dtype)
    return JSRLState(
        state.key,
        jnp.minimum(stage, n_stages),
        jnp.maximum(best, average),
        recent,
        evaluations,
    )


def combined_policy_return(
    env_args: Any,
    expert: Any,
    agent_state: Any,
    guide_steps: jax.Array,
    n_episodes: int,
    key: jax.Array,
) -> jax.Array:
    """The mean return in the env's units of the combined policy over
    n_episodes: the expert acts each episode's first guide_steps steps, the
    agent's deterministic policy the others, as evaluate acts it. The rollout
    has envs of its own, which it steps once per episode."""
    env, params = env_args.env, env_args.env_params
    env, mode, _ = setup_environment(
        env, params, n_episodes, None, action_repeat=env_args.action_repeat
    )
    length = agent_episode_length(env, params, env_args.action_repeat)
    parts = evaluation_policy(
        env_args, agent_state, expert, make_run_controller(env_args)
    )
    reset_key = env_keys(derive_key(key, "rollout_reset"), mode, n_episodes)
    obs, env_state = reset(reset_key, env, mode, params)
    guide_state = (
        expert.init_state(n_episodes) if hasattr(expert, "init_state") else None
    )
    running = jnp.ones(n_episodes, dtype=bool)
    zeros = jnp.zeros(n_episodes)

    def body(carry: tuple, index: jax.Array) -> tuple[tuple, None]:
        obs, env_state, policy, guide_state, running, total = carry
        step_key = fold_index(key, index)
        act_key = derive_key(step_key, "rollout_action")
        env_key = env_keys(derive_key(step_key, "rollout_env_step"), mode, n_episodes)
        starts = jnp.full(n_episodes, index == 0)
        learner, policy = parts.step(obs, policy, starts, zeros, act_key)
        guide, guide_state = call_expert(expert, guide_state, obs.astype(jnp.float32))
        guide = agent_action_to_env(guide, env, params).reshape(learner.shape)
        action = jnp.where(index < guide_steps, guide, learner)
        obs, env_state, reward, terminated, truncated, _ = step(
            env_key, env_state, action, env, mode, params
        )
        total = total + jnp.where(running, reward, 0.0)
        running = running & ~((terminated > 0) | (truncated > 0))
        return (obs, env_state, policy, guide_state, running, total), None

    carry = (obs, env_state, parts.initial(n_episodes), guide_state, running, zeros)
    final, _ = jax.lax.scan(body, carry, jnp.arange(length))
    return final[5].mean()


@dataclass(frozen=True)
class JSRLCurriculum(Extension):
    """Jump-start RL (Uchendu et al. 2023, arXiv 2204.02372).

    The agent's expert (the guide) acts each episode's first h steps, the
    learner the others, and the guide's share falls as the learner takes
    over. h runs through H, H - H / n_stages, ..., 0. schedule chooses it:

    * "performance", the paper's JSRL-Curriculum (its Algorithm 1): h
      moves on when an evaluation of the combined policy passes
      (next_stage, combined_policy_return). Its defaults are
      the paper's for D4RL: an evaluation every 10,000 steps, a moving average
      of 5 (A.4), n_stages 10 and tolerance 5% (Table 11). Evaluations run on
      envs of their own, eval_episodes episodes each, and they are steps on
      the plant: ajax.ledger charges them to the run's budget. So
      eval_episodes defaults to 1, Ajax's own value and not the paper's, which
      leaves the moving average to steady the gate: at the defaults a run of
      1M steps spends 2% of them on evaluations on 200-step episodes and 14%
      on 1,600-step ones. The paper leaves open whether the average restarts
      at a new stage; here it runs on.
    * "random", the paper's JSRL-Random: h drawn uniformly from that
      sequence at each episode's start, without a curriculum.
    * "time", Ajax's own and not the paper's: h falls linearly from H to 0
      at decay_frac (default 0.5) of training, whatever the performance.

    episode_length is H, in agent steps: None reads the task's, the paper's
    H_1 on a task whose episodes all run to the horizon.

    The action phase owns the per-episode substitution, in the action
    stage's pre-warm-up slot (ajax.environments.action_stage). It reads
    post_warmup_action and expert_action off the stage's dict and each
    env's step_in_episode off agent_state.collector_state, which
    collect_experience counts for an extension that reads it. It writes
    expert_mask back, which flags the steps the expert took.

    Evaluations log the guide horizon (jsrl/horizon) and the share of envs
    the expert drove on the last collection step (jsrl/expert_frac), and
    with "performance" the stage (jsrl/stage) and the best moving average
    (jsrl/best).
    """

    unsweepable: ClassVar[Mapping[str, str]] = {
        "tolerance": (
            "the curriculum reads it on evaluations only, which the traced check of a"
            " sweep leaves out."
        ),
    }

    episode_length: Optional[int] = None
    decay_frac: Optional[float] = None
    schedule: str = "performance"
    n_stages: int = 10
    tolerance: float = 0.05
    threshold: Optional[float] = None
    moving_average: int = 5
    eval_every: int = 10_000
    eval_episodes: int = 1
    # Agent context, bound by bind_to_agent.
    env_args: Any = None
    expert_policy: Any = None
    name: str = "jsrl_curriculum"
    requires: ClassVar[frozenset[str]] = frozenset({"agent_expert"})
    action_slot: ClassVar[str] = "pre_warmup"
    reads_step_in_episode: ClassVar[bool] = True

    def __post_init__(self) -> None:
        if self.schedule not in ("performance", "random", "time"):
            raise ValueError(
                "JSRLCurriculum's schedule is 'performance', 'random' or 'time',"
                f" got {self.schedule!r}."
            )
        if self.decay_frac is not None and self.schedule != "time":
            raise ValueError(
                "JSRLCurriculum's decay_frac sets the 'time' schedule: pass"
                f" schedule='time', or drop it from {self.schedule!r}."
            )
        if self.n_stages < 1:
            raise ValueError(
                f"JSRLCurriculum takes n_stages >= 1, got {self.n_stages}."
            )
        # The performance gate divides by these counts.
        for name in ("moving_average", "eval_every", "eval_episodes"):
            if getattr(self, name) < 1:
                raise ValueError(
                    f"JSRLCurriculum takes {name} >= 1, got {getattr(self, name)}."
                )

    def uses_expert_actions_as_policy_actions(self) -> bool:
        # It executes the expert's action where the policy's goes.
        return True

    @property
    def evaluates(self) -> bool:
        """Whether the schedule evaluates on the plant during the run."""
        return self.schedule == "performance"

    def evaluation_due(self, step: Any, n_envs: int) -> Any:
        """Whether an update at step evaluates: the first of each eval_every
        steps, steps moving n_envs at a time."""
        return reaches_multiple(self.eval_every, step - n_envs, n_envs)

    def evaluation_steps(self, env_args: Any) -> int:
        """The env steps of one evaluation (combined_policy_return): each
        episode runs to the task's length, in the steps n_timesteps counts,
        whether or not it ends early."""
        length = agent_episode_length(
            env_args.env, env_args.env_params, env_args.action_repeat
        )
        return self.eval_episodes * length

    def bind_to_agent(self, **agent_context: Any) -> "JSRLCurriculum":
        """Read H off the task and keep the expert and the env that
        "performance" evaluates. Raises ValueError on an agent that does
        not give them."""
        env_args = agent_context.get("env_args")
        length = self.episode_length
        if env_args is not None and length is None:
            length = agent_episode_length(
                env_args.env, env_args.env_params, env_args.action_repeat
            )
        if length is None or (self.schedule == "performance" and env_args is None):
            raise ValueError(
                "This agent does not bind its env, which JSRLCurriculum reads"
                " its horizon from and its 'performance' schedule evaluates on:"
                " give it episode_length and schedule='random' or 'time'."
            )
        return dataclasses.replace(
            self,
            episode_length=length,
            env_args=env_args,
            expert_policy=agent_context.get("expert_policy"),
        )

    def init_state(self, agent_state: Any, rng: jax.Array) -> Any:
        if self.schedule == "time":
            return super().init_state(agent_state, rng)
        return JSRLState(
            key=rng,
            stage=jnp.int32(0),
            best=jnp.float32(-jnp.inf),
            recent=jnp.zeros(self.moving_average),
            evaluations=jnp.int32(0),
        )

    def action(
        self,
        agent_state: Any,
        ext_state: Any,
        obs: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array | None:
        """Substitute the expert action while step_in_episode < h."""
        del rng
        post_warmup_action = obs["post_warmup_action"]
        expert_action = obs["expert_action"]

        guide_steps = self.guide_steps(agent_state, ext_state, context.total_steps)
        step_in_ep = agent_state.collector_state.step_in_episode
        use_expert_jsrl = step_in_ep.astype(jnp.float32) < guide_steps
        use_expert_jsrl = use_expert_jsrl.reshape(
            (-1,) + (1,) * (post_warmup_action.ndim - 1)
        )
        # The stage flags the steps the expert took (is_expert_flag).
        obs["expert_mask"] = use_expert_jsrl
        return jnp.where(use_expert_jsrl, expert_action, post_warmup_action)

    def guide_steps(
        self, agent_state: Any, ext_state: Any, total_steps: int
    ) -> jax.Array:
        """h: one value, or JSRL-Random's one per env."""
        if self.schedule == "time":
            return self.horizon(agent_state.collector_state.timestep, total_steps)
        if self.schedule == "performance":
            return self.stage_horizon(ext_state.stage)
        return self.episode_horizons(agent_state.collector_state, ext_state.key)

    @property
    def task_horizon(self) -> int:
        """H, which bind_to_agent reads off the task."""
        assert self.episode_length is not None
        return self.episode_length

    def stage_horizon(self, stage: jax.Array) -> jax.Array:
        """H at stage 0, falling by H / n_stages a stage to 0 at n_stages."""
        return self.task_horizon * (1.0 - stage / self.n_stages)

    def episode_horizons(self, collector: Any, key: jax.Array) -> jax.Array:
        """JSRL-Random's h of each env's episode, a stage's drawn uniformly,
        on a key of its env and its episode's first tick, which holds through
        the episode: nothing to store at the episode's start."""
        steps = collector.step_in_episode
        first_ticks = collector.timestep // steps.shape[0] - steps

        def draw(env: jax.Array, first_tick: jax.Array) -> jax.Array:
            episode_key = fold_index(fold_index(key, env), first_tick)
            stage = jax.random.randint(episode_key, (), 0, self.n_stages + 1)
            return self.stage_horizon(stage)

        return jax.vmap(draw)(jnp.arange(steps.shape[0]), first_ticks)

    def horizon(self, timestep: Any, total_steps: int) -> jax.Array:
        """The "time" schedule's h: episode_length at the start, falling
        linearly to 0 at decay_frac of the run."""
        decay_frac = 0.5 if self.decay_frac is None else self.decay_frac
        curriculum_progress = jnp.clip(
            progress(timestep, total_steps) / decay_frac, 0.0, 1.0
        )
        return self.task_horizon * (1.0 - curriculum_progress)

    def post_update(
        self, agent_state: Any, ext_state: Any, context: ExtensionContext
    ) -> tuple[Any, Any]:
        """Every eval_every steps, evaluate the combined policy and move to
        the next stage where it passes."""
        if not self.evaluates:
            return agent_state, ext_state

        def evaluated() -> JSRLState:
            value = combined_policy_return(
                self.env_args,
                self.expert_policy,
                agent_state,
                self.stage_horizon(ext_state.stage),
                self.eval_episodes,
                context.rng,
            )
            return next_stage(
                ext_state, value, self.n_stages, self.tolerance, self.threshold
            )

        due = self.evaluation_due(context.step, self.env_args.n_envs)
        return agent_state, jax.lax.cond(due, evaluated, lambda: ext_state)

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        del rng
        collector = agent_state.collector_state
        guide_steps = self.guide_steps(agent_state, ext_state, context.total_steps)
        metrics = {
            "jsrl/horizon": jnp.mean(guide_steps),
            "jsrl/expert_frac": collector.last_expert_frac,
        }
        if self.schedule == "performance":
            metrics.update({"jsrl/stage": ext_state.stage, "jsrl/best": ext_state.best})
        return metrics


@dataclass(frozen=True)
class ExpertValueMetrics(Extension):
    """The critic at the expert's actions, logged at each evaluation, on a
    replay batch: value/q_expert_mean, the mean of min_k Q_k(s,
    a_E); value/q_gap, that minus the same at the batch's actions
    (above 0: the critic rates the expert above what was done); and, once
    ajax.extensions.pretrain.MCPretrain has fitted phi-star,
    value/phi_star_q_gap_ood, the mean |min_k Q_φ*(s, a_E) - min_k
    Q(s, a_E)|.

    One replay batch per evaluation pays for them, not a critic pass (two
    with phi-star) per update for three logged numbers. a_E is the
    expert's action stored at collection. A replay agent with an
    expert_policy (SAC, TD3, REDQ, CrossQ, TQC, ASAC, RVI-SAC, IQL and
    DQN) binds its replay buffer,
    its expert and whether its actions are discrete: a discrete agent's
    Q-network gives every action's value, read at the stored index
    (q_network_value), one network, no ensemble to take the minimum of.
    """

    buffer: Any = None
    expert_policy: Optional[Callable] = None
    discrete: bool = False
    name: str = "expert_value_metrics"
    requires: ClassVar[frozenset[str]] = frozenset(
        {"agent_expert", "q_critic", "replay"}
    )
    context: ClassVar[frozenset[str]] = frozenset(
        {"buffer", "env_args", "expert_policy"}
    )
    expert_fields: ClassVar[frozenset[str]] = frozenset({"expert_policy"})

    def uses_expert_actions_as_policy_actions(self) -> bool:
        return True

    def bind_to_agent(self, **agent_context: Any) -> "ExpertValueMetrics":
        if self.buffer is not None:
            return self
        buffer, expert = agent_context.get("buffer"), agent_context.get("expert_policy")
        if buffer is None or expert is None:
            raise ValueError(
                "ExpertValueMetrics reads, on a replay batch, the critic at the"
                " actions the agent stored for its expert_policy: it needs a"
                " replay agent (SAC, TD3, REDQ, CrossQ, TQC, ASAC, RVISAC, IQL or"
                " DQN) with an expert_policy."
            )
        discrete = not agent_context["env_args"].continuous
        return dataclasses.replace(
            self, buffer=buffer, expert_policy=expert, discrete=discrete
        )

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        from ajax.buffers.utils import get_batch_from_buffer

        del ext_state, context
        batch = get_batch_from_buffer(
            self.buffer, agent_state.collector_state.buffer_state, rng
        )
        obs, actions = batch.obs, batch.action
        # The expert's actions as collection stored them (from its state).
        a_expert = batch.a_expert
        if self.discrete:
            q_expert = q_network_value(agent_state, obs, a_expert)
            q_taken = q_network_value(agent_state, obs, actions)
            return {
                "value/q_expert_mean": q_expert.mean(),
                "value/q_gap": (q_expert - q_taken).mean(),
            }
        critic = agent_state.critic_state

        def q_min(params: Any, a: jax.Array, state: Any = critic) -> jax.Array:
            x = jnp.concatenate([obs, a], axis=-1)
            return jnp.min(predict_value(state, params, x), axis=0)

        q_expert = q_min(critic.params, a_expert)
        out = {
            "value/q_expert_mean": q_expert.mean(),
            "value/q_gap": (q_expert - q_min(critic.params, actions)).mean(),
        }
        phi_star = getattr(agent_state, "expert_critic_params", None)
        if phi_star is not None:
            phi = q_min(phi_star, a_expert, phi_star_critic_state(critic))
            gap = jnp.abs(phi - q_expert).mean()
            out["value/phi_star_q_gap_ood"] = gap
        return out


__all__ = [
    "ExpertGains",
    "ExpertValueMetrics",
    "ExpertWarmup",
    "ImitationLoss",
    "JSRLCurriculum",
    "JSRLState",
    "OnlineBC",
    "ResidualPolicy",
    "StorePolicyAction",
]
