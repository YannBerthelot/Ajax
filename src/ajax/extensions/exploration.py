"""Exploration research features as composable Extensions.

GSDE (Raffin, Kober and Stulp, CoRL 2021) explores with noise linear in the
policy's last hidden features, its weights redrawn every sample_freq steps,
as stable-baselines3's PPO does with use_sde=True.

EDGE (Expert Decayed Guided Exploration) substitutes the expert action
for the policy action during collection, gated by a value comparison
that decays over training. EDGEExploration selects one of six gates with
gate: "fixed", "argmax" and "boltzmann" (value-gap gates) or "lcb",
"argmax_lcb" and "thompson" (quality-aware gates); the gate maths are the
functions below.

SUNRISE (Lee, Laskin, Srinivas and Abbeel, ICML 2021) acts with an upper
confidence bound over the critic ensemble: SUNRISEExploration executes the
best of a few candidate actions by the members' mean plus a multiple of
their spread. SUNRISE's weighted Bellman backup is not part of it.

PinkNoise (Eberhard, Hollenstein, Pinneri and Martius, ICLR 2023) replaces
the white noise of a Gaussian policy's training actions by pink
noise, one sequence per env and episode, so that an action persists.

The action stage (ajax.environments.action_stage) hands the gate the
step's quantities (post_warmup_action, expert_action, observations, ...)
as a dict through the obs argument, as the batch dict of the on_target and
actor_loss phases. The extension picks an action (or returns None to
defer); the stage owns the bookkeeping (is_expert_flag, the stored
action). A gate draws on the extension's own key, which the stage derives
from the collection's.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Optional, Tuple

import distrax
import jax
import jax.numpy as jnp
from flax import struct

from ajax.agents.recurrent import actor_dist, q_values
from ajax.environments.utils import get_state_action_shapes
from ajax.extensions.base import NOT_SHOWN_TO_TRAIN, Extension, ExtensionContext
from ajax.extensions.episodes import episode_ends
from ajax.networks.distributions import Squash, latent
from ajax.networks.networks import phi_star_critic_state, predict_value
from ajax.random_keys import derive_key, split_by_index
from ajax.schedule import progress


def score_action_pair(
    obs: jax.Array,
    policy_action: jax.Array,
    expert_action: jax.Array,
    critic_state,
    critic_params,
) -> Tuple[jax.Array, jax.Array]:
    """The critic ensemble's Q(s, a_expert) and Q(s, a_policy) at
    critic_params (the live critic's, phi*, or the target's), obs the
    critic's input."""

    def q(action: jax.Array) -> jax.Array:
        x = jnp.concatenate([obs, action], axis=-1)
        return predict_value(
            critic_state=critic_state, critic_params=critic_params, x=x
        )

    return q(expert_action), q(policy_action)


def lcb_beta(
    step: jax.Array, total_steps: int, init: float, decay_k: float
) -> jax.Array:
    """The LCB pessimism, init times (1 - t / T)^decay_k, annealed over the
    run (t / T clipped to [0, 1], T at least 1)."""
    done = jnp.clip(progress(step, total_steps), 0.0, 1.0)
    return init * jnp.power(1.0 - done, decay_k)


def lcb_score(q: jax.Array, beta: jax.Array) -> jax.Array:
    """min Q - beta (max Q - min Q) over the ensemble axis: the critics'
    disagreement as epistemic uncertainty, penalised."""
    q_min, q_max = jnp.min(q, axis=0), jnp.max(q, axis=0)
    return q_min - beta * (q_max - q_min)


def edge_compute_value_gap(
    obs: jax.Array,
    policy_action: jax.Array,
    expert_action: jax.Array,
    critic_state,
    critic_params,
) -> Tuple[jax.Array, jax.Array]:
    """Compute Q(s,pi*) - Q(s,pi).  Positive means expert is still better.

    Returns (gap, q_policy) — q_policy is reused by the Boltzmann gate.
    """
    q_e, q_p = score_action_pair(
        obs, policy_action, expert_action, critic_state, critic_params
    )
    q_policy = jnp.min(q_p, axis=0)
    return jnp.min(q_e, axis=0) - q_policy, q_policy


def edge_compute_decay(
    timestep: jax.Array,
    total_timesteps: int,
    decay_frac: float,
) -> jax.Array:
    """Linear decay: 1 -> 0 over decay_frac of training.

    decay_frac=0.0 means never decay (gate stays active for full training).
    """
    if decay_frac == 0.0:
        return jnp.ones(())
    train_frac = progress(timestep, total_timesteps)
    return jnp.maximum(1.0 - train_frac / decay_frac, 0.0)


def edge_argmax_gate(gap: jax.Array, decay: jax.Array) -> jax.Array:
    """Deterministic: use expert whenever gap > 0 and decay > 0."""
    return (gap > 0.0) & (decay > 0.0)


def edge_boltzmann_gate(
    gap: jax.Array,
    decay: jax.Array,
    rng: jax.Array,
    q_policy: jax.Array,
    tau: float,
) -> jax.Array:
    """Adaptive: p = decay * sigmoid(gap / (tau * |Q|)), drawn on rng."""
    q_scale = jax.lax.stop_gradient(jnp.abs(q_policy).mean() + 1e-6)
    p_expert = decay * jax.nn.sigmoid(gap / (tau * q_scale))
    return jax.random.uniform(rng, shape=p_expert.shape) < p_expert


def edge_fixed_gate(
    decay: jax.Array,
    rng: jax.Array,
    fixed_prob: float,
    shape: tuple[int, ...],
) -> jax.Array:
    """Fixed probability: p = decay * fixed_prob, whatever the critic's
    values (it scores no action), drawn on rng once for each entry of
    shape (one per env), as the scoring gates draw."""
    p = decay * fixed_prob
    return jax.random.uniform(rng, shape=shape) < p


def edge_lcb_scores(
    obs: jax.Array,
    policy_action: jax.Array,
    expert_action: jax.Array,
    critic_state,
    critic_params,
    beta: jax.Array,
    asymmetric: bool = False,
) -> Tuple[jax.Array, jax.Array]:
    """Each candidate's score (score_expert, score_policy): its
    lcb_score, the critics' disagreement penalising uncertain
    (OOD) candidates; the gate then compares the two.

    asymmetric scores the policy arm optimistically instead (UCB,
    max Q + beta (max Q - min Q)), so the gate hands control to the
    policy where its critic is uncertain, which is where fresh on-policy
    Bellman anchors help most; the expert arm keeps its LCB, staying
    conservative about following an unreliable expert. Symmetric LCB
    over-penalises the policy exactly where it explores beyond the
    expert's tube.
    """
    q_e, q_p = score_action_pair(
        obs, policy_action, expert_action, critic_state, critic_params
    )
    if asymmetric:
        q_min_p, q_max_p = jnp.min(q_p, axis=0), jnp.max(q_p, axis=0)
        return lcb_score(q_e, beta), q_max_p + beta * (q_max_p - q_min_p)
    return lcb_score(q_e, beta), lcb_score(q_p, beta)


def edge_lcb_argmax_gate(score_expert: jax.Array, score_policy: jax.Array) -> jax.Array:
    """Deterministic argmax gate over LCB scores.

    use_expert = score_e > score_p.

    Compared to edge_lcb_gate (softmax), this collapses the gate to
    a hard threshold while preserving the LCB scoring (mu - beta*sigma)
    so the (gating form, scoring rule) ablation can vary one axis at
    a time. EDGEExploration's gate "argmax_lcb" uses this function.
    """
    return score_expert > score_policy


def edge_lcb_gate(
    score_expert: jax.Array,
    score_policy: jax.Array,
    rng: jax.Array,
    temperature: float,
) -> jax.Array:
    """Stochastic Boltzmann gate over LCB scores, drawn on rng.

    p(use_expert) = sigmoid((score_e - score_p) / temperature).

    Hard threshold (argmax) creates a self-fulfilling expert preference:
    expert always wins → buffer all expert → critic never learns Q for
    policy actions → expert keeps winning. The stochastic version ensures
    policy occasionally gets sampled, breaking the inertia.

    Temperature → 0 recovers argmax; → ∞ recovers uniform mixing.
    """
    delta = (score_expert - score_policy) / jnp.maximum(temperature, 1e-6)
    p_expert = jax.nn.sigmoid(delta)
    return jax.random.uniform(rng, shape=p_expert.shape) < p_expert


def edge_compute_thompson_stats(
    obs: jax.Array,
    policy_action: jax.Array,
    expert_action: jax.Array,
    critic_state,
    critic_params,
) -> Tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Per-action Q mean / std across critic ensemble: (mu_e, sigma_e,
    mu_p, sigma_p)."""
    q_e, q_p = score_action_pair(
        obs, policy_action, expert_action, critic_state, critic_params
    )
    mu_e = jnp.mean(q_e, axis=0)
    sigma_e = jnp.std(q_e, axis=0)
    mu_p = jnp.mean(q_p, axis=0)
    sigma_p = jnp.std(q_p, axis=0)
    return mu_e, sigma_e, mu_p, sigma_p


def edge_thompson_gate(
    mu_e: jax.Array,
    sigma_e: jax.Array,
    mu_p: jax.Array,
    sigma_p: jax.Array,
    rng: jax.Array,
    temperature: float = 1.0,
    epsilon_floor: float = 0.0,
) -> jax.Array:
    """Thompson-sampling gate, with optional epsilon floor on policy picks,
    drawn on rng.

    Treat each candidate's Q as Gaussian(mu, (temperature * sigma)^2),
    draw one sample per side, pick whichever is larger. Equivalent to
    p(use_expert) = Phi((mu_e - mu_p) / (T * sqrt(sigma_e^2 + sigma_p^2)))
    in expectation, but stochastic per step: the gate itself injects
    exploration noise rather than deferring to a fixed rule.

    Symmetric: high uncertainty on either side widens the gate, never
    biasing it. Confident estimates dominate. With both sigmas → 0 we
    recover deterministic argmax.

    epsilon_floor: with this probability, force the policy regardless of
    the Thompson outcome. Required when the expert dominates by many
    sigmas (Phi -> 1 -> Thompson never picks the policy -> the critic
    never sees policy actions in its updates -> Q for policy actions
    stays stale -> the gate can never flip even if the policy improves).
    A higher floor hands more steps to the policy, and a brittle env may
    not survive those steps; a lower floor gives the critic fewer policy
    actions to evaluate.
    """
    key_e, key_p, key_floor = jax.random.split(rng, 3)
    scale = jnp.maximum(temperature, 1e-6)
    q_tilde_e = mu_e + scale * sigma_e * jax.random.normal(key_e, mu_e.shape)
    q_tilde_p = mu_p + scale * sigma_p * jax.random.normal(key_p, mu_p.shape)
    use_expert_thompson = q_tilde_e > q_tilde_p
    if epsilon_floor > 0.0:
        force_policy = jax.random.uniform(key_floor, mu_e.shape) < epsilon_floor
        use_expert = jnp.where(
            force_policy, jnp.zeros_like(use_expert_thompson), use_expert_thompson
        )
    else:
        use_expert = use_expert_thompson
    return use_expert


_VALID_GATES = frozenset(
    {"fixed", "argmax", "boltzmann", "lcb", "argmax_lcb", "thompson"}
)


@dataclass(frozen=True)
class EDGEExploration(Extension):
    """Expert Decayed Guided Exploration during collection.

    gate selects the substitution rule (see the module docstring). The
    other fields:

    * decay_frac: the fixed and value-gap gates fade to 0 over this fraction
      of the run; 0 keeps them on throughout.
    * tau: the Boltzmann temperature on the value gap.
    * fixed_prob: the substitution probability of the fixed gate.
    * lcb_beta_init, lcb_beta_decay_k: the LCB pessimism schedule.
    * lcb_temperature: the softmax temperature of the LCB and Thompson gates.
    * lcb_asymmetric: LCB on the expert arm, UCB on the policy arm.
    * epsilon_floor: the minimum policy-pick probability (Thompson).

    The expert is the agent's expert_policy: the gate compares the action
    collection called it for with the one the step would execute.
    Evaluations log the share of envs the expert drove on the last
    collection step (edge/live_expert_frac) and the gate's schedule:
    edge/beta for the LCB gates, edge/decay for the fixed, argmax and
    Boltzmann gates (the Thompson gate has none).
    """

    unsweepable: ClassVar[Mapping[str, str]] = {
        "fixed_prob": NOT_SHOWN_TO_TRAIN,
        "decay_frac": (
            "a Python branch reads it while the program is built (decay_frac == 0)."
        ),
        "tau": "read only with gate='boltzmann', which no sweep test covers yet.",
        "epsilon_floor": (
            "read only with gate='thompson', which no sweep test covers yet."
        ),
        "lcb_temperature": (
            "read only with gate='thompson' or an LCB gate, which no sweep test "
            "covers yet."
        ),
        **dict.fromkeys(
            ("lcb_beta_init", "lcb_beta_decay_k"),
            "read only with an LCB gate, which no sweep test covers yet.",
        ),
    }

    gate: str = "fixed"
    decay_frac: float = 0.30
    tau: float = 1.0
    fixed_prob: float = 0.5
    lcb_beta_init: float = 1.0
    lcb_beta_decay_k: float = 2.0
    lcb_temperature: float = 1.0
    lcb_asymmetric: bool = False
    epsilon_floor: float = 0.0
    name: str = "edge_exploration"
    # Its gates score an action at the critic's input beside the observation,
    # and it has no published form for discrete actions.
    requires: ClassVar[frozenset[str]] = frozenset(
        {"agent_expert", "continuous_actions"}
    )
    action_slot: ClassVar[str] = "pre_warmup"

    def uses_expert_actions_as_policy_actions(self) -> bool:
        # It executes the expert's action where the policy's goes.
        return True

    def needs(self) -> frozenset[str]:
        """The value gates compare the critic's values of the two actions;
        the LCB and Thompson gates read its ensemble."""
        needs = set(super().needs())
        if self.gate != "fixed":
            needs.add("q_critic")
        if self.gate in ("lcb", "argmax_lcb", "thompson"):
            needs.add("critic_ensemble")
        return frozenset(needs)

    def __post_init__(self):
        if self.gate not in _VALID_GATES:
            raise ValueError(
                f"EDGEExploration.gate must be one of {sorted(_VALID_GATES)}, "
                f"got {self.gate!r}."
            )

    def action(
        self,
        agent_state: Any,
        ext_state: Any,
        obs: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array:
        """Apply the configured EDGE gate to substitute the policy action.

        obs is the action stage's dict (the module docstring):
        expert_action, observations (the critics' input, its features
        included) and post_warmup_action (the action the step would
        execute). The gate draws on rng, the extension's own key.

        Side effects: writes expert_mask back into obs, which flags the
        steps the expert took (is_expert_flag).
        """
        del ext_state
        if self.gate == "fixed":
            # The fixed gate draws without a score: it reads no critic, so it
            # also runs beside one that scores no action (a V(s) network).
            decay = edge_compute_decay(
                agent_state.collector_state.timestep,
                context.total_steps,
                self.decay_frac,
            )
            # The decay is one value for the whole step: the draw takes the
            # envs' shape from the expert's actions, so each env draws apart.
            use_expert_edge = edge_fixed_gate(
                decay,
                rng,
                self.fixed_prob,
                shape=obs["expert_action"].shape[:-1] + (1,),
            )
        else:
            use_expert_edge = self.choose_by_score(agent_state, obs, rng, context)
        obs["expert_mask"] = use_expert_edge.astype(jnp.bool_)
        return jnp.where(
            use_expert_edge, obs["expert_action"], obs["post_warmup_action"]
        )

    def choose_by_score(
        self,
        agent_state: Any,
        obs: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array:
        """Where a scoring gate (every gate but the fixed one) hands the
        expert the step, drawing on rng, the extension's key. It scores
        with the frozen expert critic phi* where MCPretrain fitted one, else
        with the agent's live critic."""
        # The action the step would execute, which every critic is trained
        # on: under a residual policy, the residual through the expert.
        executed_action = obs["post_warmup_action"]
        expert_action = obs["expert_action"]
        observations = obs["observations"]
        # phi* lives on SACState alone, where MCPretrain binds: getattr is a
        # deliberate workaround until it reaches every agent's state. phi*
        # is applied without the agent's statistics.
        phi_star = getattr(agent_state, "expert_critic_params", None)
        critic_state = agent_state.critic_state
        critic_params = critic_state.params
        if phi_star is not None:
            critic_state, critic_params = phi_star_critic_state(critic_state), phi_star

        gate = self.gate

        if gate == "thompson":
            mu_e, sigma_e, mu_p, sigma_p = edge_compute_thompson_stats(
                observations,
                executed_action,
                expert_action,
                critic_state,
                critic_params,
            )
            use_expert_edge = edge_thompson_gate(
                mu_e,
                sigma_e,
                mu_p,
                sigma_p,
                rng,
                self.lcb_temperature,
                epsilon_floor=self.epsilon_floor,
            )
        elif gate in ("lcb", "argmax_lcb"):
            beta = lcb_beta(
                agent_state.collector_state.timestep,
                context.total_steps,
                self.lcb_beta_init,
                self.lcb_beta_decay_k,
            )
            score_e, score_p = edge_lcb_scores(
                observations,
                executed_action,
                expert_action,
                critic_state,
                critic_params,
                beta,
                asymmetric=self.lcb_asymmetric,
            )
            if gate == "argmax_lcb":
                use_expert_edge = edge_lcb_argmax_gate(score_e, score_p)
            else:
                use_expert_edge = edge_lcb_gate(
                    score_e, score_p, rng, self.lcb_temperature
                )
        else:
            decay = edge_compute_decay(
                agent_state.collector_state.timestep,
                context.total_steps,
                self.decay_frac,
            )
            gap, q_policy = edge_compute_value_gap(
                observations,
                executed_action,
                expert_action,
                critic_state,
                critic_params,
            )
            if gate == "argmax":
                use_expert_edge = edge_argmax_gate(gap, decay)
            else:  # "boltzmann"
                use_expert_edge = edge_boltzmann_gate(
                    gap, decay, rng, q_policy, self.tau
                )
        return use_expert_edge

    def eval_metrics(
        self,
        agent_state: Any,
        ext_state: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> dict:
        """The fraction of envs an expert drove on the last collection step,
        and the gate's schedule at the collector's timestep."""
        del ext_state, rng
        collector = agent_state.collector_state
        metrics = {"edge/live_expert_frac": collector.last_expert_frac}
        if self.gate in ("lcb", "argmax_lcb"):
            metrics["edge/beta"] = lcb_beta(
                collector.timestep,
                context.total_steps,
                self.lcb_beta_init,
                self.lcb_beta_decay_k,
            )
        elif self.gate != "thompson":
            metrics["edge/decay"] = edge_compute_decay(
                collector.timestep, context.total_steps, self.decay_frac
            )
        return metrics


def refuse_other_choosers(extension: Any, stack: Any, label: str) -> None:
    """Refuse, beside extension, what changes the action between the policy
    and the env (a residual policy, gain mode), which the actions it
    executes would skip, and another chooser in its slot, which one of the
    two would silently override."""
    for other in stack:
        if other is extension:
            continue
        phases = other.implemented_phases()
        if phases.intersection({"transform_action", "actuate"}) or (
            "action" in phases and other.action_slot == extension.action_slot
        ):
            raise ValueError(
                f"{label} executes the policy's samples, and cannot run beside"
                f" {other.name}."
            )


def upper_confidence_choice(
    candidates: jax.Array, values: jax.Array, ucb_lambda: Any
) -> jax.Array:
    """Per env, the candidate whose members' mean plus ucb_lambda times
    their standard deviation (ddof 1) is largest, the first on a tie.

    candidates: (n, n_envs, action_dim); values: each member's value of
    each, (n, members, n_envs, 1). Returns (n_envs, action_dim)."""
    scores = values.mean(axis=1) + ucb_lambda * values.std(axis=1, ddof=1)
    best = jnp.argmax(scores[..., 0], axis=0)
    return candidates[best, jnp.arange(candidates.shape[1])]


@dataclass(frozen=True)
class SUNRISEExploration(Extension):
    """SUNRISE's upper-confidence action choice during collection (Lee,
    Laskin, Srinivas and Abbeel, ICML 2021, Section 4.3): after the
    warm-up, each step samples num_candidates actions from the policy at
    each env's observation and executes the one maximising
    mean_i Q_i(s, a) + ucb_lambda std_i Q_i(s, a) over the critic ensemble,
    at its live parameters (its prior included, where it has one).

    SUNRISE draws one candidate from each member of its ensemble of
    policies; an agent here has one policy, so the candidates are its
    samples. The weighted Bellman backup is not implemented. The warm-up's
    steps, the replay's rows and evaluation (the policy's mean action) are
    as without it; the replay stores the executed candidate.

    Args:
        ucb_lambda: The spread's multiple in the score.
        num_candidates: The policy's samples scored at each step.
    """

    ucb_lambda: float = 1.0
    num_candidates: int = 10
    name: str = "sunrise_exploration"
    requires: ClassVar[frozenset[str]] = frozenset(
        {"actor", "policy_density", "q_critic", "critic_ensemble", "continuous_actions"}
    )
    # In the pre-warm-up slot, the stage keeps the warm-up's own steps.
    action_slot: ClassVar[str] = "pre_warmup"

    def __post_init__(self):
        if self.num_candidates < 1:
            raise ValueError(
                "SUNRISEExploration.num_candidates is at least 1, got"
                f" {self.num_candidates}."
            )

    def check_stack(self, stack: Any) -> None:
        refuse_other_choosers(self, stack, "SUNRISEExploration")

    def action(
        self,
        agent_state: Any,
        ext_state: Any,
        obs: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array:
        """The best of num_candidates policy samples at obs["observations"]
        (the actor's and the critics' input), drawn on rng, its own key."""
        del ext_state, context
        actor_state = agent_state.actor_state
        critic_state = agent_state.critic_state
        if (
            actor_state.hidden_state is not None
            or critic_state.hidden_state is not None
        ):
            raise ValueError("SUNRISEExploration scores feedforward networks only.")
        observations = obs["observations"]
        policy = actor_dist(actor_state, actor_state.params, observations)
        keys = split_by_index(rng, self.num_candidates)
        candidates = jax.vmap(lambda key: policy.sample(seed=key))(keys)
        values = jax.vmap(
            lambda actions: q_values(
                critic_state, critic_state.params, observations, actions
            )
        )(candidates)
        return upper_confidence_choice(candidates, values, self.ucb_lambda)


def colored_noise(key: jax.Array, exponent: Any, length: int, dims: int) -> jax.Array:
    """dims sequences of length steps, (length, dims), of Gaussian noise of
    unit variance whose power falls as 1 / f^exponent with the frequency f
    (0: white, 1: pink), drawn as Timmer and Koenig (1995) do, in
    colorednoise's powerlaw_psd_gaussian with its lowest frequency 1 /
    length, which Eberhard et al.'s pink package passes."""
    frequencies = jnp.fft.rfftfreq(length)
    frequencies = frequencies.at[0].set(1.0 / length)
    scale = frequencies ** (-exponent / 2.0)
    # The theoretical standard deviation, which the sequences are divided by.
    weights = scale[1:].at[-1].multiply((1 + length % 2) / 2.0)
    sigma = 2.0 * jnp.sqrt(jnp.sum(weights**2)) / length
    shape = (dims, frequencies.shape[0])
    real = jax.random.normal(derive_key(key, "noise_real_part"), shape) * scale
    imaginary = jax.random.normal(derive_key(key, "noise_imaginary_part"), shape)
    imaginary = imaginary * scale
    # The constant term, and for an even length the last, are real.
    if length % 2 == 0:
        imaginary = imaginary.at[:, -1].set(0.0)
        real = real.at[:, -1].multiply(jnp.sqrt(2.0))
    imaginary = imaginary.at[:, 0].set(0.0)
    real = real.at[:, 0].multiply(jnp.sqrt(2.0))
    sequences = jnp.fft.irfft(real + 1j * imaginary, n=length, axis=-1) / sigma
    return sequences.T


@struct.dataclass
class PinkNoiseState:
    """Each env's noise sequence, (n_envs, horizon, action_dim), and the
    steps of it its episode has taken."""

    noise: jax.Array
    step: jax.Array


@dataclass(frozen=True)
class PinkNoise(Extension):
    """Pink action noise (Eberhard, Hollenstein, Pinneri and Martius, ICLR
    2023): after the warm-up, a training action is mu + sigma epsilon_t,
    the policy's Gaussian at the observation, squashed by tanh where the
    policy squashes it (SAC's), its epsilon_t the next step of a colored-noise sequence (colored_noise) in
    place of fresh white noise, as the paper's ColoredNoiseDist samples
    SAC's actions. Each env draws a sequence at each episode's start, and a
    new one when an episode outlasts it; the warm-up's steps advance it.
    Evaluation keeps the policy's mean action, and the replay stores the
    executed one.

    Args:
        exponent: The noise's spectral exponent: 1 pink, 0 white, 2 red
            (Brownian).
        horizon: The steps of a sequence, the paper's episode length.
    """

    exponent: float = 1.0
    horizon: int = 1000
    name: str = "pink_noise"
    env_args: Any = None
    requires: ClassVar[frozenset[str]] = frozenset(
        {"actor", "policy_density", "continuous_actions"}
    )
    context: ClassVar[frozenset[str]] = frozenset({"env_args"})
    action_slot: ClassVar[str] = "pre_warmup"

    def check_stack(self, stack: Any) -> None:
        refuse_other_choosers(self, stack, "PinkNoise")

    def bind_to_agent(self, **agent_context: Any) -> "PinkNoise":
        """Copy the agent's env_args: one sequence per env and action."""
        env_args = agent_context.get("env_args")
        if self.env_args is not None or env_args is None:
            return self
        return replace(self, env_args=env_args)

    def fresh_noise(self, key: jax.Array) -> jax.Array:
        """A sequence per env, (n_envs, horizon, action_dim), on key."""
        if self.env_args is None:
            raise ValueError("PinkNoise acts once bound to its agent (bind_to_agent).")
        _, (dims,) = get_state_action_shapes(self.env_args.env)
        keys = split_by_index(key, self.env_args.n_envs)
        return jax.vmap(lambda k: colored_noise(k, self.exponent, self.horizon, dims))(
            keys
        )

    def init_state(self, agent_state: Any, rng: jax.Array) -> PinkNoiseState:
        del agent_state
        noise = self.fresh_noise(rng)
        return PinkNoiseState(noise, jnp.zeros(noise.shape[:1], jnp.int32))

    def action(
        self,
        agent_state: Any,
        ext_state: PinkNoiseState,
        obs: Any,
        rng: jax.Array,
        context: ExtensionContext,
    ) -> jax.Array:
        """mu + sigma epsilon, squashed by tanh where the policy squashes its
        Gaussian (SAC's; IQL's is not), epsilon each env's step of its
        sequence."""
        del rng, context
        actor_state = agent_state.actor_state
        policy = actor_dist(actor_state, actor_state.params, obs["observations"])
        gaussian = latent(policy)
        if not isinstance(gaussian, distrax.Normal):
            raise ValueError("PinkNoise drives a Gaussian policy, squashed or not.")
        envs = jnp.arange(ext_state.step.shape[0])
        epsilon = ext_state.noise[envs, ext_state.step]
        noisy = gaussian.mean() + gaussian.stddev() * epsilon
        return policy.bijector.forward(noisy) if isinstance(policy, Squash) else noisy

    def after_collect(
        self,
        agent_state: Any,
        ext_state: PinkNoiseState,
        transition: Any,
        context: ExtensionContext,
    ) -> PinkNoiseState:
        """One step further in each sequence, a fresh one where an episode
        ended or its sequence ran out."""
        del agent_state
        step = ext_state.step + 1
        renewed = episode_ends(transition) | (step >= self.horizon)
        noise = jnp.where(
            renewed[:, None, None], self.fresh_noise(context.rng), ext_state.noise
        )
        return PinkNoiseState(noise, jnp.where(renewed, 0, step))


@struct.dataclass
class GSDEState:
    """The current exploration period's noise: the key its matrices are
    drawn from, and the timestep its rollout started at."""

    key: jax.Array
    rollout_start: jax.Array


@dataclass(frozen=True)
class GSDE(Extension):
    """Generalized State-Dependent Exploration, stable-baselines3 2.9.2's
    use_sde=True with sde_sample_freq=sample_freq.

    The actor's Gaussian head becomes gSDE's (network_settings): its noise
    is latent @ W, latent its last hidden features, W a matrix
    per env with entries N(0, exp(log_std)^2), log_std a learned
    (features, actions) matrix starting at the agent's log_std_init
    (ajax.networks.distributions.StateDependentNormal). Each env
    keeps its W for sample_freq steps, counted from each rollout's
    start, and draws a new one at every rollout's start: SB3 resamples
    when the rollout's step count is a multiple of sde_sample_freq and
    before each rollout (common/on_policy_algorithm.py:189-197). A
    sample_freq of 0 or less keeps one W per rollout (SB3's default -1).
    The draws are SB3's in distribution, not its numbers.

    The policy's log-probability and entropy are those of the Gaussian
    N(mean, latent^2 @ exp(log_std)^2 + 1e-6), the deterministic
    action its mean. An episode's end draws no new W, as in SB3.
    """

    name: str = "gsde"
    sample_freq: int = -1
    env_args: Optional[Any] = None

    requires: ClassVar[frozenset[str]] = frozenset({"continuous_actions"})
    context: ClassVar[frozenset[str]] = frozenset({"env_args"})

    def bind_to_agent(self, **agent_context: Any) -> "GSDE":
        """Copy the agent's env_args: the steps of a period count its envs."""
        env_args = agent_context.get("env_args")
        if self.env_args is not None or env_args is None:
            return self
        return replace(self, env_args=env_args)

    def network_settings(self) -> dict[str, Any]:
        return {"state_dependent_noise": True}

    def init_state(self, agent_state: Any, rng: jax.Array) -> GSDEState:
        return GSDEState(key=rng, rollout_start=agent_state.collector_state.timestep)

    def post_update(
        self, agent_state: Any, ext_state: GSDEState, context: ExtensionContext
    ) -> tuple[Any, GSDEState]:
        """A new rollout starts: its noise is drawn from a new key."""
        del ext_state
        return agent_state, GSDEState(key=context.rng, rollout_start=context.step)

    def action_noise_key(
        self, ext_state: GSDEState, key: jax.Array, context: ExtensionContext
    ) -> jax.Array:
        """One key per period: every step of a period draws the same W."""
        del key
        if self.env_args is None:
            raise ValueError("GSDE acts once bound to its agent (bind_to_agent).")
        steps = (context.step - ext_state.rollout_start) // self.env_args.n_envs
        period = steps // self.sample_freq if self.sample_freq > 0 else 0
        return jax.random.fold_in(ext_state.key, period)


__all__ = [
    "GSDE",
    "EDGEExploration",
    "GSDEState",
    "PinkNoise",
    "PinkNoiseState",
    "SUNRISEExploration",
    "colored_noise",
    "upper_confidence_choice",
]
