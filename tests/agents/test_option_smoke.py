"""Options where they meet: every pair of an agent's options, and every src
extension stacked into an agent that folds it, runs. A row is one tiny
logged run, which must update the policy and keep every parameter finite;
what each option computes is tested where it lives. The rows come from the
code: an agent's options are the OPTIONS its signature (and env ids) take,
and a row grows while compatible, so a few rows pair every option with
every other. A switch of a signature (a default of None, a bool or a
string) in neither OPTIONS nor ELSEWHERE, or a src extension without a
builder, fails."""

import importlib
import inspect
import itertools
import pkgutil
import tempfile
from pathlib import Path
from typing import Any, Callable

import gymnax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ajax
import ajax.extensions
from ajax.agents.APG.APG import APG
from ajax.agents.APG.networks import PIDHeadConfig
from ajax.agents.DQN.DQN import DQN
from ajax.agents.PQN.PQN import PQN
from ajax.agents.TD3.TD3 import make_default_action_pipeline
from ajax.agents.UDRL.UDRL import UDRL
from ajax.buffers.dataset import TransitionDataset
from ajax.extensions import (
    adversarial,
    annealing,
    centering,
    cheq,
    classification,
    diagnostics,
    ensemble,
    episodes,
    evarest,
    expert,
    exploration,
    held_members,
    instrumentation,
    masking,
    observe,
    offline,
    porl,
    prioritised,
    representation,
    reset_cost,
    retained,
    structure,
)
from ajax.extensions import pretrain as pre
from ajax.extensions import target_mods as tm
from ajax.extensions.base import Extension
from ajax.logging.wandb_logging import LoggingConfig
from ajax.networks.memory import MemoryConfig
from ajax.networks.networks import CNNSpec
from tests.agents.test_agent_contract import CASES, Case
from tests.environments import paid_action


class Expert:
    """A gain expert (env units), called with its state or without."""

    learnable_fields, anchor_gains = ("kp",), jnp.array([1.0])

    def init_state(self, n_envs: int) -> jax.Array:
        return jnp.zeros((n_envs, 1))

    def __call__(self, *args: jax.Array) -> Any:
        state, obs = args[-2:]
        out = self.step_with_gains(state, obs, self.anchor_gains)
        return out if len(args) == 2 else out[0]

    def step_with_gains(self, state: Any, obs: jax.Array, gains: Any) -> Any:
        return jnp.clip(-gains[0] * obs[..., :1], -2.0, 2.0), state + obs[..., :1]


def stateless_expert(obs: jax.Array) -> jax.Array:
    return jnp.clip(-obs[..., :1], -2.0, 2.0)


def push_toward_lean(obs: jax.Array) -> jax.Array:
    """CartPole's expert: push toward the pole's lean, an int (n, 1) column."""
    return (obs[..., 2:3] > 0).astype(jnp.int32)


def pendulum_rows() -> TransitionDataset:
    """16 logged rows shaped as Pendulum's, two episodes cut by the time
    limit."""
    obs = np.random.default_rng(0).uniform(-1.0, 1.0, (17, 3))
    limit, still = np.arange(16) % 8 == 7, np.zeros(16, bool)
    return TransitionDataset(
        obs[:-1], np.full((16, 1), 0.1), -obs[:-1, 0], still, limit, obs[1:]
    )


def prior_data() -> Extension:
    return pre.PriorData(pendulum_rows(), offline_updates=2)


EXPERT, GRU = Expert(), MemoryConfig(kind="gru", hidden_size=8)
#: Every row's keywords an agent takes: one replay window per env, then updates.
BASE = {"learning_starts": 16, "burn_in": 2, "sequence_length": 4}
BASE.update({"policy_update_start": 8, "alpha_update_start": 8})
FLAGS = (
    "normalize_observations",
    "normalize_rewards",
    "fixed_alpha",
    "expose_recent_rollout",
    "encoder_layer_norm",
)
ENVS = ("Pendulum-v1", "fast", "CartPole-v1")
MEMORY = {"memory", "stored_state", "bptt_length"}
NEGATED = ("squash", "log_std_state_independent")
#: Each option's keywords, taken by an agent whose signature (env ids) takes them;
#: NEGATED options negate the default, the CNN fits the env.
OPTIONS: dict[str, dict] = {k: {k: True} for k in FLAGS}
OPTIONS.update({env: {"env_id": env} for env in ENVS})
OPTIONS.update(
    {
        "reward_normalization_gamma": {
            "normalize_rewards": True,
            "reward_normalization_gamma": 0.9,
        },
        "memory": {"memory": GRU},
        "stored_state": {"memory": GRU, "stored_state": True},
        "bptt_length": {"memory": GRU, "bptt_length": 8},
        "n_envs": {"n_envs": 2},
        "max_grad_norm": {"max_grad_norm": 1.0},
        "weight_decay": {"weight_decay": 1e-2},
        "unroll_length": {"unroll_length": 8},
        "normalize_advantage": {"normalize_advantage": False},
        "clip_value_loss": {"clip_value_loss": False},
        "bootstrap_truncations": {"bootstrap_truncations": False},
        "torch_linear_init": {"torch_linear_init": True},
        **{k: {k: None} for k in NEGATED},
        "expert_policy": {"expert_policy": EXPERT},
        "eval_expert_policy": {"eval_expert_policy": EXPERT},
        "action_pipeline": {"action_pipeline": None},  # TD3's, for the row's actor
        "n_gradient_steps": {"n_gradient_steps": 2},
        "train_frequency": {"train_frequency": 2},
        "n_epochs": {"n_epochs": 2},
        "actor_learning_rate_decay": {"actor_learning_rate_decay": None},
        "learning_rate_decay": {"learning_rate_decay": None},
        "cnn_image_shape": {"cnn_image_shape": None},
        "mlp": {"cnn_image_shape": None},  # the CNN's alternative
        "lr_schedule": {"lr_schedule": "warmup_cosine", "warmup_steps": 2},
        "pid": {"pid": PIDHeadConfig()},
        "actor_bias_init": {"actor_bias_init": "0.1"},
        "critic_bias_init": {"critic_bias_init": "0.1"},
        "encoder_kernel_init": {"encoder_kernel_init": "lecun_uniform"},
        "mean_kernel_init": {"mean_kernel_init": "lecun_uniform"},
        "logits_kernel_init": {"logits_kernel_init": "lecun_uniform"},
        "value_kernel_init": {"value_kernel_init": "lecun_uniform"},
        "baseline": {"baseline": False},  # REINFORCE's plain reward-to-go
        "log_std_bounds": {"log_std_bounds": (-5.0, 1.0)},  # neither PPO's nor APO's
    }
)
CNN = {"Pendulum-v1": (1, 3, 1), "fast": (1, 2, 1), "CartPole-v1": (2, 2, 1)}
#: The switches other tests run (tests/...).
ELSEWHERE = {
    "ensemble_target": "agents/SAC/test_sac_ensemble_options.py",
    "replay_on_host": "buffers/test_host_replay.py",
    "replay_final_share": "agents/test_replay_final_share.py",
    "replay_obs_decimals": "buffers/test_rounded_obs.py",
    "replay_obs_clip": "buffers/test_rounded_obs.py",
    "replay_obs_float16": "buffers/test_rounded_obs.py",
    "gradient_steps": "agents/test_gradient_steps.py",
    "gradient_steps_repeat": "agents/test_gradient_steps.py",
    "env_params": "agents/test_agent_contract.py",
    "td_target_fn": "agents/DQN/test_DQN.py",
    "td_loss_fn": "agents/PQN/test_PQN.py",
    "q_network_cls": "agents/DQN/test_DQN.py",
    "cnn_spec": "networks/test_cnn.py",
    "episode_length": "environments/test_create.py",
    "system_class": "agents/APG/test_APG.py",
    "controller_factory": "agents/APG/test_APG.py",
    "objective": "conformance/test_apg_original.py",  # both losses
    "alpha_learning_rate": "agents/CrossQ/test_CrossQ.py",
    "observation_clip": "environments/test_observation_clip.py",
    "share_encoder": "agents/test_share_encoder.py",
    "head_architecture": "agents/test_network_heads.py",
    "head_kernel_init": "agents/test_network_heads.py",
    # None resolves to the reference's, with memory or without.
    "batch_size": "agents/test_ni_recurrent_replay.py",
    "policy_delay": "agents/TD3/test_TD3.py",
    "command_layer": "agents/UDRL/test_UDRL.py",
    "command_return_max": "agents/UDRL/test_UDRL.py",
    "action_units": "agents/PPO/test_ppo_sb3_exploration.py",
}


def cartpole_legal_actions(obs: jax.Array) -> jax.Array:
    """CartPole's push left legal only while the pole leans left of 0.1 rad,
    its push right always: a mask that changes within an episode."""
    left = obs[..., 2] < 0.1
    return jnp.stack([left, jnp.ones_like(left)], axis=-1)


#: Each src extension's builder and the agents whose rows take it, in stack
#: order (cloning seeds the statistics the other pretraining reads).
EXTENSIONS: dict[str, tuple[Callable[[], Extension], str]] = {
    "CloningPretrain": (lambda: pre.CloningPretrain(EXPERT, 64, 1, 16), "SAC TD3"),
    "MCPretrain": (
        lambda: pre.MCPretrain(EXPERT, 200, 4, 20, online_light_steps=5),
        "SAC",
    ),
    "OnlineBC": (expert.OnlineBC, "SAC"),
    "ValueBox": (tm.ValueBox, "SAC"),
    "CriticBlend": (lambda: tm.CriticBlend(EXPERT), "SAC"),
    "MCVarianceCorrection": (lambda: tm.MCVarianceCorrection(1.0), "SAC"),
    "PhiRefresh": (lambda: pre.PhiRefresh(EXPERT, interval=16, steps=2), "SAC"),
    "IBRL": (lambda: tm.IBRL(EXPERT), "SAC"),
    "LCBGatedBootstrap": (lambda: tm.LCBGatedBootstrap(EXPERT), "SAC"),
    "EDGEExploration": (exploration.EDGEExploration, "SAC"),
    "SUNRISEExploration": (
        lambda: exploration.SUNRISEExploration(num_candidates=4),
        "SAC REDQ ASAC RVISAC CrossQ TQC IQL",
    ),
    "GSDE": (lambda: exploration.GSDE(sample_freq=4), "PPO"),
    "PinkNoise": (
        lambda: exploration.PinkNoise(horizon=16),
        "SAC REDQ ASAC RVISAC CrossQ TQC IQL",
    ),
    "HeldMembers": (lambda: held_members.HeldMembers(num_members=2), "SAC"),
    "TrainingEpisodes": (
        lambda: episodes.TrainingEpisodes(lags=(1, 4), horizon=16),
        "SAC TD3 REDQ ASAC RVISAC CrossQ TQC IQL",
    ),
    "JSRLCurriculum": (
        lambda: expert.JSRLCurriculum(episode_length=8, schedule="time"),
        "SAC DQN PQN UDRL",
    ),
    "ResidualPolicy": (expert.ResidualPolicy, "SAC"),
    "ExpertGains": (expert.ExpertGains, "SAC"),
    "OuterLoopReference": (lambda: structure.OuterLoopReference((0,), (0.1,)), "SAC"),
    "BumplessTracking": (lambda: structure.BumplessTracking((0,)), "SAC TD3"),
    "ExpertValueMetrics": (expert.ExpertValueMetrics, "SAC DQN"),
    "BellmanPretrain": (lambda: pre.BellmanPretrain(n_steps=4), "SAC"),
    "PriorData": (prior_data, "SAC TD3 REDQ ASAC"),
    "RetainedDemonstrations": (lambda: retained.RetainedDemonstrations(8), "SAC TD3"),
    # An eps that halving moves a priority by more than float32's rounding
    # (test_sweepable_by_default): the default 1e-6 moves none at these errors.
    "PrioritisedReplay": (lambda: prioritised.PrioritisedReplay(eps=0.01), "SAC TD3"),
    # Critics without LayerNorm: the rows' options leave the architecture.
    "RLPD": (lambda: retained.RLPD(8, critic_layer_norm=False), "SAC REDQ"),
    "CHEQ": (lambda: cheq.CHEQ(adaptation_start=0), "SAC"),
    "MEW": (lambda: annealing.MEW(history=101), "SAC AVG"),
    "EpsilonGreedyPresample": (lambda: porl.EpsilonGreedyPresample(8), "SAC TD3"),
    "ExpertPrefill": (
        lambda: pre.ExpertPrefill(n_steps=8),
        "SAC TD3 REDQ ASAC TQC CrossQ IQL DQN",
    ),
    "ExpertWarmup": (lambda: expert.ExpertWarmup(fraction=0.5), "SAC DQN"),
    "StorePolicyAction": (expert.StorePolicyAction, "TD3 TQC REDQ ASAC DQN UDRL"),
    "ImitationLoss": (lambda: expert.ImitationLoss(stateless_expert), "APO"),
    "KernelRepulsion": (ensemble.KernelRepulsion, "REDQ"),
    "BiasVorePenalty": (instrumentation.BiasVorePenalty, "AVG"),
    "EVarEst": (evarest.EVarEst, "SAC"),
    "HLGaussCritic": (
        lambda: classification.HLGaussCritic(v_min=-100.0, v_max=100.0, num_bins=21),
        "SAC TD3 REDQ",
    ),
    "CriticDiagnostics": (instrumentation.CriticDiagnostics, "PQN"),
    "BiasVoreDecomposition": (instrumentation.BiasVoreDecomposition, "PPO"),
    "ResearchDiagnostics": (diagnostics.ResearchDiagnostics, "TD3 PPO DQN"),
    "ConservativeQ": (lambda: offline.ConservativeQ(n_actions=2), "SAC"),
    "CalQL": (lambda: offline.CalQL(n_actions=2), "SAC"),
    "TargetBC": (offline.TargetBC, "TD3"),
    "TD3BC": (offline.TD3BC, "TD3"),
    "AdversarialReward": (
        lambda: adversarial.AdversarialReward(pendulum_rows()),
        "PPO",
    ),
    "ExpertActionInput": (
        observe.ExpertActionInput,
        "SAC PPO APO DQN PQN APG UDRL",
    ),
    "ExpertStateInput": (lambda: observe.ExpertStateInput.for_expert(EXPERT), "SAC"),
    "TrainingProgressInput": (observe.TrainingProgressInput, "SAC APG"),
    "PIDTermsInput": (lambda: observe.PIDTermsInput((0,), (1,)), "SAC"),
    "PreviousAction": (observe.PreviousAction, "SAC PPO DQN APG"),
    "PreviousReward": (observe.PreviousReward, "SAC PPO DQN"),
    # Last of the extensions shaping the target, as it requires.
    "ValueCentering": (centering.ValueCentering, "SAC TD3"),
    # Its rows read nothing of the episode a termination ended (check_stack).
    "ResetCost": (reset_cost.ResetCost, "DQN"),
    "ActionMask": (lambda: masking.ActionMask(cartpole_legal_actions), "PPO DQN PQN"),
    # Last too, as CloningPretrain refuses a pretraining before it.
    "RepresentationProbe": (
        lambda: representation.RepresentationProbe(tempfile.mkdtemp(), 16, n_states=8),
        "SAC PPO",
    ),
}
ACTING = {"ValueBox", "EDGEExploration", "JSRLCurriculum", "ResidualPolicy"}
ACTING.update({"EpsilonGreedyPresample", "SUNRISEExploration"})
ACTING.update({"PinkNoise", "HeldMembers"})
PHI_STAR = (
    "OnlineBC ValueBox CriticBlend MCVarianceCorrection PhiRefresh EDGEExploration"
)
NEEDS_EXPERT = (
    "IBRL",
    "LCBGatedBootstrap",
    "ExpertValueMetrics",
    "CloningPretrain",
    "ResidualPolicy",
    "JSRLCurriculum",
    "ExpertActionInput",
    "ExpertStateInput",
    "ExpertGains",
    "OuterLoopReference",
    "BumplessTracking",
    "ExpertPrefill",
    "ExpertWarmup",
    "RetainedDemonstrations",
    "RLPD",
    "CHEQ",
)
#: What an option or extension needs on in its row: phi* is MCPretrain's,
#: BellmanPretrain reads its prefilled replay.
REQUIRES = {o: {"MCPretrain"} for o in (*PHI_STAR.split(), "BellmanPretrain")}
REQUIRES.update({o: {"expert_policy"} for o in NEEDS_EXPERT})
REQUIRES.update({"MCPretrain": {"expert_policy", "ExpertPrefill"}})
# The mask is over CartPole's two discrete actions.
REQUIRES.update({"ActionMask": {"CartPole-v1"}})
# The rows' expert has memory, which CHEQ's observations must then hold.
REQUIRES.update({"CHEQ": {"expert_policy", "PIDTermsInput"}})
REQUIRES.update(
    {
        o: {"expose_recent_rollout"}
        for o in ("CriticDiagnostics", "BiasVoreDecomposition")
    }
)
EXPERTS = {"expert_policy", "eval_expert_policy"}
USES_EXPERT_ACTIONS = {"OnlineBC", "CriticBlend", "PhiRefresh", "IBRL"}
USES_EXPERT_ACTIONS.update({"LCBGatedBootstrap", "ExpertValueMetrics", "ImitationLoss"})
USES_EXPERT_ACTIONS.update({"CloningPretrain", "MCPretrain", "CHEQ"})
FEATURES_ON_OBSERVATIONS = (
    "ExpertActionInput",
    "ExpertStateInput",
    "TrainingProgressInput",
    "PIDTermsInput",
    "PreviousAction",
    "PreviousReward",
    "ActionMask",  # its mask joins the observation as columns
)
#: Options no row takes together: one of each group, and no pair across these.
ONE_OF = [{"normalize_rewards", "reward_normalization_gamma"}, MEMORY, set(ENVS)]
ONE_OF += [{"cnn_image_shape", "mlp"}]  # else the CNN takes every row
EXCLUSIVE = [
    # Recurrent agents refuse experts and extensions (recurrent.py), PPO
    # its feedforward fragments.
    (MEMORY, EXPERTS.union(EXTENSIONS, {"unroll_length"})),
    # ExpertGains is gain mode, one transform a run; the expert acts on the
    # policy's output (SAC refuses its action in the observation).
    ({"ExpertGains"}, ACTING),
    ({"ExpertGains"}, {"ExpertActionInput"}),
    # Under gain mode the policy chooses gains, and these use the expert's
    # env actions where the gains go: refused, not wired yet.
    ({"ExpertGains"}, USES_EXPERT_ACTIONS),
    # SAC's gain mode acts through the shared pipeline, which has no
    # warm-up chooser yet.
    ({"ExpertGains"}, {"ExpertWarmup"}),
    # The outer loop executes the expert, as gain mode does: the policy's
    # output is a target's change, not an action.
    ({"OuterLoopReference"}, ACTING.union({"ExpertGains", "ExpertWarmup"})),
    ({"OuterLoopReference"}, USES_EXPERT_ACTIONS),
    # ImitationLoss and TD3BC read a mean action.
    ({"CartPole-v1"}, {"ImitationLoss", "TD3BC"}),
    # The rows are Pendulum's own observations: the replay's of another env,
    # one widened by the training fraction, or one keeping the expert's next
    # action (an expert_policy) cannot take them; GAIL's discriminator reads
    # Pendulum's (s, a) only.
    (
        {"PriorData"},
        {"fast", "CartPole-v1", "TrainingProgressInput"}.union(
            {"PIDTermsInput", "PreviousAction", "PreviousReward", "CHEQ"}, EXPERTS
        ),
    ),
    # A replay keeps one ring of retained rows.
    ({"RLPD"}, {"RetainedDemonstrations"}),
    # The retained ring holds no priorities, and EVarEst's objective applies
    # no importance weights (check_stack).
    ({"PrioritisedReplay"}, {"RLPD", "RetainedDemonstrations", "EVarEst"}),
    # CHEQ's masks subtract rows from the critics' mean squared error, which
    # EVarEst replaces (check_stack).
    ({"CHEQ"}, {"EVarEst"}),
    # The stack holds one loss of the critics (ExtensionStack); the held
    # members' critics regress by the mean squared error (check_stack), and
    # MCPretrain's phi* is a plain critic read through the online network's.
    ({"HLGaussCritic"}, {"EVarEst", "CHEQ", "HeldMembers", "MCPretrain"}),
    # It applies no importance weights (PrioritisedReplay.check_stack).
    ({"HLGaussCritic"}, {"PrioritisedReplay"}),
    # The actor's mean is not what a residual executes (check_stack).
    ({"EpsilonGreedyPresample"}, {"ResidualPolicy"}),
    # SUNRISE, pink noise and the held members execute the policy's own
    # samples, each the only chooser of its slot (check_stack).
    (
        {"SUNRISEExploration", "PinkNoise", "HeldMembers"},
        {"ResidualPolicy", "EDGEExploration", "JSRLCurriculum", "IBRL"}.union(
            {"EpsilonGreedyPresample", "BumplessTracking"}
        ),
    ),
    ({"SUNRISEExploration"}, {"PinkNoise", "HeldMembers"}),
    ({"PinkNoise"}, {"HeldMembers"}),
    # Each reads a continuous action: CartPole's are discrete.
    ({"PinkNoise", "HeldMembers", "TrainingEpisodes"}, {"CartPole-v1"}),
    # Cal-QL is CQL's term with a floor: a stack holds one of them.
    ({"ConservativeQ"}, {"CalQL"}),
    ({"AdversarialReward"}, {"fast", "CartPole-v1"}),
    # gSDE's noise is a Gaussian's: CartPole's actions are discrete.
    ({"GSDE"}, {"CartPole-v1"}),
    # The probe's states come from the env alone, and it reads a network's
    # activation layers, which a CNN encoder has not.
    (
        {"RepresentationProbe"},
        set(FEATURES_ON_OBSERVATIONS).union(
            {"CHEQ", "ExpertGains", "OuterLoopReference", "cnn_image_shape"}
        ),
    ),
]
TABLE = {**CASES, "APG": Case(APG, {"horizon": 1, "pid": None}, ())}
#: The exported agents off TABLE, and the tests that run their options.
OWN_TESTS = {
    "DreamerV3": "DreamerV3",
    "TDJEPA": "TDJEPA",
    "FB": "FB",
    "TDMPC2": "TDMPC2",
    "TDMPC2MultiTask": "TDMPC2",
}


def _options(name: str) -> list[str]:
    """``name``'s options and extensions."""
    case, takes = TABLE[name], set(inspect.signature(TABLE[name].cls).parameters)
    out = [o for o, kw in OPTIONS.items() if set(kw) <= takes and o not in ENVS]
    out += [env for env in ENVS if env in case.envs]
    return out + [e for e, (_, at) in EXTENSIONS.items() if name in at.split()]


def rows(name: str) -> list[frozenset[str]]:
    """Rows covering every compatible pair of ``name``'s options."""
    options, out = _options(name), []

    def closed(row: set) -> set | None:
        """``row`` with what it requires; None if incompatible."""
        while True:
            need = set().union(*(REQUIRES.get(o, set()) for o in row)).difference(row)
            if not need:
                break
            row = row.union(need)
        clash = any(row.intersection(a) and row.intersection(b) for a, b in EXCLUSIVE)
        clash |= any(len(row.intersection(group)) > 1 for group in ONE_OF)
        return None if clash or not row <= set(options) else row

    pairs = {frozenset(p) for p in itertools.combinations(options, 2) if closed(set(p))}
    while pairs:
        row = closed(set(min(pairs, key=sorted)))
        assert row is not None  # every pair left is compatible
        for option in sorted(options, key=lambda o: -sum(o in p for p in pairs)):
            row = closed(row.union({option})) or row  # grow while compatible
        pairs = {p for p in pairs if not p <= row}
        out.append(frozenset(row))
    return out


ROWS = {name: rows(name) for name in sorted(TABLE)}
PARAMS = [
    pytest.param(n, r, id=f"{n}-{i}") for n in ROWS for i, r in enumerate(ROWS[n])
]


def _build(name: str, row: frozenset[str]) -> Any:
    case, params = TABLE[name], inspect.signature(TABLE[name].cls).parameters
    kw = dict(case.kwargs)
    kw.update({k: v for k, v in BASE.items() if k in params})
    for option in sorted(row.intersection(OPTIONS)):
        kw.update(OPTIONS[option])
    env = kw.pop("env_id", None)
    if env == "CartPole-v1":  # the gain expert acts on a torque
        kw.update(dict.fromkeys(EXPERTS.intersection(kw), push_toward_lean))
    for option in NEGATED:
        if option in kw:
            kw[option] = not params[option].default
    if "cnn_image_shape" in row:
        kw["cnn_image_shape"] = CNN[env]
        if case.cls in (DQN, PQN):  # their reference networks need 3 pixels a side
            kw["cnn_spec"] = CNNSpec((2,), (1,), (1,), 8)
    if "action_pipeline" in kw:
        kw["action_pipeline"] = make_default_action_pipeline("memory" in kw, 0.1)
    exts = [build() for e, (build, _) in EXTENSIONS.items() if e in row]
    if case.cls is APG:
        env, kw["env_params"] = paid_action.make()
    if case.cls is UDRL:  # it trains once episodes end: short ones
        if env == "Pendulum-v1":
            pendulum = gymnax.make(env)[1]
            kw["env_params"] = pendulum.replace(max_steps_in_episode=16)
        elif env == "fast":
            kw["episode_length"] = 16
    return case.cls(env, extensions=exts, **kw)


@pytest.mark.slow
@pytest.mark.parametrize("name, row", PARAMS)
def test_a_row_of_options_trains(name: str, row: frozenset[str]) -> None:
    """A logged run updates the policy and keeps every parameter finite."""
    logging = LoggingConfig(log_frequency=32, backends=())
    state, _ = _build(name, row).train(
        seed=0, n_timesteps=TABLE[name].n_timesteps, logging_config=logging
    )
    assert int(np.asarray(state.actor_state.step).max()) > 0, "no update"
    for part in ("actor_state", "critic_state"):
        params = getattr(getattr(state, part, None), "params", None)
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params))


@pytest.mark.parametrize("name", sorted(TABLE))
def test_every_switch_is_in_a_row_or_named_elsewhere(name: str) -> None:
    """A switch joins OPTIONS or names a test that runs it; every option
    takes a row."""
    params = inspect.signature(TABLE[name].cls).parameters.values()
    switches = {
        p.name for p in params if isinstance(p.default, (bool, str, type(None)))
    }
    keys = set().union(*OPTIONS.values(), {"extensions"})
    missing = switches.difference(keys, ELSEWHERE)
    assert not missing, f"give {sorted(missing)} an OPTIONS entry or an ELSEWHERE test"
    for switch in switches.intersection(ELSEWHERE):
        assert switch in (Path(__file__).parents[1] / ELSEWHERE[switch]).read_text()
    assert set(_options(name)) <= set().union(*ROWS[name])


def test_every_src_extension_has_a_builder() -> None:
    for module in pkgutil.iter_modules(ajax.extensions.__path__):
        importlib.import_module(f"ajax.extensions.{module.name}")
    todo, found = [Extension], set()
    while todo:
        for sub in todo.pop().__subclasses__():
            todo.append(sub)
            found.update(
                {sub.__name__} if sub.__module__.startswith("ajax.") else set()
            )
    assert found == set(EXTENSIONS)


def test_every_agent_has_rows_or_its_own_option_tests() -> None:
    """A new agent joins TABLE (test_agent_contract.CASES) or names its tests."""
    assert set(TABLE).union(OWN_TESTS) == set(ajax.__all__)
    assert all((Path(__file__).parent / d).is_dir() for d in OWN_TESTS.values())
