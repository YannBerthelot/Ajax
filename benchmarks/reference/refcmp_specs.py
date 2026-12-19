"""What each Ajax-vs-reference comparison runs: one source for every runner.

Pure data, no Ajax or JAX import: the SB3 runner imports it from another
Python environment.

Each comparison has two Ajax arms against one recorded reference:

* ``matched``: Ajax set to the reference's own conventions. A gap here
  points at Ajax's maths, environment or evaluation. ``unmatched`` lists
  what no Ajax option can match, so a gap may also come from there.
* ``defaults``: Ajax as shipped, with only the task budget and the eval
  schedule set (and PPO's rollout size, which its default makes longer than
  the eval interval). A gap here is a difference of convention, for review.

``solved`` is the return a seed must reach. It was fixed before any run:
CartPole-v1's 475 is gymnasium's reward_threshold; Pendulum-v1 has none,
and -200 is the usual "swung up and held" level; 950 is Gymnasium's
InvertedPendulum threshold.

Both sides train on the same JAX environment, ``env_id`` (``environment``
says how it differs from the task the reference was written for), and
``envs/<reference>/`` pins the reference's libraries. Every
``eval_every`` steps (once, at the end, when 0) the deterministic (greedy)
policy plays ``n_eval_episodes`` episodes; a seed's score is the mean return
of its last evaluation. Where a reference evaluates otherwise, ``unmatched``
says how. ``adastop`` is AdaStop's ``(n, K, alpha)``: n new seeds per side
and interim, at most K interims, the family-wise error alpha.

``margin`` is how far apart the two sides' mean scores may be and still
count as similar: 5% of the score's range, or, for a score without a fixed
range, ``relative_margin`` times the reference's mean score. Where the range
says nothing about learning, the margin is set otherwise and its comment
says why. A comparison without either gets no verdict.

A spec is written before its runs and not edited once results exist: a
change becomes a new ``version``. Every record keeps the version and the
hash (:func:`spec_sha256`) of the spec it ran, and the tests hold the
recorded results of the current version to the current spec.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Deviation:
    """A difference between Ajax's matched arm and its original, found and pinned by a
    conformance check (tests/conformance): ``kind`` is "ajax" (an Ajax choice the matched arm
    cannot switch off), "convention" (both sides defensible) or "reference defect" (a bug in
    the original, which the check asserts rather than reproduces); ``submap`` is the sub-step
    where it acts, ``where`` the code that makes it, ``check`` the test that pins it."""

    name: str
    kind: str
    submap: str
    description: str
    where: str
    check: str


@dataclass(frozen=True)
class Comparison:
    agent: str
    env_id: str
    n_timesteps: int
    eval_every: int  # 0: one evaluation, of the final policy
    solved: float | None
    reference: str  # "sb3" | "sbx" | "purejaxql" | "brax" | "spinup": envs/<reference>
    reference_config: dict
    matched: dict
    source: str  # the reference's code
    environment: str  # the JAX environment, against the original task
    unmatched: tuple = ()
    defaults: dict = field(default_factory=dict)
    # Reference setting -> the Ajax keyword(s) holding the same value, where
    # the names differ; tests check every pair the matched arm copies.
    renames: dict = field(default_factory=dict)
    # Reference setting -> the factor its Ajax value carries for the same
    # behaviour, where the two losses differ by a constant.
    scale: dict = field(default_factory=dict)
    n_eval_episodes: int = 10
    adastop: tuple = (4, 24, 0.05)
    margin: float | None = None
    relative_margin: float | None = None
    version: int = 1
    # What the conformance checks found: documentation of the two codes, not a setting of the
    # runs, so it is left out of the spec's hash and adding one does not stale any record.
    deviations: tuple = ()


def spec_sha256(spec: Comparison) -> str:
    settings = {k: v for k, v in asdict(spec).items() if k != "deviations"}
    text = json.dumps(settings, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


CARTPOLE = (
    "gymnax CartPole-v1, a port of Gymnasium's CartPole-v1 (dynamics,"
    " termination, 500-step limit); SB3 steps it through"
    " refcmp_sb3.gymnax_vec_env"
)
PENDULUM = (
    "gymnax Pendulum-v1, a port of Gymnasium's Pendulum-v1 (200-step"
    " episodes); SB3 steps it through refcmp_sb3.gymnax_vec_env"
)

CARTPOLE_SBX = (
    "gymnax CartPole-v1, a port of Gymnasium's CartPole-v1 (dynamics,"
    " termination, 500-step limit); SBX steps it through"
    " refcmp_sb3.gymnax_vec_env"
)
PENDULUM_SBX = (
    "gymnax Pendulum-v1, a port of Gymnasium's Pendulum-v1 (200-step"
    " episodes); SBX steps it through refcmp_sb3.gymnax_vec_env"
)

# purejaxql's PQN against Ajax's: its settings' Ajax names.
PUREJAXQL_RENAMES = {
    "NUM_ENVS": "n_envs",
    "NUM_STEPS": "n_steps",
    "NUM_MINIBATCHES": "num_minibatches",
    "NUM_EPOCHS": "n_epochs",
    "LR": "learning_rate",
    "GAMMA": "gamma",
    "LAMBDA": "q_lambda",
    "EPS_START": "epsilon_start",
    "EPS_FINISH": "epsilon_end",
    "EPS_DECAY": "epsilon_decay_frac",
    "REW_SCALE": "reward_scale",
    "MAX_GRAD_NORM": "max_grad_norm",
}

_AVG_CHECKS = "tests/conformance/test_avg_original.py::"
#: gauthamvasan/avg (6b6822c) against Ajax's AVG, from the conformance check (no outcome comparison).
AVG_DEVIATIONS = (
    Deviation(
        name="actions not mapped onto the box",
        kind="convention",
        submap="collection, the executed action",
        description="AVG hands its tanh action to a ClipAction env unscaled: on Pendulum the"
        " torque stays in [-1, 1] of [-2, 2]. Ajax maps [-1, 1] onto the box (owner decision"
        " O6). The update check feeds AVG's own transitions, so it does not see this.",
        where="vendor/gauthamvasan_avg/avg.py:186-187, :214",
        check=_AVG_CHECKS + "test_avg_hands_its_tanh_action_to_the_env_unscaled",
    ),
)

#: Spinning Up's VPG (vendor/openai_spinningup) against Ajax's REINFORCE, which
#: takes its defaults: the settings both name, the Ajax keyword of each.
SPINUP_RENAMES = {
    "steps_per_epoch": "n_steps",
    "pi_lr": "actor_learning_rate",
    "vf_lr": "critic_learning_rate",
    "train_v_iters": "value_steps",
    "lam": "gae_lambda",
}
SPINUP_MATCHED = {
    "n_envs": 1,
    "n_steps": 4000,
    "gamma": 0.99,
    "actor_learning_rate": 3e-4,
    "critic_learning_rate": 1e-3,
    "value_steps": 80,
    "gae_lambda": 0.97,
    "baseline": True,
    "normalize_advantage": True,
    "actor_architecture": ("64", "tanh", "64", "tanh"),
    "critic_architecture": ("64", "tanh", "64", "tanh"),
    "normalize_observations": False,
    "normalize_rewards": False,
}
SPINUP_UNMATCHED = (
    "the advantages' normalisation: Ajax divides by their standard deviation"
    " plus 1e-8, vpg by the bare deviation",
    "processes: vpg's command line runs 4 MPI processes of 1,000 steps each;"
    " the runner calls vpg() itself, one process of 4,000 steps, its defaults",
    "evaluation: vpg has none; the runner's logger evaluates the deterministic"
    " policy (the most likely action, the Gaussian's mean) after every"
    " eval_every steps, as Ajax does",
)
SPINUP_SOURCE = (
    "openai/spinningup@038665d spinup/algos/pytorch/vpg (vendored, unmodified),"
    " run by refcmp_spinup.py"
)

COMPARISONS = {
    "PPO": Comparison(
        # Version 1 (the pilot, at c4aeac6) set fused_grad_clip, which clipped
        # both networks at 1.0 on top of each one's own clip at 0.5, so never
        # bound: each network was clipped on its own. Version 2 runs PPO's
        # one clip over both networks at 0.5, as SB3 clips its optimiser.
        # Version 3 writes out what version 2 ran implicitly, at 1adddad,
        # before Ajax's PPO took ppo2's defaults: no value-loss clip (SB3's
        # clip_range_vf is None) and no normalisation of observations or
        # rewards (SB3 has none without VecNormalize).
        version=3,
        renames={"learning_rate": ("actor_learning_rate", "critic_learning_rate")},
        # Ajax's value loss is vf_coef * 0.5 * MSE, SB3's vf_coef * MSE.
        scale={"vf_coef": 2.0},
        agent="PPO",
        env_id="CartPole-v1",
        n_timesteps=98 * 2048,  # 98 rollouts of 8 envs x 256 steps
        eval_every=7 * 2048,
        solved=475.0,
        margin=25.0,  # 5% of 0-500
        reference="sb3",
        source="stable-baselines3's PPO, MlpPolicy",
        environment=CARTPOLE,
        reference_config={
            "n_envs": 8,
            "n_steps": 256,
            "batch_size": 256,
            "n_epochs": 10,
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "net_arch": {"pi": [64, 64], "vf": [64, 64]},
            "activation": "tanh",
        },
        # SB3's Adam eps (1e-5) and orthogonal sqrt(2) hidden layers too; its
        # output layers (0.01 policy, 1 value) are Ajax's PPO defaults.
        matched={
            "n_envs": 8,
            "n_steps": 256,
            "num_minibatches": 8,
            "n_epochs": 10,
            "actor_learning_rate": 3e-4,
            "critic_learning_rate": 3e-4,
            "actor_architecture": ("64", "tanh", "64", "tanh"),
            "critic_architecture": ("64", "tanh", "64", "tanh"),
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 1.0,
            "max_grad_norm": 0.5,
            "adam_eps": 1e-5,
            "encoder_kernel_init": "orthogonal(1.4142135623730951)",
            "normalize_observations": False,
            "normalize_rewards": False,
            "clip_value_loss": False,
        },
        unmatched=(
            "Adam: Ajax's PPO steps TensorFlow 1's form (ppo2's), which adds"
            " eps before the bias correction; SB3 steps the usual one",
        ),
        defaults={"n_envs": 8, "n_steps": 256},
    ),
    "PPO-inverted_pendulum": Comparison(
        # Version 2 writes out Adam's eps, 1e-8 as optax's default in Brax,
        # since Ajax's PPO default became 1e-5; version 1 ran it implicitly.
        version=2,
        renames={
            "num_envs": "n_envs",
            "num_updates_per_batch": "n_epochs",
            "learning_rate": ("actor_learning_rate", "critic_learning_rate"),
            "entropy_cost": "ent_coef",
            "discounting": "gamma",
            "clipping_epsilon": "clip_range",
            "vf_loss_coefficient": "vf_coef",
        },
        agent="PPO",
        env_id="inverted_pendulum",
        n_timesteps=5 * 163_840,  # 5 updates of 2048 envs x 80 steps
        eval_every=163_840,
        solved=950.0,
        margin=50.0,  # 5% of 0-1000
        reference="brax",
        source="brax.training.agents.ppo, with Brax's settings for"
        " inverted_pendulum (notebooks/training.ipynb) but the length",
        environment="Brax's inverted_pendulum (generalized pipeline, 1000-step"
        " episodes), a MuJoCo InvertedPendulum simulated by Brax: the same Env"
        " on both sides",
        n_eval_episodes=128,  # Brax's num_eval_envs
        # Brax's defaults written out where the matched arm copies them.
        reference_config={
            "num_envs": 2048,
            "batch_size": 1024,
            "num_minibatches": 32,
            "unroll_length": 5,
            "num_updates_per_batch": 4,
            "learning_rate": 3e-4,
            "entropy_cost": 1e-2,
            "discounting": 0.97,
            "gae_lambda": 0.95,
            "clipping_epsilon": 0.3,
            "vf_loss_coefficient": 0.5,
            "max_grad_norm": None,
            "normalize_advantage": True,
            "normalize_observations": True,
            "reward_scaling": 10,
            "episode_length": 1000,
            "action_repeat": 1,
        },
        # Brax's value loss is vf_loss_coefficient * 0.5 * MSE, as Ajax's.
        matched={
            "n_envs": 2048,
            # Each env runs batch_size * num_minibatches / num_envs = 16
            # unrolls of 5 steps per update; GAE runs within each unroll.
            "n_steps": 80,
            "unroll_length": 5,
            "num_minibatches": 32,
            "n_epochs": 4,
            "actor_learning_rate": 3e-4,
            "critic_learning_rate": 3e-4,
            "ent_coef": 1e-2,
            "gamma": 0.97,
            "gae_lambda": 0.95,
            "clip_range": 0.3,
            "vf_coef": 0.5,
            "adam_eps": 1e-8,
            "max_grad_norm": None,
            "normalize_advantage": True,
            "normalize_observations": True,
            "episode_length": 1000,
            "action_repeat": 1,
            "actor_architecture": ("32", "swish") * 4,
            "critic_architecture": ("256", "swish") * 5,
            "encoder_kernel_init": "lecun_uniform",
            "mean_kernel_init": "lecun_uniform",
            "squash": True,  # Brax's tanh-Gaussian
            # A tanh-Gaussian's std comes out of Brax's policy network, beside
            # the mean (networks.make_policy_network), and starts near
            # softplus(0) + 0.001.
            "log_std_state_independent": False,
            "log_std_init": -0.3651,
        },
        unmatched=(
            "rewards: Brax scales them by 10 (reward_scaling); Ajax's PPO cannot",
            "time limits: Brax leaves a truncated step out of the advantage"
            " (bootstrap_on_timeout off: this env marks every fall as a time"
            " out, so it would bootstrap falls); Ajax bootstraps it",
            "auto-reset: Brax restarts each env from its own first state;"
            " Ajax draws a new one",
            "std, computed from the observation on both sides: softplus(x) +"
            " 0.001 in Brax, exp(x) clipped to [-20, 2] in Ajax; its weights"
            " start lecun_uniform in Brax, zero in Ajax",
            "the value head's initialisation (lecun_uniform in Brax)",
        ),
        defaults={"n_envs": 2048, "n_steps": 80, "episode_length": 1000},
    ),
    "DQN": Comparison(
        # Version 2, before any protocol run. Ajax's DQN now updates every
        # 10 steps by default (CleanRL's), so SB3's one update per step is
        # written out; its default optimiser on vector observations is Adam
        # at eps 1e-8 and its layers start as torch's nn.Linear, which are
        # SB3's, so neither is unmatched any more. The margin is registered.
        version=2,
        renames={
            "train_freq": "train_frequency",
            "gradient_steps": "n_gradient_steps",
            "exploration_initial_eps": "epsilon_start",
            "exploration_final_eps": "epsilon_end",
            "exploration_fraction": "epsilon_decay_frac",
        },
        agent="DQN",
        env_id="CartPole-v1",
        n_timesteps=100_000,
        eval_every=5_000,
        solved=475.0,
        margin=25.0,  # 5% of 0-500
        reference="sb3",
        source="stable-baselines3's DQN, MlpPolicy",
        environment=CARTPOLE,
        # One gradient step per env step on both sides (SB3's train_freq=1,
        # gradient_steps=1); targets are copied every
        # 500 steps, which SB3 counts in env steps and Ajax in gradient
        # steps: the same here after warm-up.
        reference_config={
            "learning_rate": 1e-3,
            "buffer_size": 100_000,
            "learning_starts": 1_000,
            "batch_size": 64,
            "gamma": 0.99,
            "train_freq": 1,
            "gradient_steps": 1,
            "target_update_interval": 500,
            "exploration_fraction": 0.2,
            "exploration_initial_eps": 1.0,
            "exploration_final_eps": 0.05,
            "max_grad_norm": 10.0,
            "net_arch": [128, 128],
        },
        matched={
            "n_envs": 1,
            "learning_rate": 1e-3,
            "buffer_size": 100_000,
            "learning_starts": 1_000,
            "batch_size": 64,
            "gamma": 0.99,
            "train_frequency": 1,
            "n_gradient_steps": 1,
            "target_update_interval": 500,
            "tau": 1.0,
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "epsilon_decay_frac": 0.2,
            "max_grad_norm": 10.0,
            "architecture": ("128", "relu", "128", "relu"),
            "td_loss": "huber",  # SB3's smooth_l1_loss; Ajax's default is squared
        },
    ),
    "SAC": Comparison(
        # Version 2, before any protocol run. Ajax's SAC now has SB3's Adam
        # eps, 1e-8, and an initial policy std of about 1 (its log-std head
        # starts near 0; measured medians 0.7-1.0 on Ajax's side, 0.7-1.2 on
        # SB3's), so neither is unmatched. Its initialisation is now
        # softlearning's; the tanh log-det and the update order are written
        # out, and the margin is registered.
        renames={
            "learning_rate": (
                "actor_learning_rate",
                "critic_learning_rate",
                "alpha_learning_rate",
            )
        },
        agent="SAC",
        env_id="Pendulum-v1",
        n_timesteps=20_000,
        eval_every=1_000,
        solved=-200.0,
        reference="sb3",
        source="stable-baselines3's SAC, MlpPolicy",
        environment=PENDULUM,
        # RL Zoo's Pendulum-v1 SAC: SB3 defaults with a 1e-3 learning rate.
        reference_config={
            "learning_rate": 1e-3,
            "buffer_size": 20_000,
            "learning_starts": 100,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "train_freq": 1,
            "gradient_steps": 1,
            "ent_coef": "auto",
            "net_arch": [256, 256],
        },
        matched={
            "n_envs": 1,
            "actor_learning_rate": 1e-3,
            "critic_learning_rate": 1e-3,
            "alpha_learning_rate": 1e-3,
            "buffer_size": 20_000,
            "learning_starts": 100,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "alpha_init": 1.0,
            "target_entropy_per_dim": -1.0,
            "policy_update_start": 0,
            "alpha_update_start": 0,
            "actor_architecture": ("256", "relu", "256", "relu"),
            "critic_architecture": ("256", "relu", "256", "relu"),
        },
        unmatched=(
            "weight initialisation: Glorot-uniform kernels and zero biases in"
            " Ajax (softlearning's), torch's nn.Linear default in SB3",
            "tanh log-det: exact in Ajax (softlearning's),"
            " log(1 - tanh(u)^2 + 1e-6) in SB3",
            "update order: SB3 steps the temperature first, on the"
            " log-probabilities of the actor before its step, and the actor's"
            " loss reuses that sample; Ajax steps the critics, the actor on its"
            " own sample, then the temperature on a fresh sample of the stepped"
            " actor",
        ),
        # 10% of SB3's mean, -141 in the 2026-10-17 recording (16 seeds). 5% of
        # the range would be +-163: the range runs to -3255, far below any
        # policy that learns. At 96 seeds a side the gap's 95% interval is
        # about +-7, so +-14 is near the tightest margin AdaStop can confirm.
        margin=14.0,
        version=2,
    ),
    "TD3": Comparison(
        # Version 2, before any protocol run. Ajax's TD3 now starts as torch's
        # nn.Linear does, as SB3's does, and has its Adam eps, 1e-8; the
        # warm-up's noise is written out, and the margin is registered.
        renames={
            "learning_rate": ("actor_learning_rate", "critic_learning_rate"),
            "action_noise_std": "exploration_noise",
        },
        agent="TD3",
        env_id="Pendulum-v1",
        n_timesteps=20_000,
        eval_every=1_000,
        solved=-200.0,
        reference="sb3",
        source="stable-baselines3's TD3, MlpPolicy",
        environment=PENDULUM,
        # SB3 defaults with RL Zoo's Pendulum-v1 learning rate and Gaussian
        # behaviour noise of 0.1 (in [-1, 1] units, as Ajax's).
        reference_config={
            "learning_rate": 1e-3,
            "buffer_size": 20_000,
            "learning_starts": 100,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "train_freq": 1,
            "gradient_steps": 1,
            "policy_delay": 2,
            "target_policy_noise": 0.2,
            "target_noise_clip": 0.5,
            "action_noise_std": 0.1,
            "net_arch": [400, 300],
        },
        matched={
            "n_envs": 1,
            "actor_learning_rate": 1e-3,
            "critic_learning_rate": 1e-3,
            "buffer_size": 20_000,
            "learning_starts": 100,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "policy_delay": 2,
            "target_policy_noise": 0.2,
            "target_noise_clip": 0.5,
            "exploration_noise": 0.1,
            "actor_architecture": ("400", "relu", "300", "relu"),
            "critic_architecture": ("400", "relu", "300", "relu"),
        },
        unmatched=(
            "warm-up actions: SB3 adds the behaviour noise to its uniform"
            " warm-up actions and clips them, Ajax takes them uniform",
        ),
        # As SAC's: about 10% of SB3's -144 in the same recording; the gap's
        # interval at 96 seeds a side is about +-5.
        margin=14.0,
        version=2,
    ),
    "PQN": Comparison(
        # Version 2: Ajax's PQN does what purejaxql does where version 1's
        # conformance check found it apart (epsilon read once per update, a
        # time limit ending an episode, the Q(lambda) off-by-one), so time
        # limits leave the unmatched list. Version 3, before any run of
        # version 2: Ajax's PQN now steps purejaxql's optimiser, RAdam with
        # eps 1e-8, so the optimiser leaves it too. Version 4, text only:
        # Ajax's PQN has started as purejaxql's (flax's lecun_normal) since
        # b9ccae4a, before version 3 ran, so the initialisation leaves it
        # as well; version 3's records ran with it matched.
        version=4,
        renames=PUREJAXQL_RENAMES,
        agent="PQN",
        env_id="CartPole-v1",
        # 240 updates of 32 x 64 steps, tested every 12 (TEST_INTERVAL 0.05):
        # the paper config's 5e5 steps would make 244, whose last 4 are never
        # tested, so both sides run 491,520 and decay over that.
        n_timesteps=240 * 2048,
        eval_every=12 * 2048,
        solved=475.0,
        margin=25.0,  # 5% of 0-500
        reference="purejaxql",
        source="purejaxql 47af6d7: vendor/purejaxql/pqn_gymnax.py",
        environment="gymnax CartPole-v1, a port of Gymnasium's CartPole-v1",
        n_eval_episodes=128,  # purejaxql tests 128 envs
        # purejaxql/config/alg/pqn_cartpole.yaml at 47af6d7, but the length.
        reference_config={
            "TOTAL_TIMESTEPS": 240 * 2048,
            "TOTAL_TIMESTEPS_DECAY": 240 * 2048,
            "NUM_ENVS": 32,
            "NUM_STEPS": 64,
            "EPS_START": 1.0,
            "EPS_FINISH": 0.2,
            "EPS_DECAY": 0.2,
            "NUM_MINIBATCHES": 16,
            "NUM_EPOCHS": 4,
            "NORM_INPUT": False,
            "HIDDEN_SIZE": 256,
            "NUM_LAYERS": 2,
            "NORM_TYPE": "layer_norm",
            "LR": 1e-4,
            "MAX_GRAD_NORM": 10,
            "LR_LINEAR_DECAY": True,
            "REW_SCALE": 0.1,
            "GAMMA": 0.99,
            "LAMBDA": 0.95,
            "ENV_NAME": "CartPole-v1",
            "ENV_KWARGS": {},
            "TEST_DURING_TRAINING": True,
            "TEST_INTERVAL": 0.05,
            "TEST_NUM_ENVS": 128,
            "EPS_TEST": 0.0,
            "WANDB_MODE": "disabled",
        },
        matched={
            "n_envs": 32,
            "n_steps": 64,
            "num_minibatches": 16,
            "n_epochs": 4,
            "learning_rate": 1e-4,
            "architecture": ("256", "relu", "256", "relu"),
            "gamma": 0.99,
            "q_lambda": 0.95,
            "epsilon_start": 1.0,
            "epsilon_end": 0.2,
            "epsilon_decay_frac": 0.2,
            "reward_scale": 0.1,
            "max_grad_norm": 10.0,
            # purejaxql decays the rate linearly to ~0 over every gradient
            # step (240 updates x 16 minibatches x 4 epochs), and halves the
            # squared TD error, which moves where the clip binds.
            "lr_decay": ("linear", 1e-20, 240 * 16 * 4),
            "td_loss": "half_squared",
        },
        unmatched=(
            "evaluation: purejaxql scores the last episode each of its 128 test"
            " envs ends within one 500-step window, Ajax one episode per env",
        ),
    ),
    "PQN-Asterix": Comparison(
        # Version 4, text only, as PQN's: the initialisation is matched, and
        # Ajax's CNN encoder has built pqn_minatar.py's network (VALID
        # padding, LayerNorm after the convolution) since f5673f79; both
        # sides keep pqn_gymnax.py's MLP, as version 1 ran.
        version=4,
        renames=PUREJAXQL_RENAMES,
        agent="PQN",
        env_id="Asterix-MinAtar",
        # 300 updates of 128 x 32 steps, tested every 15 (TEST_INTERVAL 0.05).
        n_timesteps=300 * 4096,
        eval_every=15 * 4096,
        solved=None,  # no threshold: scored by its return only
        relative_margin=0.05,
        reference="purejaxql",
        source="purejaxql 47af6d7: vendor/purejaxql/pqn_gymnax.py with"
        " config/alg/pqn_minatar.yaml but the length. That config is for"
        " pqn_minatar.py's CNN; both sides use pqn_gymnax.py's MLP on the"
        " flattened image instead, as version 1 of this comparison ran",
        environment="gymnax Asterix-MinAtar, a port of MinAtar's Asterix with"
        " a 1000-step limit and no sticky actions",
        n_eval_episodes=128,
        reference_config={
            "TOTAL_TIMESTEPS": 300 * 4096,
            "TOTAL_TIMESTEPS_DECAY": 300 * 4096,
            "NUM_ENVS": 128,
            "NUM_STEPS": 32,
            "EPS_START": 1.0,
            "EPS_FINISH": 0.05,
            "EPS_DECAY": 0.1,
            "NUM_MINIBATCHES": 32,
            "NUM_EPOCHS": 2,
            "NORM_TYPE": "layer_norm",
            "LR": 5e-4,
            "MAX_GRAD_NORM": 10,
            "LR_LINEAR_DECAY": True,
            "REW_SCALE": 1.0,  # pqn_gymnax.py's default, written out
            "GAMMA": 0.99,
            "LAMBDA": 0.65,
            "ENV_NAME": "Asterix-MinAtar",
            "ENV_KWARGS": {},
            "TEST_DURING_TRAINING": True,
            "TEST_INTERVAL": 0.05,
            "TEST_NUM_ENVS": 128,
            "EPS_TEST": 0.0,
            "WANDB_MODE": "disabled",
        },
        matched={
            "n_envs": 128,
            "n_steps": 32,
            "num_minibatches": 32,
            "n_epochs": 2,
            "learning_rate": 5e-4,
            # pqn_gymnax.py's defaults: two 128-wide LayerNorm ReLU layers
            # (vendor/purejaxql/pqn_gymnax.py:29-58), on the flattened image
            # (:93), so no CNN, which MinAtar ids otherwise build: the network
            # version 4 ran, so no new version.
            "cnn_image_shape": None,
            "architecture": ("128", "relu", "128", "relu"),
            "gamma": 0.99,
            "q_lambda": 0.65,
            "epsilon_start": 1.0,
            "epsilon_end": 0.05,
            "reward_scale": 1.0,
            "epsilon_decay_frac": 0.1,
            "max_grad_norm": 10.0,
            "lr_decay": ("linear", 1e-20, 300 * 32 * 2),
            "td_loss": "half_squared",
        },
        unmatched=(
            "evaluation: purejaxql scores the last episode each of its 128 test"
            " envs ends within one 1000-step window, Ajax one episode per env",
        ),
    ),
    "APG": Comparison(
        renames={"num_envs": "n_envs", "horizon_length": "horizon"},
        agent="APG",
        env_id="Pendulum-v1",
        n_timesteps=1_000 * 64 * 32,  # 1,000 updates of 64 envs x 32 steps
        eval_every=0,
        solved=-200.0,
        reference="brax",
        source="brax.training.agents.apg, on refcmp_brax.GymnaxAsBrax",
        environment="gymnax Pendulum-v1 with transition gradients, a port of"
        " Gymnasium's Pendulum-v1",
        # Brax's APG trainer on gymnax Pendulum (refcmp_jax.GymnaxAsBrax),
        # its defaults apart from the run's size.
        reference_config={
            "episode_length": 200,
            "policy_updates": 1_000,
            "horizon_length": 32,
            "num_envs": 64,
            "learning_rate": 1e-4,
        },
        matched={
            "n_envs": 64,
            "horizon": 32,
            "learning_rate": 1e-4,
            "beta_1": 0.7,
            "beta_2": 0.95,
            "max_grad_norm": None,
            "lr_decay": ("exponential", 0.997),  # Brax's use_schedule default
            "actor_architecture": (
                "32",
                "relu",
                "32",
                "relu",
                "32",
                "relu",
                "32",
                "relu",
            ),
        },
        unmatched=(
            "episodes: Brax continues them across updates from scrambled start"
            " times and resets each env to its own first state (64 starts);"
            " Ajax restarts them from fresh states at every update",
            "Brax trains on sampled actions (tanh-Gaussian, var_scale 0.1);"
            " Ajax's controller is deterministic",
            "Brax clips each gradient entry to [-1, 1]; its loss is the mean"
            " reward over the horizon, Ajax's the summed return",
            "network: ELU with LayerNorm and orthogonal(0.01) in Brax, ReLU in Ajax",
            "Adam eps: 1e-5 in Ajax, 1e-8 in the reference",
        ),
    ),
    # SBX (sbx-rl 0.28.0) on the tasks, budgets, evaluations and margins of
    # the SB3 comparisons above, so the three implementations read side by
    # side. SBX keeps SB3's settings and buffers; its networks and updates
    # are its own, read at sbx/ppo and sbx/sac of that release.
    "PPO-sbx": Comparison(
        # Version 1 left Ajax's value-loss clip on (its default, ppo2's),
        # which SBX does not have (clip_range_vf=None): Ajax's curves dipped
        # after reaching 500 and SBX's did not. Version 2 turns it off.
        version=2,
        renames={"learning_rate": ("actor_learning_rate", "critic_learning_rate")},
        # Ajax's value loss is vf_coef * 0.5 * MSE, SBX's vf_coef * MSE
        # (ppo.py, critic_loss).
        scale={"vf_coef": 2.0},
        agent="PPO",
        env_id="CartPole-v1",
        n_timesteps=98 * 2048,  # 98 rollouts of 8 envs x 256 steps
        eval_every=7 * 2048,
        solved=475.0,
        margin=25.0,  # 5% of 0-500
        reference="sbx",
        source="sbx-rl 0.28.0's PPO, MlpPolicy",
        environment=CARTPOLE_SBX,
        reference_config={
            "n_envs": 8,
            "n_steps": 256,
            "batch_size": 256,
            "n_epochs": 10,
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 0.5,
            "normalize_advantage": True,
            "net_arch": {"pi": [64, 64], "vf": [64, 64]},
        },
        # SBX's hidden layers are flax's Dense, lecun_normal with zero
        # biases, under tanh (its PPO's own activation); its Adam eps is
        # 1e-5 (ppo/policies.py); it normalises neither observations nor
        # rewards.
        matched={
            "n_envs": 8,
            "n_steps": 256,
            "num_minibatches": 8,
            "n_epochs": 10,
            "actor_learning_rate": 3e-4,
            "critic_learning_rate": 3e-4,
            "actor_architecture": ("64", "tanh", "64", "tanh"),
            "critic_architecture": ("64", "tanh", "64", "tanh"),
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 1.0,
            "max_grad_norm": 0.5,
            "normalize_advantage": True,
            "adam_eps": 1e-5,
            "encoder_kernel_init": "lecun_normal()",
            "normalize_observations": False,
            "normalize_rewards": False,
            "clip_value_loss": False,
        },
        unmatched=(
            "output layers: lecun_normal in SBX (its ortho_init is off), an"
            " orthogonal policy layer of gain 0.01 and value layer of gain 1"
            " in Ajax",
            "gradient clip: SBX clips each network's gradient at"
            " max_grad_norm in its own optimiser; Ajax clips the two"
            " together",
            "value weight: SBX's vf_coef scales the loss of the critic's own"
            " optimiser, which Adam's step mostly cancels; in Ajax it sets"
            " the critic's share of the joint clip",
            "Adam: Ajax's PPO steps TensorFlow 1's form (ppo2's), which adds"
            " eps before the bias correction; SBX steps the usual one",
        ),
        defaults={"n_envs": 8, "n_steps": 256},
    ),
    "SAC-sbx": Comparison(
        agent="SAC",
        env_id="Pendulum-v1",
        n_timesteps=20_000,
        eval_every=1_000,
        solved=-200.0,
        reference="sbx",
        source="sbx-rl 0.28.0's SAC, MlpPolicy",
        environment=PENDULUM_SBX,
        # The SB3 comparison's settings (RL Zoo's Pendulum-v1 SAC), which
        # are SBX's defaults with a 1e-3 learning rate.
        reference_config={
            "learning_rate": 1e-3,
            "buffer_size": 20_000,
            "learning_starts": 100,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "train_freq": 1,
            "gradient_steps": 1,
            "policy_delay": 1,
            "ent_coef": "auto",
            "net_arch": [256, 256],
        },
        matched={
            "n_envs": 1,
            "actor_learning_rate": 1e-3,
            "critic_learning_rate": 1e-3,
            "alpha_learning_rate": 1e-3,
            "buffer_size": 20_000,
            "learning_starts": 100,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "alpha_init": 1.0,
            "target_entropy_per_dim": -1.0,
            "policy_update_start": 0,
            "alpha_update_start": 0,
            "actor_architecture": ("256", "relu", "256", "relu"),
            "critic_architecture": ("256", "relu", "256", "relu"),
        },
        unmatched=(
            "weight initialisation: Glorot-uniform kernels in Ajax"
            " (softlearning's), flax's lecun_normal in SBX; zero biases in"
            " both",
            "update order: SBX steps the critics, moves the targets, steps"
            " the actor, then the temperature on the entropy of the sample"
            " the actor's loss drew before its step (sac.py, _train); Ajax"
            " steps the critics, the actor on its own sample, then the"
            " temperature on a fresh sample of the stepped actor",
        ),
        # The SB3 comparison's margin: 10% of the reference's mean there.
        margin=14.0,
    ),
    "REINFORCE": Comparison(
        renames=SPINUP_RENAMES,
        agent="REINFORCE",
        env_id="CartPole-v1",
        n_timesteps=50 * 4000,  # vpg's 50 epochs of 4,000 steps
        eval_every=5 * 4000,
        solved=475.0,
        margin=25.0,  # 5% of 0-500
        reference="spinup",
        source=SPINUP_SOURCE,
        environment="gymnax CartPole-v1, a port of Gymnasium's CartPole-v1"
        " (dynamics, termination, 500-step limit); vpg steps it through"
        " refcmp_spinup.OldGymEnv",
        reference_config={
            "steps_per_epoch": 4000,
            "gamma": 0.99,
            "pi_lr": 3e-4,
            "vf_lr": 1e-3,
            "train_v_iters": 80,
            "lam": 0.97,
            # The env's time limit: vpg bootstraps there, as Ajax does at a
            # truncation (its default 1000 would end the episode at 500 as a
            # termination).
            "max_ep_len": 500,
            "hidden_sizes": (64, 64),
        },
        matched=SPINUP_MATCHED,
        unmatched=SPINUP_UNMATCHED,
    ),
    "REINFORCE-Pendulum": Comparison(
        renames=SPINUP_RENAMES,
        agent="REINFORCE",
        env_id="Pendulum-v1",
        n_timesteps=50 * 4000,
        eval_every=5 * 4000,
        solved=-200.0,
        # 5% of the range a return takes, about -1,600 (no torque at the
        # bottom) to 0.
        margin=80.0,
        reference="spinup",
        source=SPINUP_SOURCE,
        environment="gymnax Pendulum-v1, a port of Gymnasium's Pendulum-v1"
        " (200-step episodes); vpg steps it through refcmp_spinup.OldGymEnv",
        reference_config={
            "steps_per_epoch": 4000,
            "gamma": 0.99,
            "pi_lr": 3e-4,
            "vf_lr": 1e-3,
            "train_v_iters": 80,
            "lam": 0.97,
            "max_ep_len": 200,  # the env's time limit, as for CartPole
            "hidden_sizes": (64, 64),
        },
        matched=SPINUP_MATCHED,
        unmatched=(
            *SPINUP_UNMATCHED,
            "actions: Ajax clips its Gaussian sample to [-1, 1] and maps it onto"
            " the torque's [-2, 2], so its std counts twice in torque; vpg hands"
            " the raw sample to the env, which clips it at +-2",
        ),
    ),
}

#: RL Baselines3 Zoo's hyperparameters, DLR-RM/rl-baselines3-zoo@d802099 (2026-11-14). The Zoo
#: has no v5 MuJoCo entries; its v4 ones run on v5, which keeps v4's dynamics, rewards and
#: observations at the defaults. hyperparams/ppo.yml:421-441 (HalfCheetah-v4) and :459-479
#: (Hopper-v4), policy_kwargs written out flat; ``normalize: true`` is VecNormalize on
#: observations and rewards, clipped at 10, its return discounted by the agent's gamma
#: (rl_zoo3/exp_manager.py:420-440).
ZOO = "DLR-RM/rl-baselines3-zoo@d802099"
ZOO_PPO = {
    "Hopper-v5": {
        "n_steps": 512,
        "batch_size": 32,
        "gamma": 0.999,
        "learning_rate": 9.80828e-05,
        "ent_coef": 0.00229519,
        "clip_range": 0.2,
        "n_epochs": 5,
        "gae_lambda": 0.99,
        "max_grad_norm": 0.7,
        "vf_coef": 0.835671,
    },
    "HalfCheetah-v5": {
        "n_steps": 512,
        "batch_size": 64,
        "gamma": 0.98,
        "learning_rate": 2.0633e-05,
        "ent_coef": 0.000401762,
        "clip_range": 0.1,
        "n_epochs": 20,
        "gae_lambda": 0.92,
        "max_grad_norm": 0.8,
        "vf_coef": 0.58096,
    },
}
ZOO_PPO_LINES = {"Hopper-v5": "459-479", "HalfCheetah-v5": "421-441"}
#: hyperparams/sac.yml:198-207: SB3's defaults with 1e4 warm-up steps, written out.
ZOO_SAC = {
    "learning_rate": 3e-4,
    "buffer_size": 1_000_000,
    "learning_starts": 10_000,
    "batch_size": 256,
    "tau": 0.005,
    "gamma": 0.99,
    "train_freq": 1,
    "gradient_steps": 1,
    "ent_coef": "auto",
    "target_entropy": "auto",
    "net_arch": [256, 256],
}
MUJOCO_UNMATCHED = (
    "physics: SB3 steps Gymnasium's own env on C MuJoCo, on the CPU; Ajax steps"
    " gymnasium-mjx's port of it on MuJoCo Warp, on the GPU",
)


def mujoco_environment(task: str) -> str:
    return (
        f"Gymnasium's {task} (C MuJoCo, CPU) for SB3, as RL Zoo trains it;"
        f" gymnasium-mjx's port of it for Ajax (mujoco:{task}, MuJoCo Warp on a"
        " GPU), the same model, rewards, terminations and 1,000-step limit"
    )


def zoo_ppo(task: str) -> Comparison:
    zoo = ZOO_PPO[task]
    return Comparison(
        renames={
            "learning_rate": ("actor_learning_rate", "critic_learning_rate"),
            "normalize": ("normalize_observations", "normalize_rewards"),
        },
        scale={"vf_coef": 2.0},  # Ajax's value loss is vf_coef * 0.5 * MSE
        agent="PPO",
        env_id=f"mujoco:{task}",
        n_timesteps=2000 * 512,  # 2,000 rollouts of 512 steps, about Zoo's 1e6
        eval_every=100 * 512,
        solved=None,
        relative_margin=0.05,
        # 50 seeds a side, all trained in one batch: AdaStop replays them 5 per interim.
        adastop=(5, 10, 0.05),
        reference="sb3-gymnasium",
        source=f"stable-baselines3's PPO, MlpPolicy, with RL Zoo's {task[:-3]}-v4"
        f" hyperparameters ({ZOO} hyperparams/ppo.yml:{ZOO_PPO_LINES[task]})",
        environment=mujoco_environment(task),
        reference_config={
            "env": f"gymnasium:{task}",
            "normalize": True,
            "n_envs": 1,
            **zoo,
            "log_std_init": -2.0,
            "ortho_init": False,
            "activation": "relu",
            "net_arch": {"pi": [256, 256], "vf": [256, 256]},
        },
        matched={
            "n_envs": 1,
            "n_steps": zoo["n_steps"],
            "num_minibatches": zoo["n_steps"] // zoo["batch_size"],
            "n_epochs": zoo["n_epochs"],
            "actor_learning_rate": zoo["learning_rate"],
            "critic_learning_rate": zoo["learning_rate"],
            "gamma": zoo["gamma"],
            "gae_lambda": zoo["gae_lambda"],
            "clip_range": zoo["clip_range"],
            "ent_coef": zoo["ent_coef"],
            "vf_coef": 2.0 * zoo["vf_coef"],
            "max_grad_norm": zoo["max_grad_norm"],
            "clip_value_loss": False,  # SB3's clip_range_vf=None
            "normalize_advantage": True,
            "adam_eps": 1e-5,  # SB3's PPO optimizer_kwargs
            "actor_architecture": ("256", "relu", "256", "relu"),
            "critic_architecture": ("256", "relu", "256", "relu"),
            # ortho_init=False leaves SB3's layers as torch's nn.Linear starts them.
            "encoder_kernel_init": "torch_linear",
            "mean_kernel_init": "torch_linear",
            "log_std_state_independent": True,
            "log_std_init": -2.0,
            "squash": False,
            "normalize_observations": True,
            "observation_clip": 10.0,
            "normalize_rewards": True,
        },
        unmatched=(
            *MUJOCO_UNMATCHED,
            "Adam: Ajax's PPO steps TensorFlow 1's form (ppo2's), which adds"
            " eps before the bias correction; SB3 steps the usual one",
            "the value head's initialisation: orthogonal(1) and a zero bias in"
            " Ajax, torch's nn.Linear in SB3 (ortho_init=False); PPO has no"
            " option for it",
        ),
    )


def zoo_sac(task: str) -> Comparison:
    return Comparison(
        renames={
            "learning_rate": (
                "actor_learning_rate",
                "critic_learning_rate",
                "alpha_learning_rate",
            )
        },
        agent="SAC",
        env_id=f"mujoco:{task}",
        n_timesteps=1_000_000,
        eval_every=50_000,
        solved=None,
        relative_margin=0.05,
        adastop=(5, 10, 0.05),
        reference="sb3-gymnasium",
        source=f"stable-baselines3's SAC, MlpPolicy, with RL Zoo's {task[:-3]}-v4"
        f" hyperparameters ({ZOO} hyperparams/sac.yml:198-207)",
        environment=mujoco_environment(task),
        reference_config={"env": f"gymnasium:{task}", "n_envs": 1, **ZOO_SAC},
        matched={
            "n_envs": 1,
            "actor_learning_rate": 3e-4,
            "critic_learning_rate": 3e-4,
            "alpha_learning_rate": 3e-4,
            "buffer_size": 1_000_000,
            "learning_starts": 10_000,
            "batch_size": 256,
            "tau": 0.005,
            "gamma": 0.99,
            "alpha_init": 1.0,
            "target_entropy_per_dim": -1.0,
            "policy_update_start": 0,
            "alpha_update_start": 0,
            "actor_architecture": ("256", "relu", "256", "relu"),
            "critic_architecture": ("256", "relu", "256", "relu"),
        },
        unmatched=(*MUJOCO_UNMATCHED, *COMPARISONS["SAC"].unmatched),
    )


COMPARISONS.update(
    {
        f"{agent}-{task.removesuffix('-v5')}": build(task)
        for agent, build in (("PPO", zoo_ppo), ("SAC", zoo_sac))
        for task in ("Hopper-v5", "HalfCheetah-v5")
    }
)
