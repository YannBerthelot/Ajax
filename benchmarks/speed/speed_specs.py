"""What the speed comparison runs: tasks, libraries and settings.

Pure data, no library import: each library's runner imports it from that
library's own environment (envs/<library>).

Each algorithm has one set of settings per task, in neutral names; every
library takes them under its own names, and EXCEPTIONS lists what a library
cannot take and keeps of its own. The settings are CleanRL's defaults where
its scripts and PureJaxRL's agree (PPO on CartPole, DQN), the defaults SB3 and
CleanRL share for SAC, TD3 and PPO on MuJoCo, and the configuration of
purejaxql, the PQN authors' code, for PQN on CartPole. They were fixed before
any timing. ``learning_starts`` only moves when the timed segment can begin:
the segment starts once updates run.
"""

#: The figure's panels.
FAMILIES = {
    "SAC and TD3": ("SAC", "TD3"),
    "PPO": ("PPO",),
    "DQN and PQN": ("DQN", "PQN"),
}

#: Algorithm -> its tasks.
TASKS = {
    "SAC": ("Pendulum-v1", "HalfCheetah-v5"),
    "TD3": ("Pendulum-v1", "HalfCheetah-v5"),
    "PPO": ("CartPole-v1", "HalfCheetah-v5", "Breakout-MinAtar", "octax:brix"),
    "DQN": ("CartPole-v1", "Breakout-MinAtar"),
    "PQN": ("CartPole-v1", "Breakout-MinAtar", "octax:brix"),
}

#: Algorithm -> the libraries that have it. Brax's PPO has no discrete
#: actions, so it skips CartPole and Breakout-MinAtar (UNSUPPORTED).
LIBRARIES = {
    "SAC": ("Ajax", "SB3", "SBX", "CleanRL", "Brax"),
    "TD3": ("Ajax", "SB3", "SBX", "CleanRL"),
    "PPO": ("Ajax", "SB3", "SBX", "CleanRL", "PureJaxRL", "Brax", "octax"),
    "DQN": ("Ajax", "SB3", "SBX", "CleanRL", "PureJaxRL"),
    "PQN": ("Ajax", "CleanRL", "purejaxql", "octax"),
}
UNSUPPORTED = {("PPO", "CartPole-v1", "Brax"), ("PPO", "Breakout-MinAtar", "Brax")}
#: octax's games exist only in JAX, as gymnax environments: Ajax and octax's
#: own agents (octax.agents, on rejax) run them, and octax's agents run
#: nothing else.
OCTAX_TASKS = ("octax:brix",)
#: Tasks timed on the GPU only: octax's emulator runs about 44 CHIP-8
#: instructions per step for each of 512 environments a seed, and on four CPU
#: cores neither Ajax nor octax's agents finished a one-update run in 15
#: minutes (2026-11-30).
GPU_ONLY_TASKS = OCTAX_TASKS
for _algorithm in ("PPO", "PQN"):
    for _task in TASKS[_algorithm]:
        for _library in LIBRARIES[_algorithm]:
            if _library != "Ajax" and (_library == "octax") != (_task in OCTAX_TASKS):
                UNSUPPORTED.add((_algorithm, _task, _library))

#: Libraries that train every seed in one compiled program; the others run
#: one seed per process.
ONE_PROGRAM = ("Ajax", "PureJaxRL", "purejaxql", "octax")
#: The seed counts every cell is timed at.
SEEDS = (1, 10, 50)
#: A process-per-seed library is also timed with this many processes at
#: once on the four cores, one per core: its ten or fifty seeds can run that
#: many at a time, in rounds (2.5 rounds for ten, 12.5 for fifty).
ROUND = 4
#: Ajax's CPU runs of several seeds are also timed with the four cores as
#: this many JAX CPU devices (JAX_NUM_CPU_DEVICES), over which train splits
#: the seeds: Ajax's way to use every core (docs/guide/performance.md).
CPU_DEVICES = 4

#: CleanRL's script for each algorithm: its JAX version where its docs say
#: that one is faster (TD3, DQN), else its only one.
CLEANRL_SCRIPTS = {
    "SAC": "sac_continuous_action.py",
    "TD3": "td3_continuous_action_jax.py",
    "PPO-CartPole-v1": "ppo.py",
    "PPO-HalfCheetah-v5": "ppo_continuous_action.py",
    "DQN": "dqn_jax.py",
    "PQN": "pqn.py",
    # Copies with MinAtar's network in place of the MLP (EXCEPTIONS).
    "DQN-Breakout-MinAtar": "dqn_jax_minatar.py",
    "PPO-Breakout-MinAtar": "ppo_minatar.py",
    "PQN-Breakout-MinAtar": "pqn_minatar.py",
}

_OFF_POLICY = {
    "n_envs": 1,
    "buffer_size": 1_000_000,
    "batch_size": 256,
    "updates_per_step": 1,
    "hidden": (256, 256),
    "activation": "relu",
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "tau": 0.005,
    "learning_starts": 1_000,
}
_PPO = {
    "hidden": (64, 64),
    "activation": "tanh",
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
}

#: (algorithm, task) -> settings; task None holds for every task.
SETTINGS = {
    ("SAC", None): {**_OFF_POLICY, "entropy": "learned"},
    ("TD3", None): {
        **_OFF_POLICY,
        "policy_delay": 2,
        "target_noise": 0.2,
        "target_noise_clip": 0.5,
        "exploration_noise": 0.1,
    },
    ("PPO", "CartPole-v1"): {
        **_PPO,
        "n_envs": 4,
        "n_steps": 128,
        "n_epochs": 4,
        "n_minibatches": 4,
        "learning_rate": 2.5e-4,
        "ent_coef": 0.01,
        "normalize": False,
    },
    ("PPO", "HalfCheetah-v5"): {
        **_PPO,
        "n_envs": 1,
        "n_steps": 2048,
        "n_epochs": 10,
        "n_minibatches": 32,
        "learning_rate": 3e-4,
        "ent_coef": 0.0,
        "normalize": True,
    },
    ("DQN", "CartPole-v1"): {
        "n_envs": 1,
        "buffer_size": 10_000,
        "batch_size": 128,
        "train_frequency": 10,
        "target_update": 500,
        "hidden": (120, 84),
        "activation": "relu",
        "learning_rate": 2.5e-4,
        "gamma": 0.99,
        "epsilon": (1.0, 0.05, 0.5),
        "learning_starts": 1_000,
    },
    ("PQN", "CartPole-v1"): {
        "n_envs": 32,
        "n_steps": 64,
        "n_epochs": 4,
        "n_minibatches": 16,
        "hidden": (256, 256),
        "activation": "relu",
        "layer_norm": True,
        "learning_rate": 1e-4,
        "gamma": 0.99,
        "q_lambda": 0.95,
        "max_grad_norm": 10.0,
        "epsilon": (1.0, 0.2, 0.2),
    },
}

#: Breakout-MinAtar's network for every library, MinAtar's own (Young and
#: Tian, 2019, as purejaxql's pqn_minatar.py and Ajax use it): a 3x3
#: convolution of 16 channels, a dense layer of 128 units, ReLU after each.
MINATAR = {"cnn": "minatar", "hidden": (128,), "activation": "relu"}
SETTINGS[("DQN", "Breakout-MinAtar")] = {
    # MinAtar's DQN (Young and Tian, 2019): an update every step, a target
    # every 1,000, epsilon to 0.1 over its first 100,000 of 5,000,000 frames.
    **MINATAR,
    "n_envs": 1,
    "buffer_size": 100_000,
    "batch_size": 32,
    "train_frequency": 1,
    "target_update": 1_000,
    "learning_rate": 2.5e-4,
    "gamma": 0.99,
    "epsilon": (1.0, 0.1, 0.02),
    "learning_starts": 5_000,
}
SETTINGS[("PPO", "Breakout-MinAtar")] = {
    # The PPO paper's Atari settings, as CleanRL's ppo_atari has them.
    **_PPO,
    **MINATAR,
    "n_envs": 8,
    "n_steps": 128,
    "n_epochs": 4,
    "n_minibatches": 4,
    "learning_rate": 2.5e-4,
    "clip_range": 0.1,
    "ent_coef": 0.01,
    "normalize": False,
}
SETTINGS[("PQN", "Breakout-MinAtar")] = {
    # purejaxql's pqn_minatar.yaml (47af6d7), layer norm in the network.
    **MINATAR,
    "n_envs": 128,
    "n_steps": 32,
    "n_epochs": 2,
    "n_minibatches": 32,
    "layer_norm": True,
    "learning_rate": 5e-4,
    "gamma": 0.99,
    "q_lambda": 0.65,
    "max_grad_norm": 10.0,
    "epsilon": (1.0, 0.05, 0.1),
}

#: (algorithm, library) -> what the library keeps of its own.
EXCEPTIONS = {
    ("PQN", "CleanRL"): "120-84 layers with layer norm (fixed in pqn.py); on"
    " Breakout-MinAtar, MinAtar's network with layer norm (pqn_minatar.py)",
    ("PPO", "PureJaxRL"): "256-256 layers on HalfCheetah (fixed in"
    " ppo_continuous_action.py); on Breakout-MinAtar, MinAtar's network in"
    " place of its MLP, the image its scripts flatten restored in the network",
    ("DQN", "PureJaxRL"): "on Breakout-MinAtar, MinAtar's network in place of"
    " its MLP, the image its script flattens restored in the network",
    ("DQN", "CleanRL"): "on Breakout-MinAtar, dqn_jax.py with MinAtar's"
    " network in place of its MLP (dqn_jax_minatar.py)",
    ("PPO", "CleanRL"): "on Breakout-MinAtar, ppo.py with MinAtar's network,"
    " one shared by the actor and the critic as in ppo_atari.py (ppo_minatar.py)",
    ("PPO", "Brax"): "minibatches of whole 64-step unrolls, GAE within each,"
    " observations normalised but not rewards (Brax has no reward normaliser)",
}

#: Environment ids. The Gymnasium libraries step C MuJoCo; CleanRL's scripts
#: need Gymnasium 0.29's vector API, which has HalfCheetah-v4, the same model.
#: Ajax, Brax and PureJaxRL step gymnasium-mjx's HalfCheetah-v5 on MJX.
#: octax's games as octax's agents train them: riiswa/octax @3aa53b5
#: conf/config.yaml, the rest rejax 0.1.3's defaults (PPO, PQN and
#: EpsilonGreedyMixin). Its train.py builds PPO whatever `agent` says
#: (train.py:58-59); PQN takes the same file. Ajax reads the game with the
#: networks "octax:<game>" declares, octax's agents' own. Neither clips
#: gradients (rejax's max_grad_norm is inf).
OCTAX = {"cnn": "octax", "hidden": (256,), "activation": "relu"}
_OCTAX_LOOP = {
    "n_envs": 512,
    "n_steps": 32,
    "n_epochs": 4,
    "n_minibatches": 32,
    "learning_rate": 5e-4,
    "gamma": 0.99,
    "max_grad_norm": None,
}
SETTINGS[("PPO", "octax:brix")] = {
    **OCTAX,
    **_OCTAX_LOOP,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "ent_coef": 0.01,
    "vf_coef": 0.5,
    "normalize": False,
}
SETTINGS[("PQN", "octax:brix")] = {
    **OCTAX,
    **_OCTAX_LOOP,
    "layer_norm": True,
    "q_lambda": 0.9,
    "epsilon": (1.0, 0.05, 0.1),
}

#: SB3, SBX and CleanRL step MinAtar's original NumPy Breakout, its minimal
#: action set (the three gymnax has), registered by speed_clock.
_MINATAR_IDS = {"Breakout-MinAtar": "BreakoutMinAtar-v1"}
GYMNASIUM_IDS = {
    "CleanRL": {"HalfCheetah-v5": "HalfCheetah-v4", **_MINATAR_IDS},
    "SB3": _MINATAR_IDS,
    "SBX": _MINATAR_IDS,
}
AJAX_IDS = {"HalfCheetah-v5": "mujoco:HalfCheetah-v5"}


def settings(algorithm: str, task: str) -> dict:
    return dict(SETTINGS.get((algorithm, task)) or SETTINGS[(algorithm, None)])


def cells() -> list[tuple[str, str, str]]:
    """Every (algorithm, task, library) the comparison times."""
    return [
        (algorithm, task, library)
        for algorithm, tasks in TASKS.items()
        for task in tasks
        for library in LIBRARIES[algorithm]
        if (algorithm, task, library) not in UNSUPPORTED
    ]


def physics(task: str, library: str) -> str:
    if not task.startswith("HalfCheetah"):
        return ""
    return "MJX" if library in ("Ajax", "Brax", "PureJaxRL") else "C MuJoCo"


def mjx_impl(device: str) -> str:
    """MJX's implementation, the faster where it runs: MuJoCo Warp on the L40S
    (alone, it steps 50 HalfCheetahs 15 times faster than pure JAX does), pure
    JAX on the CPU, where Warp does not run."""
    return "warp" if device == "gpu" else "jax"


def gymnasium_id(task: str, library: str) -> str:
    return GYMNASIUM_IDS.get(library, {}).get(task, task)


def cleanrl_script(algorithm: str, task: str) -> str:
    return CLEANRL_SCRIPTS.get(f"{algorithm}-{task}") or CLEANRL_SCRIPTS[algorithm]


#: Libraries that step their environments in Python, one process per seed.
PYTHON_LOOP = ("SB3", "SBX", "CleanRL")
#: Steps per seed before the timed stretch: past learning_starts and the
#: first updates (and their compilation), or two to four rollouts.
WARMUP = {
    "PPO-CartPole-v1": 2_048,
    "PPO-HalfCheetah-v5": 4_096,
    "PQN-CartPole-v1": 4_096,
    "DQN-Breakout-MinAtar": 6_000,
    "PPO-Breakout-MinAtar": 2_048,
    "PQN-Breakout-MinAtar": 8_192,
    # One update of 512 environments by 32 steps.
    "PPO-octax:brix": 16_384,
    "PQN-octax:brix": 16_384,
}
#: (algorithm, task, "python" | "compiled", seeds, device) -> the timed
#: stretch, in steps per seed: about a minute for the slowest library of its
#: kind on four of bob's cores, half a minute on its L40S, from a
#: calibration pass of shorter stretches. HalfCheetah's GPU stretches are
#: six times their pure-JAX calibration: MuJoCo Warp steps it about seven
#: times faster.
SEGMENTS = {
    ("SAC", "Pendulum-v1", "python", 1, "cpu"): 8_000,
    ("SAC", "Pendulum-v1", "python", 10, "cpu"): 2_000,
    ("SAC", "Pendulum-v1", "compiled", 1, "cpu"): 18_000,
    ("SAC", "Pendulum-v1", "compiled", 10, "cpu"): 3_000,
    ("SAC", "HalfCheetah-v5", "python", 1, "cpu"): 5_000,
    ("SAC", "HalfCheetah-v5", "python", 10, "cpu"): 2_000,
    ("SAC", "HalfCheetah-v5", "compiled", 1, "cpu"): 11_000,
    ("SAC", "HalfCheetah-v5", "compiled", 10, "cpu"): 2_000,
    ("TD3", "Pendulum-v1", "python", 1, "cpu"): 14_000,
    ("TD3", "Pendulum-v1", "python", 10, "cpu"): 3_000,
    ("TD3", "Pendulum-v1", "compiled", 1, "cpu"): 25_000,
    ("TD3", "Pendulum-v1", "compiled", 10, "cpu"): 4_000,
    ("TD3", "HalfCheetah-v5", "python", 1, "cpu"): 10_000,
    ("TD3", "HalfCheetah-v5", "python", 10, "cpu"): 3_000,
    ("TD3", "HalfCheetah-v5", "compiled", 1, "cpu"): 14_000,
    ("TD3", "HalfCheetah-v5", "compiled", 10, "cpu"): 3_000,
    ("PPO", "CartPole-v1", "python", 1, "cpu"): 311_296,
    ("PPO", "CartPole-v1", "python", 10, "cpu"): 135_168,
    ("PPO", "CartPole-v1", "compiled", 1, "cpu"): 7_917_568,
    ("PPO", "CartPole-v1", "compiled", 10, "cpu"): 1_777_152,
    ("PPO", "HalfCheetah-v5", "python", 1, "cpu"): 86_016,
    ("PPO", "HalfCheetah-v5", "python", 10, "cpu"): 28_672,
    ("PPO", "HalfCheetah-v5", "compiled", 1, "cpu"): 38_912,
    ("PPO", "HalfCheetah-v5", "compiled", 10, "cpu"): 6_144,
    ("DQN", "CartPole-v1", "python", 1, "cpu"): 194_000,
    ("DQN", "CartPole-v1", "python", 10, "cpu"): 55_000,
    ("DQN", "CartPole-v1", "compiled", 1, "cpu"): 1_562_000,
    ("DQN", "CartPole-v1", "compiled", 10, "cpu"): 495_000,
    ("PQN", "CartPole-v1", "python", 1, "cpu"): 841_728,
    ("PQN", "CartPole-v1", "python", 10, "cpu"): 311_296,
    ("PQN", "CartPole-v1", "compiled", 1, "cpu"): 1_249_280,
    ("PQN", "CartPole-v1", "compiled", 10, "cpu"): 428_032,
    ("SAC", "Pendulum-v1", "compiled", 1, "gpu"): 93_000,
    ("SAC", "Pendulum-v1", "compiled", 10, "gpu"): 68_000,
    ("SAC", "HalfCheetah-v5", "compiled", 1, "gpu"): 30_000,
    ("SAC", "HalfCheetah-v5", "compiled", 10, "gpu"): 18_000,
    ("TD3", "Pendulum-v1", "compiled", 1, "gpu"): 109_000,
    ("TD3", "Pendulum-v1", "compiled", 10, "gpu"): 82_000,
    ("TD3", "HalfCheetah-v5", "compiled", 1, "gpu"): 30_000,
    ("TD3", "HalfCheetah-v5", "compiled", 10, "gpu"): 18_000,
    ("PPO", "CartPole-v1", "compiled", 1, "gpu"): 2_278_400,
    ("PPO", "CartPole-v1", "compiled", 10, "gpu"): 1_980_928,
    ("PPO", "HalfCheetah-v5", "compiled", 1, "gpu"): 36_864,
    ("PPO", "HalfCheetah-v5", "compiled", 10, "gpu"): 49_152,
    ("DQN", "CartPole-v1", "compiled", 1, "gpu"): 400_000,
    ("DQN", "CartPole-v1", "compiled", 10, "gpu"): 471_000,
    ("PQN", "CartPole-v1", "compiled", 1, "gpu"): 6_449_152,
    ("PQN", "CartPole-v1", "compiled", 10, "gpu"): 5_588_992,
    # Breakout-MinAtar, from a calibration pass on 2026-11-30 (smoke/minatar).
    ("DQN", "Breakout-MinAtar", "python", 1, "cpu"): 15_000,
    ("DQN", "Breakout-MinAtar", "python", 10, "cpu"): 4_200,
    ("DQN", "Breakout-MinAtar", "compiled", 1, "cpu"): 26_000,
    ("DQN", "Breakout-MinAtar", "compiled", 10, "cpu"): 3_200,
    ("DQN", "Breakout-MinAtar", "compiled", 1, "gpu"): 174_000,
    ("DQN", "Breakout-MinAtar", "compiled", 10, "gpu"): 122_000,
    ("PPO", "Breakout-MinAtar", "python", 1, "cpu"): 200_704,
    ("PPO", "Breakout-MinAtar", "python", 10, "cpu"): 56_320,
    ("PPO", "Breakout-MinAtar", "compiled", 1, "cpu"): 173_056,
    ("PPO", "Breakout-MinAtar", "compiled", 10, "cpu"): 19_456,
    ("PPO", "Breakout-MinAtar", "compiled", 1, "gpu"): 2_176_000,
    ("PPO", "Breakout-MinAtar", "compiled", 10, "gpu"): 1_039_360,
    ("PQN", "Breakout-MinAtar", "python", 1, "cpu"): 548_864,
    ("PQN", "Breakout-MinAtar", "python", 10, "cpu"): 155_648,
    ("PQN", "Breakout-MinAtar", "compiled", 1, "cpu"): 389_120,
    ("PQN", "Breakout-MinAtar", "compiled", 10, "cpu"): 36_864,
    ("PQN", "Breakout-MinAtar", "compiled", 1, "gpu"): 14_000_128,
    ("PQN", "Breakout-MinAtar", "compiled", 10, "gpu"): 3_641_344,
    # octax:brix, from a calibration pass on 2026-12-01: 50,000 to 92,000
    # steps a second with one seed, 51,000 to 56,000 with ten.
    ("PPO", "octax:brix", "compiled", 1, "gpu"): 2_097_152,
    ("PPO", "octax:brix", "compiled", 10, "gpu"): 163_840,
    ("PQN", "octax:brix", "compiled", 1, "gpu"): 2_097_152,
    ("PQN", "octax:brix", "compiled", 10, "gpu"): 163_840,
}


def segment(
    algorithm: str,
    task: str,
    library: str,
    seeds: int,
    device: str,
    cpu_devices: int = 1,
) -> tuple[int, int]:
    """The warm-up and the timed stretch, in steps per seed. Fifty seeds
    take the ten-seed stretch scaled: four cores are full at ten seeds, so a
    fifth as many steps per seed; a GPU about triples its throughput from ten
    to fifty, so three fifths. A process-per-seed library on the GPU (one
    seed: its seeds would run one after another) takes the CPU's one-seed
    stretch, and so do its four processes at once, each with a core. Seeds
    split over ``cpu_devices`` devices run up to that many times as fast, so
    their stretch is that many times longer."""
    kind = "python" if library in PYTHON_LOOP else "compiled"
    warmup = WARMUP.get(f"{algorithm}-{task}", 2_000)
    s = settings(algorithm, task)
    # A whole number of rollouts, two at least, on-policy; hundreds off it.
    unit = s["n_envs"] * s["n_steps"] if "n_steps" in s else 100
    if (device == "gpu" and kind == "python") or seeds == ROUND:
        return warmup, SEGMENTS[(algorithm, task, kind, 1, "cpu")]
    if seeds == 50:
        base = SEGMENTS[(algorithm, task, kind, 10, device)]
        steps = base * (1 / 5 if device == "cpu" else 3 / 5)
        least = 2 * unit if "n_steps" in s else unit
        return warmup, cpu_devices * max(least, -(-int(steps) // unit) * unit)
    return warmup, cpu_devices * SEGMENTS[(algorithm, task, kind, seeds, device)]
