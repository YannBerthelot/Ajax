"""facebookresearch/controllable_agent's FB update (FBDDPGAgent, the ICLR 2023 paper's code), recorded
for the conformance check (tests/conformance/test_fb_original.py).

controllable_agent is MIT, but its agent module pulls in its DeepMind Control wrappers (dm_env,
dm_control, labmaze, which has no wheels past Python 3.11), so it is not vendored nor run in CI: only
the numbers this script writes are committed (tests/conformance/records/controllable_agent), with
the machine, the package versions and the seed. It runs on flanders (or on bob through labd), in an
environment of its own: controllable_agent at its pinned commit, torch's CPU build and the agent's
two configuration packages:

    git clone https://github.com/facebookresearch/controllable_agent && cd controllable_agent
    git checkout 5a9950b07f1edcb4bddd04f5819379541793d975
    uv venv --python 3.11 env-torch && uv pip install --python env-torch/bin/python \
        "torch==2.9.0" --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python env-torch/bin/python "numpy==2.3.4" "hydra-core==1.3.2"
    PYTHONPATH=. env-torch/bin/python <Ajax>/benchmarks/reference/conformance_fb.py OUT_DIR

Imports nothing from Ajax. The modules fb_ddpg.py imports only for their types (dm_env, the DeepMind
Control wrappers, the replay buffer, the goal spaces) are stubbed, and the agent package's __init__, which
imports every agent, is skipped; FBDDPGAgent.update runs unchanged, on observations of OBS_DIM and
actions of ACTION_DIM, its networks built narrower (WIDTH and FEATURES units), as the maths does not
depend on the width and the records are kept small. WARMUP updates on random batches (so the
optimisers' moments are not zero), then, per record, one update or five in a row (UPDATES), each on
its own batch with terminations. They run on a copy with their draws recorded (per update: the task
vectors' normal, the goals' permutation and choice, the bootstrap's and the actor's action noise, in
that order), and again in float64 with the same draws. One file per record, fb_updates<k>.npz:
``in.*`` (the state, in their names), ``batch.<t>.*`` and ``draw.<t>.*`` per update t, ``f32.*`` and
``f64.*`` (the state after the last), and the settings.
"""

import copy
import json
import pathlib
import platform
import sys
import types
from importlib.metadata import version

import numpy as np
import torch

COMMIT = "5a9950b07f1edcb4bddd04f5819379541793d975"
OBS_DIM, ACTION_DIM, Z_DIM, WIDTH, FEATURES, BATCH, WARMUP = 5, 2, 4, 16, 8, 32, 3
DISCOUNT = 0.98
#: One update, then five in a row: the second record holds Adam's state, the targets' EMA and the
#: online and target networks across steps, where one step from a recorded state cannot.
UPDATES = (1, 5)
AGENT = {
    "lr": 1e-3,
    "fb_target_tau": 0.02,
    "ortho_coef": 0.5,
    "mix_ratio": 0.5,
    "stddev_schedule": "0.2",
    "stddev_clip": 0.3,
    "hidden_dim": WIDTH,
    "backward_hidden_dim": WIDTH,
    "feature_dim": FEATURES,
    "z_dim": Z_DIM,
    "batch_size": BATCH,
    "update_every_steps": 1,
}
DRAWS = ("task_normal", "goal_order", "goal_choice", "next_noise", "actor_noise")
NETWORKS = (
    "forward_net",
    "backward_net",
    "forward_target_net",
    "backward_target_net",
    "actor",
)


def import_agent() -> types.ModuleType:
    """url_benchmark.agent.fb_ddpg, with the modules it needs only for their types stubbed."""

    def stub(name: str, **names: object) -> None:
        module = types.ModuleType(name)
        module.__dict__.update(names)
        sys.modules[name] = module

    stub("dm_env", specs=types.SimpleNamespace())
    stub("url_benchmark.dmc", TimeStep=object, ExtendedGoalTimeStep=object)
    stub("url_benchmark.in_memory_replay_buffer", ReplayBuffer=object)
    stub("url_benchmark.goals")
    import url_benchmark

    package = types.ModuleType("url_benchmark.agent")
    package.__path__ = [str(pathlib.Path(url_benchmark.__file__).parent / "agent")]
    sys.modules["url_benchmark.agent"] = package
    from url_benchmark.agent import fb_ddpg

    return fb_ddpg


fb_ddpg = import_agent()
utils = fb_ddpg.utils


def make_agent() -> object:
    return fb_ddpg.FBDDPGAgent(
        **AGENT,
        obs_type="states",
        obs_shape=(OBS_DIM,),
        action_shape=(ACTION_DIM,),
        device="cpu",
        use_tb=False,
        use_wandb=False,
        use_hiplog=False,
        num_expl_steps=0,
        update_encoder=False,
        goal_space=None,
    )


def random_batch(rng: np.random.Generator) -> dict:
    terminated = np.zeros((BATCH, 1), bool)
    terminated[::7] = True
    return {
        "observation": rng.normal(size=(BATCH, OBS_DIM)).astype(np.float32),
        "action": rng.uniform(-1, 1, size=(BATCH, ACTION_DIM)).astype(np.float32),
        "next_observation": rng.normal(size=(BATCH, OBS_DIM)).astype(np.float32),
        "terminated": terminated,
    }


class Batch(types.SimpleNamespace):
    """Their replay's batch, already on the CPU, where .to(device) leaves it."""

    def to(self, device: str) -> "Batch":
        del device
        return self


class Replay:
    """Their replay loader's sample(), serving one fixed batch (the discount is their replay's:
    the agent's, zero after a termination)."""

    def __init__(self, batch: dict, dtype: torch.dtype) -> None:
        def tensor(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x, dtype=dtype)

        self.batch = Batch(
            obs=tensor(batch["observation"]),
            action=tensor(batch["action"]),
            next_obs=tensor(batch["next_observation"]),
            discount=tensor(DISCOUNT * (1.0 - batch["terminated"])),
            future_obs=None,
        )

    def sample(self, batch_size: int) -> Batch:
        assert batch_size == BATCH
        return self.batch


class Draws:
    """The update's samplers (torch's and numpy's), in the order it calls them, recorded or
    replayed."""

    def __init__(
        self, replay: list | None = None, dtype: torch.dtype = torch.float32
    ) -> None:
        self.replay, self.dtype, self.log = replay, dtype, []

    def __enter__(self) -> "Draws":
        self.saved = (
            torch.randn,
            torch.randperm,
            np.random.uniform,
            utils._standard_normal,
        )
        randn, randperm, uniform, standard_normal = self.saved
        torch.randn = lambda *a, **k: self.take(randn(*a, **k))
        torch.randperm = lambda *a, **k: self.take(randperm(*a, **k), cast=False)
        np.random.uniform = lambda *a, **k: self.take(
            torch.as_tensor(uniform(*a, **k)), cast=False
        ).numpy()
        utils._standard_normal = lambda *a, **k: self.take(standard_normal(*a, **k))
        return self

    def __exit__(self, *exc: object) -> None:
        torch.randn, torch.randperm, np.random.uniform, utils._standard_normal = (
            self.saved
        )

    def take(self, drawn: torch.Tensor, cast: bool = True) -> torch.Tensor:
        if self.replay is None:
            self.log.append(drawn.detach().clone())
            return drawn
        value = self.replay[len(self.log)]
        self.log.append(value)
        return value.to(self.dtype) if cast else value.clone()


def state_arrays(agent: object, prefix: str) -> dict:
    """Every network's parameters (the targets' too) and both optimisers' moments and step, by
    name."""
    out = {}
    names = {}
    for net in NETWORKS:
        for k, v in getattr(agent, net).state_dict().items():
            out[f"{prefix}{net}.{k}"] = v.detach().double().numpy()
        for k, p in getattr(agent, net).named_parameters():
            names.setdefault(id(p), f"{net}.{k}")
    for opt_name in ("fb_opt", "actor_opt"):
        opt = getattr(agent, opt_name)
        for group in opt.param_groups:
            for p in group["params"]:
                state = opt.state.get(p, {})
                for key in ("exp_avg", "exp_avg_sq", "step"):
                    if key in state:
                        value = torch.as_tensor(state[key]).detach().double().numpy()
                        out[f"{prefix}opt.{names[id(p)]}.{key}"] = value
    return out


def to_double(agent: object) -> object:
    agent = copy.deepcopy(agent)
    for net in NETWORKS:
        getattr(agent, net).double()
    for opt_name in ("fb_opt", "actor_opt"):
        for state in getattr(agent, opt_name).state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = state[key].double()
    return agent


def record(out: pathlib.Path, updates: int) -> None:
    """``updates`` consecutive updates from one state, each on its own batch."""
    torch.manual_seed(0)
    np.random.seed(0)
    rng = np.random.default_rng(0)
    agent = make_agent()
    for _ in range(WARMUP):
        agent.update(Replay(random_batch(rng), torch.float32), 0)
    batches = [random_batch(rng) for _ in range(updates)]
    arrays = state_arrays(agent, "in.")
    for t, batch in enumerate(batches):
        arrays.update({f"batch.{t}.{k}": np.asarray(v) for k, v in batch.items()})

    before = copy.deepcopy(agent)
    with Draws() as draws:
        for batch in batches:
            agent.update(Replay(batch, torch.float32), 0)
    assert len(draws.log) == updates * len(DRAWS), [tuple(d.shape) for d in draws.log]
    names = [f"draw.{t}.{n}" for t in range(updates) for n in DRAWS]
    arrays.update(
        {n: d.double().numpy() for n, d in zip(names, draws.log, strict=True)}
    )
    arrays.update(state_arrays(agent, "f32."))

    double = to_double(before)
    torch.set_default_dtype(torch.float64)
    try:
        with Draws(replay=draws.log, dtype=torch.float64):
            for batch in batches:
                double.update(Replay(batch, torch.float64), 0)
    finally:
        torch.set_default_dtype(torch.float32)
    arrays.update(state_arrays(double, "f64."))

    meta = {"commit": COMMIT, **AGENT, "discount": DISCOUNT, "warmup": WARMUP}
    meta.update({"updates": updates, "seed": 0, "machine": platform.node()})
    meta["torch"] = version("torch")
    np.savez_compressed(
        out / f"fb_updates{updates}.npz", meta=np.asarray(json.dumps(meta)), **arrays
    )
    print(updates, "updates:", len(arrays), "arrays")


if __name__ == "__main__":
    out_dir = pathlib.Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    for n_updates in UPDATES:
        record(out_dir, n_updates)
