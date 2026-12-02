"""facebookresearch/td_jepa's TD-JEPA update, recorded for the conformance check
(tests/conformance/test_td_jepa_original.py).

td_jepa is CC BY-NC 4.0: it is never vendored into Ajax nor run in CI, and only the numbers this
script writes are committed (tests/conformance/records/td_jepa), with the machine, the package versions
and the seed. By the owner's decisions of 2026-12-01 and 12-02 it runs on flanders (or on bob through
labd), in an environment of its own: td_jepa at its pinned commit, with its uv.lock's versions of every
package the update imports (torch's CPU build of the locked 2.9.0):

    git clone https://github.com/facebookresearch/td_jepa && cd td_jepa
    git checkout 840a745455a124f04a58ae7ee31d7d5054e381f5
    uv venv --python 3.11 env-torch && uv pip install --python env-torch/bin/python \
        "torch==2.9.0" --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python env-torch/bin/python "gymnasium==1.2.1" "numpy==2.3.4" \
        "pydantic==2.12.3" "safetensors==0.6.2" "packaging==25.0"
    PYTHONPATH=. env-torch/bin/python <Ajax>/benchmarks/reference/conformance_td_jepa.py OUT_DIR

Imports nothing from Ajax. Their TDJEPAAgent.update runs unchanged on a synthetic observation space of
OBS_DIM and ACTION_DIM, with their networks built narrower (WIDTH units), as the maths does not depend
on the width and the records are kept small. Per case of CASES: WARMUP updates on random batches (so
the optimisers' moments are not zero), then one recorded update on a batch with terminations. The
update runs on a copy with its draws recorded (the task vectors' normal, the goals' permutation and
choice, the bootstrap's and the actor's action noise, in that order), and again in float64 with the
same draws. One .npz per case, tdjepa_<case>.npz: ``in.*`` (the state, in their names), ``batch.*``, ``draw.*``, ``f32.*``
and ``f64.*``, and the case's settings.
"""

import copy
import json
import pathlib
import platform
import sys
from importlib.metadata import version

import gymnasium
import metamotivo.nn_models as nn_models
import numpy as np
import torch
from metamotivo.agents.td_jepa.agent import TDJEPAAgentConfig, TDJEPAAgentTrainConfig
from metamotivo.agents.td_jepa.model import TDJEPAModelArchiConfig, TDJEPAModelConfig
from metamotivo.nn_models import (
    BackwardArchiConfig,
    ForwardArchiConfig,
    SimpleActorArchiConfig,
)

COMMIT = "840a745455a124f04a58ae7ee31d7d5054e381f5"
OBS_DIM, ACTION_DIM, PHI_DIM, PSI_DIM, WIDTH, BATCH, WARMUP = 5, 2, 8, 4, 16, 32, 3
TRAIN = {
    "lr_predictor": 1e-3,
    "lr_phi": 1e-3,
    "lr_psi": 1e-3,
    "lr_actor": 1e-3,
    "encoder_target_tau": 0.01,
    "predictor_target_tau": 0.02,
    "phi_ortho_coef": 0.1,
    "psi_ortho_coef": 0.1,
    "train_goal_ratio": 0.5,
    "discount": 0.98,
    "batch_size": BATCH,
}
CASES = {
    "asymmetric": {"symmetric": False, "scale_train_goals": False},
    "symmetric": {"symmetric": True, "scale_train_goals": False},
    "whitened": {"symmetric": False, "scale_train_goals": True},
}
DRAWS = ("task_normal", "goal_order", "goal_choice", "next_noise", "actor_noise")


def make_agent(symmetric: bool, scale_train_goals: bool) -> object:
    forward = ForwardArchiConfig(
        hidden_dim=WIDTH, hidden_layers=1, embedding_layers=2, num_parallel=2
    )
    archi = TDJEPAModelArchiConfig(
        phi_dim=PHI_DIM,
        psi_dim=PSI_DIM,
        phi_predictor=forward,
        psi_predictor=forward,
        phi_mlp_encoder=BackwardArchiConfig(
            hidden_dim=WIDTH, hidden_layers=0, norm=True
        ),
        psi_mlp_encoder=BackwardArchiConfig(
            hidden_dim=WIDTH, hidden_layers=2, norm=True
        ),
        actor=SimpleActorArchiConfig(
            hidden_dim=WIDTH, hidden_layers=1, embedding_layers=2
        ),
    )
    model = TDJEPAModelConfig(device="cpu", archi=archi, symmetric=symmetric)
    train = TDJEPAAgentTrainConfig(**TRAIN, scale_train_goals=scale_train_goals)
    space = gymnasium.spaces.Box(-np.inf, np.inf, (OBS_DIM,), np.float32)
    return TDJEPAAgentConfig(model=model, train=train, compile=False).build(
        space, ACTION_DIM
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


class Replay:
    """Their replay's sample(), serving one fixed batch."""

    def __init__(self, batch: dict, dtype: torch.dtype) -> None:
        self.batch = {
            "observation": torch.as_tensor(batch["observation"], dtype=dtype),
            "action": torch.as_tensor(batch["action"], dtype=dtype),
            "next": {
                "observation": torch.as_tensor(batch["next_observation"], dtype=dtype),
                "terminated": torch.as_tensor(batch["terminated"]),
            },
        }

    def sample(self, batch_size: int) -> dict:
        assert batch_size == BATCH
        return self.batch


class Draws:
    """torch's samplers in the update, in the order it calls them, recorded or replayed."""

    def __init__(
        self, replay: list | None = None, dtype: torch.dtype = torch.float32
    ) -> None:
        self.replay, self.dtype, self.log = replay, dtype, []

    def __enter__(self) -> "Draws":
        self.saved = (
            torch.randn,
            torch.randperm,
            torch.rand,
            nn_models._standard_normal,
        )
        randn, randperm, rand, standard_normal = self.saved
        torch.randn = lambda *a, **k: self.take(randn(*a, **k))
        torch.randperm = lambda *a, **k: self.take(randperm(*a, **k), cast=False)
        torch.rand = lambda *a, **k: self.take(rand(*a, **k))
        nn_models._standard_normal = lambda *a, **k: self.take(standard_normal(*a, **k))
        return self

    def __exit__(self, *exc: object) -> None:
        torch.randn, torch.randperm, torch.rand, nn_models._standard_normal = self.saved

    def take(self, drawn: torch.Tensor, cast: bool = True) -> torch.Tensor:
        if self.replay is None:
            self.log.append(drawn.detach().clone())
            return drawn
        value = self.replay[len(self.log)]
        self.log.append(value)
        return value.to(self.dtype) if cast else value.clone()


def state_arrays(agent: object, prefix: str) -> dict:
    """The model's parameters and buffers (targets and z_cov included) and every optimiser's moments
    and step, by name."""
    out = {
        f"{prefix}{k}": v.detach().double().numpy()
        for k, v in agent._model.state_dict().items()
    }
    names = {id(p): n for n, p in agent._model.named_parameters()}
    for opt_name in agent.optimizer_dict:
        for group in getattr(agent, opt_name).param_groups:
            for p in group["params"]:
                state = getattr(agent, opt_name).state.get(p, {})
                for key in ("exp_avg", "exp_avg_sq", "step"):
                    if key in state:
                        value = torch.as_tensor(state[key]).detach().double().numpy()
                        out[f"{prefix}opt.{names[id(p)]}.{key}"] = value
    return out


def to_double(agent: object) -> object:
    agent = copy.deepcopy(agent)
    agent._model.double()
    agent.off_diag = agent.off_diag.double()
    agent.off_diag_sum = agent.off_diag_sum.double()
    for opt_name in agent.optimizer_dict:
        for state in getattr(agent, opt_name).state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                state[key] = state[key].double()
    return agent


def record(case: str, settings: dict, out: pathlib.Path) -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    agent = make_agent(**settings)
    for _ in range(WARMUP):
        agent.update({"train": Replay(random_batch(rng), torch.float32)}, 0)
    batch = random_batch(rng)
    arrays = state_arrays(agent, "in.")
    arrays.update({f"batch.{k}": np.asarray(v) for k, v in batch.items()})

    before = copy.deepcopy(agent)
    with Draws() as draws:
        agent.update({"train": Replay(batch, torch.float32)}, 0)
    assert len(draws.log) == len(DRAWS), [tuple(d.shape) for d in draws.log]
    arrays.update(
        {f"draw.{n}": d.double().numpy() for n, d in zip(DRAWS, draws.log, strict=True)}
    )
    arrays.update(state_arrays(agent, "f32."))

    # Python scalars times tensors (the discount) take the default dtype: float64 for this run.
    double = to_double(before)
    torch.set_default_dtype(torch.float64)
    try:
        with Draws(replay=draws.log, dtype=torch.float64):
            double.update({"train": Replay(batch, torch.float64)}, 0)
    finally:
        torch.set_default_dtype(torch.float32)
    arrays.update(state_arrays(double, "f64."))

    meta = {
        "commit": COMMIT,
        "case": case,
        **settings,
        **TRAIN,
        "width": WIDTH,
        "warmup": WARMUP,
    }
    meta.update({"seed": 0, "machine": platform.node(), "torch": version("torch")})
    np.savez_compressed(
        out / f"tdjepa_{case}.npz", meta=np.asarray(json.dumps(meta)), **arrays
    )
    print(case, len(arrays), "arrays")


if __name__ == "__main__":
    out_dir = pathlib.Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, case_settings in CASES.items():
        record(name, case_settings, out_dir)
