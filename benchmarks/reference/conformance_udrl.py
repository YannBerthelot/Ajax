"""Srivastava et al.'s LunarLander notebook, Ajax UDRL's reference, recorded for the conformance
check (tests/conformance/test_udrl_notebook.py).

usage: python conformance_udrl.py NOTEBOOK.ipynb OUT_DIR
       (Python 3.8, torch 1.4.0 CPU, numpy 1.18.1, sortedcontainers: the notebook's own pins)

The notebook is the authors' Colab (UDRL-demo.ipynb), which the paper links (arXiv:1912.02877v2,
Sec. 3): https://colab.research.google.com/drive/1ynS9g7YzFpNSwhva2_RDKYLjyGckCA8H, downloaded
2026-12-01 with

    curl -L -o udrl_lunarlander.ipynb \\
        "https://drive.google.com/uc?export=download&id=1ynS9g7YzFpNSwhva2_RDKYLjyGckCA8H"

It states no license, so it is not vendored: this script checks the file's SHA-256 and runs its
replay utilities and behaviour function (its second and third code cells, Episode to
FastWeightLayer) unchanged, on its Config's LunarLander values. Imports nothing from Ajax.

torch.manual_seed(0) builds the behaviour function (ProductNetwork, bilinear), and Adam at the
Config's learning rate takes three updates, each on a batch of its own: states N(0, 1), desired
returns uniform in [-150, 450) (beyond the 300 the notebook clips at), horizons whole in
[0, 400] (0 below its floor at 1), actions uniform among the 4. ``udrl.npz`` keeps the
parameters before the first update (``in.*``, torch's names and layouts) and after update k
(``out{k}.*``), each batch (``batch{k}.*``), each update's loss (``loss{k}``) and the first
batch's action scores before training (``scores0``); versions.json the libraries.
"""

import hashlib
import json
import pathlib
import platform
import sys

import numpy as np

SHA256 = "84809088d62f8c866c89af7b20123713a5185575d75d9fbd0d7fca7ac084aa4c"
#: The notebook's code cells to run: its replay utilities and behaviour function.
CELLS = (5, 7)
ROWS, UPDATES = 64, 3


class Config:
    """The notebook's Config, its LunarLander values (only those the behaviour function reads)."""

    n_state, n_action, env_max_return = 8, 4, 300
    net_option, net_arch, action_type, activation = (
        "bilinear",
        (64, 128, 128),
        "discrete",
        "relu",
    )
    return_scale, horizon_scale = 0.015, 0.03
    learning_rate = 0.0008709635899560805


def notebook_namespace(path: pathlib.Path) -> dict:
    """The notebook's cells CELLS run in one namespace, after checking its hash."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise SystemExit(f"{path} is not the notebook recorded (SHA-256 {SHA256})")
    cells = json.loads(raw)["cells"]
    namespace: dict = {"__name__": "udrl_notebook"}
    for index in CELLS:
        exec(
            compile("".join(cells[index]["source"]), f"cell{index}", "exec"), namespace
        )
    return namespace


def batch(rng: np.random.RandomState) -> dict:
    return {
        "states": rng.normal(size=(ROWS, Config.n_state)).astype(np.float32),
        "desired_returns": rng.uniform(-150, 450, size=(ROWS, 1)).astype(np.float32),
        "horizons": rng.randint(0, 401, size=(ROWS, 1)).astype(np.float32),
        "actions": rng.randint(0, Config.n_action, size=ROWS).astype(np.int64),
    }


def main(notebook: str, out_dir: str) -> None:
    import torch

    names = notebook_namespace(pathlib.Path(notebook))
    torch.manual_seed(0)
    behavior = names["make_behavior_fn"](
        Config, np.random.RandomState(0), torch.device("cpu")
    )
    optimizer = torch.optim.Adam(behavior.parameters(), lr=Config.learning_rate)
    rng = np.random.RandomState(1)

    def parameters(prefix: str) -> dict:
        return {
            f"{prefix}.{k}": v.detach().numpy().copy()
            for k, v in behavior.state_dict().items()
        }

    out = parameters("in")
    for k in range(UPDATES):
        rows = batch(rng)
        out.update({f"batch{k}.{name}": value for name, value in rows.items()})
        if k == 0:
            with torch.no_grad():
                scores = behavior(
                    rows["states"], rows["desired_returns"], rows["horizons"]
                )
            out["scores0"] = scores.numpy()
        optimizer.zero_grad()
        loss = behavior.loss(
            rows["states"], rows["desired_returns"], rows["horizons"], rows["actions"]
        )
        loss.backward()
        optimizer.step()
        out[f"loss{k}"] = np.asarray(loss.item(), np.float32)
        out.update(parameters(f"out{k}"))
    target = pathlib.Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    np.savez(target / "udrl.npz", **out)
    versions = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    versions["notebook_sha256"] = SHA256
    (target / "versions.json").write_text(json.dumps(versions) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
