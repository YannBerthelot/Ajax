"""The PyTorch originals' records (benchmarks/reference/conformance_*.py), and Ajax's update compared
with them: what their conformance tests share.

A recorder writes, per recorded state, ``in.*`` (the state), the update's own draws, and the state
after one update from it in float32 and in float64 (``f32.*``, ``f64.*``), whose difference is the
rounding the check tolerates. CI keeps the records while the vendored originals, the recorders and the
recorders' env locks stay the same (``AJAX_CONFORMANCE_RECORDS``, under a cache key that hashes them);
unset, every session records them. Each original's records carry a hash of their own inputs
(:func:`inputs_hash`): on a cache miss CI restores the last records and only the originals whose
inputs changed record again. The originals CI cannot run (benchmarks/reference/envs/torch14:
torch 1.4 has no arm64 wheels) are recorded locally and their records committed
(tests/conformance/records, :func:`committed`).
"""

import hashlib
import os
import pathlib
import re
import subprocess

import numpy as np
from refcmp_protocol import subproject_env

from tests.conformance import submaps

REPO = pathlib.Path(__file__).parents[2]
KEPT = os.environ.get("AJAX_CONFORMANCE_RECORDS")
TORCH_ENV = "benchmarks/reference/envs/torch"  # CPU-only PyTorch, gymnax, jax
CROSSQ_ENV = "benchmarks/reference/envs/crossq"  # the authors' own jax, flax and SB3
ASAC_ENV = "benchmarks/reference/envs/asac"  # BobMak/asac's pins: stable-baselines3 2.4, gymnasium 1.0
CLEANRL_ENV = "benchmarks/reference/envs/cleanrl"  # CleanRL's gymnasium 0.29, jax, flax
SPINUP_ENV = (
    "benchmarks/reference/envs/spinup"  # Spinning Up's VPG: CPU-only torch, gymnax
)
IMITATION_ENV = "benchmarks/reference/envs/imitation"  # imitation at e5ef188, SB3 2.2
JAX_OFFLINE_ENV = (
    "benchmarks/reference/envs/jax_offline"  # ReBRAC's and Cal-QL's jax, flax
)


def inputs_hash(recorder: str, project: str, root: pathlib.Path = REPO) -> str:
    """What a recorder's records depend on: the script, the helper modules of
    benchmarks/reference it imports (and theirs), the vendored originals it
    names and its env's lock. One key over every original's inputs re-recorded
    all eleven when one changed (Conformance went from 7 to
    16 min)."""
    ref = root / "benchmarks" / "reference"
    files, todo = [], [ref / recorder]
    while todo:
        path = todo.pop()
        if path in files:
            continue
        files.append(path)
        text = path.read_text()
        for helper in sorted(ref.glob("*.py")):
            if re.search(rf"^\s*(from|import) {helper.stem}\b", text, re.M):
                todo.append(helper)
    script = (ref / recorder).read_text()
    for vendor in sorted(p for p in (ref / "vendor").iterdir() if p.name in script):
        files += sorted(p for p in vendor.rglob("*") if p.is_file())
    digest = hashlib.sha256()
    for path in [*files, root / project / "uv.lock"]:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def recorded(
    name: str,
    recorder: str,
    envs: tuple[str, ...],
    scratch: pathlib.Path,
    project: str = TORCH_ENV,
) -> pathlib.Path:
    """``recorder``'s records (benchmarks/reference/) on ``envs``: CI's kept ones when whole, else
    recorded now in ``project``'s env, under the kept directory or else in ``scratch``."""
    out = REPO / KEPT / name if KEPT else scratch
    marker = out / "envs"  # written last: unfinished records are never taken
    made_from = " ".join([*envs, inputs_hash(recorder, project)])
    if marker.is_file() and marker.read_text() == made_from:
        return out
    for env_id in envs:
        script = f"benchmarks/reference/{recorder}"
        command = ["uv", "run", "--project", project, "--locked", "python", script]
        cpu = subproject_env(
            REPO / project, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES=""
        )
        subprocess.run([*command, env_id, str(out)], cwd=REPO, env=cpu, check=True)
    marker.write_text(made_from)
    return out


def committed(name: str) -> pathlib.Path:
    """The committed records of ``name`` (its recorder's docstring says how to remake them)."""
    out = REPO / "tests" / "conformance" / "records" / name
    assert any(out.glob("*.npz")), f"no committed records in {out}"
    return out


def reports(records: pathlib.Path, ours: dict, env_id: str, update: dict) -> list:
    """Per record of ``env_id``, ``update``'s state (by record name, in the original's names) against
    the original's float32 one, on the change from ``in.``, within 10 times the two sides' float32
    rounding (``ours``: Ajax's float32 and float64 runs, :func:`submaps.rounding_null`)."""
    out = []
    for path in sorted(records.glob(f"{env_id}_*.npz")):
        ref = dict(np.load(path))
        a32, a64, new = (d[path.stem] for d in (ours["f32"], ours["f64"], update))
        old = {k: ref[f"in.{k}"] for k in a32}
        r32 = {k: ref[f"f32.{k}"] for k in a32}
        nulls = submaps.rounding_null(
            (r32, {k: ref[f"f64.{k}"] for k in a32}), (a32, a64), old=old
        )
        out.append(submaps.compare(new, r32, nulls, old=old, context=path.stem))
    assert out, f"no record for {env_id}"
    return out
