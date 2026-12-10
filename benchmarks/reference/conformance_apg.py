"""buswayne/in-context-controller's closed-loop update, recorded for APG's conformance check
(tests/conformance/test_apg_original.py).

usage, from the repository root (on bob, through ``lab run``):
    uv run --project benchmarks/reference/envs/torch --locked python benchmarks/reference/conformance_apg.py CLONE OUT_DIR

CLONE is a checkout of buswayne/in-context-controller at COMMIT. The repository has no licence, so it
is not vendored: its records are committed instead (tests/conformance/records). Imports nothing from
Ajax. train_onestep_lin_CL.py's main, scratch branch (its pretrained branch reads a pickled checkpoint),
runs at its defaults but SETTINGS (a 50-step sequence and a narrow, shallow GPT, so that the records can
be committed): LinearCLDataset, GPTClosedLoop with the PID output layer, configure_optimizers' AdamW,
MSELoss, its warmup-cosine rate on the first parameter group, and its own ``train`` and ``validate``
each iteration. Recorder seams: matplotlib and tqdm, which only plot and print, are stubbed;
control_torch.normalize's default device, "cuda" (tf2ss passes none), is the CPU; the starting state's
position embeddings (wpe) and PID integral gain are zero (Ajax has relative positions instead, and clips
its action to [-1, 1], which the all-ones integral gain soon exceeds: see the test); the batch ``train``
draws is kept, and the
same update is run aside in float64 on it, GPTClosedLoop.forward's float32 buffers made float64. One
.npz per record: ``in.*`` (the model and AdamW), ``batch.*`` (the plant G, r, y_d), ``model.*`` (the
reference model M), ``lr`` (the first group's), ``u_max`` (the largest control applied), ``f32.*`` and
``f64.*``, and ``versions.json``.
"""

import copy
import importlib.machinery
import json
import pathlib
import platform
import sys
import types

import numpy as np
import torch

COMMIT = "7eb094ce17411d6cea1557c168c28c10092012d4"
RECORDS = (0, 1)
#: train_onestep_lin_CL.py's arguments but the sizes (theirs: seq_len 500, n_layer 8, n_embd 32).
SETTINGS = {
    "seq_len": 50,
    "n_layer": 2,
    "n_head": 2,
    "n_embd": 16,
    "lr": 5e-4,
    "warmup_iters": 5_000,
}
MAX_ITERS, SEED, TS = 1_000_000, 42, 0.01


def stub(name: str, **attributes) -> None:
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(
        name, None
    )  # torch's import scan
    sys.modules[name].__dict__.update(attributes)


def passthrough(iterable, *_, **__):
    """tqdm without the bar."""
    return iterable


def state_of(model, optimizer) -> dict:
    out = {k: v.detach().double().numpy().copy() for k, v in model.state_dict().items()}
    names = {id(p): n for n, p in model.named_parameters()}
    for p, s in optimizer.state.items():
        for k, v in s.items():
            out[f"opt.{names[id(p)]}.{k}"] = np.asarray(v.detach().double().numpy())
    return out


def zero_seams(model) -> None:
    gpt = model.gpt_model
    with torch.no_grad():
        gpt.transformer.wpe.weight.zero_()
        gpt.integral_coefficient.zero_()


def wide_update(module, model, optimizer, batch) -> dict:
    """``train``'s body on ``batch`` in float64, from the current state, which is left as it was."""
    saved = [copy.deepcopy(x.state_dict()) for x in (model, optimizer)]
    model.double()
    for s in optimizer.state.values():
        for k, v in s.items():
            if k != "step":
                s[k] = v.double()
    G, r, y_d = (
        tuple(g.double() for g in batch[0]),
        batch[1].double(),
        batch[2].double(),
    )
    module.torch = types.SimpleNamespace(**{**vars(torch), "float32": torch.float64})
    try:
        optimizer.zero_grad()
        loss = torch.nn.MSELoss()(model(G, r), y_d)
        loss.backward()
        optimizer.step()
        out = state_of(model, optimizer)
    finally:
        module.torch = torch
        model.float()
        for x, s in zip((model, optimizer), saved, strict=True):
            x.load_state_dict(s)
    return out


def main(clone: pathlib.Path, out: pathlib.Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    stub("matplotlib.pyplot")
    stub("matplotlib", pyplot=sys.modules["matplotlib.pyplot"])
    stub("tqdm", tqdm=passthrough)
    sys.path.insert(0, str(clone))
    import control_torch
    import dataset_CL
    import train_onestep_lin_CL as script
    import transformer_onestep_CL
    from transformer_onestep import GPTConfig, warmup_cosine_lr

    # normalize defaults to device "cuda" and tf2ss calls it with none: on a CPU, the CPU.
    control_torch.normalize.__defaults__ = ("cpu",)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(1)
    train_ds = dataset_CL.LinearCLDataset(seq_len=SETTINGS["seq_len"], ts=TS, seed=SEED)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=1)
    val_ds = dataset_CL.LinearCLDataset(seq_len=SETTINGS["seq_len"], ts=TS, seed=SEED)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=1)
    model_args = {
        "n_layer": SETTINGS["n_layer"],
        "n_head": SETTINGS["n_head"],
        "n_embd": SETTINGS["n_embd"],
        "n_x": 2,
        "n_y": 1,
        "n_u": 1,
        "block_size": SETTINGS["seq_len"],
        "bias": False,
        "dropout": 0.0,
        "use_p": True,
        "use_i": True,
        "use_d": True,
    }  # main()'s model_args at the script's defaults
    model = transformer_onestep_CL.GPTClosedLoop(GPTConfig(**model_args))
    optimizer = model.configure_optimizers(0.0, SETTINGS["lr"], (0.9, 0.95), "cpu")
    criterion = torch.nn.MSELoss()
    zero_seams(model)

    drawn: list = []
    getitem = dataset_CL.LinearCLDataset.__getitem__

    def keep(self, index):
        item = getitem(self, index)
        if self is train_ds:
            drawn.append(item)
        return item

    dataset_CL.LinearCLDataset.__getitem__ = keep
    u_max = [0.0]

    def largest_control(_, __, pred):
        u_max[0] = max(u_max[0], float(pred[:, -1].detach().abs().max()))

    model.gpt_model.register_forward_hook(largest_control)
    for epoch in range(max(RECORDS) + 1):
        lr = warmup_cosine_lr(
            epoch,
            lr=SETTINGS["lr"],
            min_lr=SETTINGS["lr"] / 10.0,
            warmup_iters=SETTINGS["warmup_iters"],
            lr_decay_iters=MAX_ITERS,
        )
        optimizer.param_groups[0]["lr"] = lr
        if epoch in RECORDS:
            arrays = {f"in.{k}": v for k, v in state_of(model, optimizer).items()}
            u_max[0] = 0.0
        script.train(model, train_dl, criterion, optimizer, "cpu")
        if epoch in RECORDS:
            item = drawn[-1]
            batch = (tuple(g[None] for g in item[0]), item[1][None], item[2][None])
            f32 = state_of(model, optimizer)
            arrays |= {"u_max": np.asarray(u_max[0]), "lr": np.asarray(lr)}
            arrays |= {f"f32.{k}": v for k, v in f32.items()}
            # Before its first step AdamW holds no state: its moments and steps are zeros.
            arrays |= {
                f"in.{k}": np.zeros_like(v)
                for k, v in f32.items()
                if f"in.{k}" not in arrays
            }
            for name, x in zip("ABCD", item[0], strict=True):
                arrays[f"batch.{name}"] = x.numpy().astype(np.float64)
            arrays["batch.r"], arrays["batch.y_d"] = (
                x.numpy().astype(np.float64) for x in item[1:]
            )
            for name, x in zip("ABCD", train_ds.M, strict=True):
                arrays[f"model.{name}"] = x.numpy().astype(np.float64)
            # The float64 run restarts from the record's state.
            current = [copy.deepcopy(x.state_dict()) for x in (model, optimizer)]
            restore_in(model, optimizer, arrays)
            arrays |= {
                f"f64.{k}": v
                for k, v in wide_update(
                    transformer_onestep_CL, model, optimizer, batch
                ).items()
            }
            for x, s in zip((model, optimizer), current, strict=True):
                x.load_state_dict(s)
            np.savez_compressed(out / f"apg_{epoch}.npz", **arrays)
        script.validate(model, val_dl, criterion, "cpu")
    versions = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
    }
    (out / "versions.json").write_text(
        json.dumps(versions | {"buswayne_in_context_controller": COMMIT})
    )


def restore_in(model, optimizer, arrays: dict) -> None:
    """Load the record's ``in.`` state back: parameters, and AdamW's moments where it had any."""
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(torch.as_tensor(arrays[f"in.{name}"], dtype=p.dtype))
    for name, p in params.items():
        state = optimizer.state.get(p)
        if not state:
            continue
        if not arrays[f"in.opt.{name}.step"].any():
            optimizer.state.pop(p)  # a fresh AdamW: no state yet
            continue
        for k in ("exp_avg", "exp_avg_sq", "step"):
            state[k] = torch.as_tensor(
                arrays[f"in.opt.{name}.{k}"], dtype=state[k].dtype
            )


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
