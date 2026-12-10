"""Spinning Up's VPG update, recorded for the conformance check (tests/conformance/test_reinforce_spinup.py).

usage: python conformance_reinforce.py ENV_ID OUT_DIR   (in envs/spinup: CPU-only PyTorch, gymnax, jax)

Imports nothing from Ajax. ``vpg()`` (vendor/openai_spinningup) runs unmodified with refcmp_spinup's
single-process stand-ins, on the gymnax task Ajax trains on, at its defaults but for STEPS steps an
epoch and max_ep_len the task's own time limit, so that vpg bootstraps where the task cuts an episode
(Ajax's truncation) and not where it ends one. Its update is the closure ``update`` inside ``vpg``,
which starts by calling ``buf.get()``: wrapped, ``get`` records the state (both networks, both Adams)
from ``vpg``'s frame and the epoch's rollout as the env stepped it (the buffer's observations,
actions, rewards and log-probabilities; the env's next observations, terminations and time limits),
then runs the same ``update`` once in float64 (the networks, the Adams' moments and the batch cast,
the state restored after), and hands the float32 batch to the real update, whose result the logger's
``dump_tabular`` (called after it) records. One .npz per epoch: ``in.*``, ``rollout.*``, ``f32.*``,
``f64.*``, and ``versions.json``.
"""

import copy
import importlib.metadata
import importlib.util
import json
import pathlib
import platform
import sys
import types

import numpy as np
import refcmp_spinup
import torch

STEPS, EPOCHS, SEED = 500, 2, 0
COMMIT = "038665d"


class LoggedEnv(refcmp_spinup.OldGymEnv):
    """OldGymEnv, also logging each step's next observation, termination and time limit."""

    def __init__(self, env_id: str, seed: int):
        super().__init__(env_id, seed)
        self.log: list = []

    def step(self, action):
        _, self.state, reward, term, trunc, info = self.env.step(
            self._next_key(), self.state, action, self.params
        )
        final = np.asarray(info["final_observation"])
        self.log.append((final, bool(term), bool(trunc)))
        return final, float(reward), bool(term) or bool(trunc), {}


def state_of(ac, pi_optimizer, vf_optimizer) -> dict:
    out = {k: v.detach().double().numpy().copy() for k, v in ac.state_dict().items()}
    for prefix, module, opt in (
        ("opt.pi", ac.pi, pi_optimizer),
        ("opt.v", ac.v, vf_optimizer),
    ):
        for name, p in module.named_parameters():
            for k, v in opt.state.get(p, {}).items():
                out[f"{prefix}.{name}.{k}"] = np.asarray(v.detach().double().numpy())
    return out


def recording(buffer_class, env: LoggedEnv, records: list) -> None:
    """Wrap buffer_class.get to record each epoch's state, rollout and float64 update."""
    get, replaying = buffer_class.get, [None]

    def wrapped(self):
        if replaying[0] is not None:
            return replaying[0]
        frame = sys._getframe(1).f_back  # update's caller: vpg's own frame
        ac, pi_opt, vf_opt, update = (
            frame.f_locals[k] for k in ("ac", "pi_optimizer", "vf_optimizer", "update")
        )
        size = self.ptr
        rollout = {
            "obs": self.obs_buf[:size].copy(),
            "action": self.act_buf[:size].copy(),
            "reward": self.rew_buf[:size].copy(),
            "log_prob": self.logp_buf[:size].copy(),
        }
        steps = env.log[-size:]
        rollout["next_obs"] = np.stack([s[0] for s in steps]).astype(np.float32)
        rollout["terminated"] = np.asarray([s[1] for s in steps])
        rollout["truncated"] = np.asarray([s[2] for s in steps])
        data = get(self)
        record = {"in": state_of(ac, pi_opt, vf_opt), "rollout": rollout}
        saved = [copy.deepcopy(x.state_dict()) for x in (ac, pi_opt, vf_opt)]
        ac.double()
        for opt in (pi_opt, vf_opt):
            for state in opt.state.values():
                for k, v in state.items():
                    if k != "step":
                        state[k] = v.double()
        replaying[0] = {k: v.double() for k, v in data.items()}
        try:
            update()
        finally:
            replaying[0] = None
        record["f64"] = state_of(ac, pi_opt, vf_opt)
        ac.float()
        for x, s in zip((ac, pi_opt, vf_opt), saved, strict=True):
            x.load_state_dict(s)
        record["state"] = (ac, pi_opt, vf_opt)
        records.append(record)
        return data

    buffer_class.get = wrapped


def record(env_id: str, out: pathlib.Path) -> None:
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    spec = types.SimpleNamespace(
        reference_config={"steps_per_epoch": STEPS},
        eval_every=10**12,
        n_eval_episodes=0,
    )
    env = LoggedEnv(env_id, SEED)
    refcmp_spinup.install_stand_ins([], env, spec)
    modules = {}
    for name, path in (("spinup.algos.pytorch.vpg.core", "core.py"), ("vpg", "vpg.py")):
        loader = importlib.util.spec_from_file_location(
            name, refcmp_spinup.VENDOR / path
        )
        modules[name] = importlib.util.module_from_spec(loader)
        sys.modules[name] = modules[name]
        loader.loader.exec_module(modules[name])
    records: list = []
    recording(modules["vpg"].VPGBuffer, env, records)
    logger = sys.modules["spinup.utils.logx"].EpochLogger
    dump = logger.dump_tabular

    def after_update(self):  # vpg logs once an epoch, after its update
        r = records[-1]
        r["f32"] = state_of(*r.pop("state"))
        dump(self)

    logger.dump_tabular = after_update
    modules["vpg"].vpg(
        lambda: env,
        seed=SEED,
        steps_per_epoch=STEPS,
        epochs=EPOCHS,
        max_ep_len=int(env.params.max_steps_in_episode),
        save_freq=EPOCHS,
    )
    for epoch, r in enumerate(records):
        # Before its first step a torch Adam holds no state: its moments and count are zeros.
        r["in"] |= {
            k: np.zeros_like(v) for k, v in r["f32"].items() if k not in r["in"]
        }
        arrays = {
            f"{side}.{k}": v
            for side in ("in", "rollout", "f32", "f64")
            for k, v in r[side].items()
        }
        np.savez(out / f"{env_id}_{epoch}.npz", **arrays)
    libs = ("torch", "numpy", "jax", "gymnax")
    versions = {lib: importlib.metadata.version(lib) for lib in libs}
    versions |= {"python": platform.python_version(), "openai_spinningup": COMMIT}
    (out / "versions.json").write_text(json.dumps(versions))


if __name__ == "__main__":
    record(sys.argv[1], pathlib.Path(sys.argv[2]))
