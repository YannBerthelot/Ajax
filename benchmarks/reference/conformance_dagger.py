"""DAgger's fit, imitation's behaviour cloning, recorded for the conformance check
(tests/conformance/test_dagger_imitation.py).

usage: python conformance_dagger.py ENV_ID OUT_DIR   (in envs/imitation: imitation at e5ef188)

Imports nothing from Ajax. DAgger's update in the reference (imitation's DAggerTrainer.extend_and_update)
hands the aggregated rows to its behaviour cloner and trains it for 4 epochs (dagger.py:455-497,
DEFAULT_N_EPOCHS): ``bc.BC`` at its defaults (FeedForward32Policy, Adam at 1e-3, batches of 32,
ent_weight 1e-3, l2_weight 0), ``set_demonstrations`` then ``train(n_epochs=4)``, run unmodified. The
rows are ROUND_ROWS steps per round of uniform random actions on a gymnasium task, labelled by a fixed
expert (EXPERTS), the second round's set holding the first's: its fit starts from the first's policy
and Adam, as the reference's one optimiser carries over. Each epoch's order is the DataLoader's
``torch.randperm``, recorded while the fit runs; the fit is then run again from the same state in
float64 (policy, Adam state and rows cast, SB3's float32 cast of box observations skipped) with the
same orders, the float32 rounding the check tolerates. One .npz per round: ``in.*`` (the policy and its Adam), ``rows.obs``, ``rows.acts``,
``perm`` (epochs x rows), ``f32.*`` and ``f64.*``, and ``versions.json``.
"""

import contextlib
import copy
import importlib.metadata
import json
import pathlib
import platform
import sys

import gymnasium as gym
import numpy as np
import torch
from imitation.algorithms import bc
from imitation.data import types
from stable_baselines3.common import policies

ROUNDS, ROUND_ROWS, EPOCHS, SEED = 2, 500, 4, 0
COMMIT = "e5ef18806c449ca47153b494a02471c5e2ae3a14"
#: A fixed expert per task, its action from the observation: CartPole's pole-angle rule, and
#: MountainCar's push along the velocity.
EXPERTS = {
    "CartPole-v1": lambda o: int(o[2] + 0.5 * o[3] > 0),
    "MountainCarContinuous-v0": lambda o: np.clip([20.0 * o[1]], -1.0, 1.0).astype(
        np.float32
    ),
}


def rows(env_id: str) -> tuple[np.ndarray, np.ndarray]:
    env = gym.make(env_id)
    env.action_space.seed(SEED)
    obs, _ = env.reset(seed=SEED)
    observations, labels = [], []
    for _ in range(ROUNDS * ROUND_ROWS):
        observations.append(obs)
        labels.append(EXPERTS[env_id](obs))
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, _ = env.reset()
    return np.asarray(observations, np.float32), np.asarray(labels)


def transitions(obs: np.ndarray, acts: np.ndarray) -> types.Transitions:
    n = len(obs)
    return types.Transitions(
        obs=obs,
        acts=acts,
        infos=np.array([{}] * n),
        next_obs=obs,
        dones=np.zeros(n, bool),
    )


def state_of(trainer) -> dict:
    out = {
        k: v.detach().double().numpy().copy()
        for k, v in trainer.policy.state_dict().items()
    }
    names = {id(p): n for n, p in trainer.policy.named_parameters()}
    for p, s in trainer.optimizer.state.items():
        for k, v in s.items():
            out[f"opt.{names[id(p)]}.{k}"] = np.asarray(v.detach().double().numpy())
    return out


@contextlib.contextmanager
def wide_observations():
    """SB3's preprocess_obs casts a box's observations to float32 (.float()); the float64 run
    passes them on in their own dtype, the one change it makes."""
    original = policies.preprocess_obs

    def own_dtype(obs, observation_space, normalize_images=True):
        del observation_space, normalize_images
        return obs

    policies.preprocess_obs = own_dtype
    try:
        yield
    finally:
        policies.preprocess_obs = original


@contextlib.contextmanager
def orders(log: list, replay: bool):
    """torch.randperm (the DataLoader's shuffle) logging its orders, or giving the logged ones."""
    original, given = torch.randperm, iter(list(log))

    def randperm(n, *args, **kwargs):
        if replay:
            return torch.as_tensor(next(given))
        perm = original(n, *args, **kwargs)
        log.append(perm.numpy().copy())
        return perm

    torch.randperm = randperm
    try:
        yield
    finally:
        torch.randperm = original


def record(env_id: str, out: pathlib.Path) -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    env = gym.make(env_id)
    trainer = bc.BC(
        observation_space=env.observation_space,
        action_space=env.action_space,
        rng=np.random.default_rng(SEED),
    )
    obs, acts = rows(env_id)
    for r in range(ROUNDS):
        n = (r + 1) * ROUND_ROWS
        arrays = {f"in.{k}": v for k, v in state_of(trainer).items()}
        before = [
            copy.deepcopy(x.state_dict()) for x in (trainer.policy, trainer.optimizer)
        ]
        log: list = []
        trainer.set_demonstrations(transitions(obs[:n], acts[:n]))
        with orders(log, replay=False):
            trainer.train(n_epochs=EPOCHS)
        f32 = state_of(trainer)
        after = [
            copy.deepcopy(x.state_dict()) for x in (trainer.policy, trainer.optimizer)
        ]
        # The same fit in float64, from the same state, on the same orders.
        for x, s in zip((trainer.policy, trainer.optimizer), before, strict=True):
            x.load_state_dict(s)
        trainer.policy.double()
        for s in trainer.optimizer.state.values():
            for k, v in s.items():
                if k != "step":
                    s[k] = v.double()
        wide = acts[:n].astype(np.float64) if acts.dtype.kind == "f" else acts[:n]
        trainer.set_demonstrations(transitions(obs[:n].astype(np.float64), wide))
        with orders(log, replay=True), wide_observations():
            trainer.train(n_epochs=EPOCHS)
        f64 = state_of(trainer)
        trainer.policy.float()
        for x, s in zip((trainer.policy, trainer.optimizer), after, strict=True):
            x.load_state_dict(s)
        arrays |= {f"f32.{k}": v for k, v in f32.items()}
        arrays |= {f"f64.{k}": v for k, v in f64.items()}
        # Before its first step a torch Adam holds no state: its moments and count are zeros.
        arrays |= {
            f"in.{k}": np.zeros_like(v)
            for k, v in f32.items()
            if f"in.{k}" not in arrays
        }
        # RandomSampler draws each epoch's order, then a remainder's (num_samples % n, here 0 rows).
        assert len(log) == 2 * EPOCHS, len(log)
        epochs = np.stack(log[::2])
        arrays |= {"rows.obs": obs[:n], "rows.acts": acts[:n], "perm": epochs}
        np.savez(out / f"{env_id}_{r}.npz", **arrays)
    libs = ("imitation", "stable-baselines3", "torch", "numpy", "gymnasium")
    versions = {lib: importlib.metadata.version(lib) for lib in libs}
    versions |= {"python": platform.python_version(), "imitation_commit": COMMIT}
    (out / "versions.json").write_text(json.dumps(versions))


if __name__ == "__main__":
    record(sys.argv[1], pathlib.Path(sys.argv[2]))
