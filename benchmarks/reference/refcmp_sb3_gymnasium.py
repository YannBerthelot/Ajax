"""Stable-Baselines3 on Gymnasium's own MuJoCo environments, as RL Baselines3 Zoo trains it.

usage: python refcmp_sb3_gymnasium.py NAME reference FIRST_SEED N_SEEDS (refcmp_worker)

Imports nothing from Ajax. The spec's ``reference_config`` holds Zoo's hyperparameters; its
harness keys (:data:`HARNESS`) say how to build the env and the policy. As the Zoo does, the
training env is ``make_vec_env`` (Monitor inside) under ``VecNormalize`` when ``normalize`` is
set, and the evaluation env a copy that reads the training statistics (synchronised before
each evaluation) and leaves the rewards raw. One thread per process: run one per seed.
"""

import os

#: reference_config's keys that build the env and the policy, not SB3's constructor.
HARNESS = (
    "env",
    "normalize",
    "n_envs",
    "net_arch",
    "activation",
    "log_std_init",
    "ortho_init",
)
POLICY = ("net_arch", "log_std_init", "ortho_init")


def split_config(config: dict) -> tuple[dict, dict]:
    """``(constructor keywords, harness settings)`` of a ``reference_config``."""
    kwargs = {k: v for k, v in config.items() if k not in HARNESS}
    harness = {k: v for k, v in config.items() if k in HARNESS}
    return kwargs, harness


def policy_kwargs(harness: dict) -> dict:
    import torch

    kwargs = {k: harness[k] for k in POLICY if k in harness}
    if "activation" in harness:
        kwargs["activation_fn"] = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}[
            harness["activation"]
        ]
    return kwargs


def make_env(harness: dict, seed: int, gamma: float, training: bool):
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import VecNormalize

    task = harness["env"].removeprefix("gymnasium:")
    env = make_vec_env(
        task, n_envs=harness.get("n_envs", 1) if training else 1, seed=seed
    )
    if not harness.get("normalize"):
        return env
    # The Zoo's VecNormalize: its defaults (clip 10, epsilon 1e-8), the agent's gamma.
    if training:
        return VecNormalize(env, gamma=gamma)
    return VecNormalize(env, gamma=gamma, training=False, norm_reward=False)


def run(spec, seeds: list) -> list:
    import stable_baselines3
    import torch
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.evaluation import evaluate_policy
    from stable_baselines3.common.vec_env import sync_envs_normalization

    torch.set_num_threads(1)

    class Evaluate(BaseCallback):
        """refcmp_sb3's schedule: every ``eval_every`` env steps at the start of a rollout,
        inside one ``learn`` call; the caller evaluates the end of the run."""

        def __init__(self, env):
            super().__init__()
            self.env, self.curve = env, []

        def _on_rollout_start(self) -> None:
            n = self.num_timesteps
            if 0 < n < spec.n_timesteps and n % spec.eval_every == 0:
                self.evaluate()

        def _on_step(self) -> bool:
            return True

        def evaluate(self) -> None:
            if self.model.get_vec_normalize_env() is not None:
                sync_envs_normalization(self.model.get_env(), self.env)
            mean, _ = evaluate_policy(
                self.model, self.env, spec.n_eval_episodes, deterministic=True
            )
            self.curve.append(float(mean))

    curve = []
    for seed in seeds:
        kwargs, harness = split_config(spec.reference_config)
        gamma = kwargs.get("gamma", 0.99)
        model = getattr(stable_baselines3, spec.agent)(
            "MlpPolicy",
            make_env(harness, seed, gamma, training=True),
            seed=seed,
            device="cpu",
            policy_kwargs=policy_kwargs(harness),
            **kwargs,
        )
        callback = Evaluate(make_env(harness, 10_000 + seed, gamma, training=False))
        model.learn(spec.n_timesteps, callback=callback)
        callback.evaluate()
        curve.append(callback.curve)
    return curve


def config(spec) -> dict:
    """The constructor's resolved keywords and the harness's settings."""
    import stable_baselines3
    from refcmp_worker import resolved

    kwargs, harness = split_config(spec.reference_config)
    return {
        **resolved(getattr(stable_baselines3, spec.agent).__init__, kwargs),
        **harness,
    }


if __name__ == "__main__":
    # Before torch and numpy load: one thread each, so that seeds run side by side.
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    # No GPU: torch's Adam opens a CUDA context even for CPU tensors (torch 2.13), one per
    # process on a GPU other jobs may fill.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from refcmp_worker import main

    main(
        lambda spec, _, seeds: run(spec, seeds),
        lambda spec, _: config(spec),
        ("stable-baselines3", "torch", "gymnasium", "mujoco"),
    )
