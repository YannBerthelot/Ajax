"""ExORL's exploratory datasets as transition datasets.

ExORL (Yarats, Brandfonbrener, Liu, Laskin, Abbeel, Lazaric and Pinto,
"Don't Change the Algorithm, Change the Data", arXiv 2201.13425;
``denisyarats/exorl``, MIT) recorded unsupervised agents exploring DeepMind
Control domains. Each episode is one ``.npz`` file of ``T + 1`` time steps::

    observation [T + 1, O]   the observation at each step
    action      [T + 1, A]   the action that led to each step (step 0's is 0)
    reward      [T + 1, 1]   the reward on reaching each step (step 0's is 0)
    discount    [T + 1, 1]   0 where the episode terminated, else 1
    physics     [T + 1, P]   the simulator state at each step

so step ``t``'s transition is ``(observation[t], action[t + 1],
observation[t + 1])``, as ExORL's own loader and TD-JEPA's read it
(``facebookresearch/td_jepa@840a745``, ``data_loading/base.py:28-61``).

The files sit in ``<domain>/<algorithm>/buffer`` once ``rnd.zip`` (say) is
extracted. :func:`load` reads the first ``n_episodes`` in file-name order:
TD-JEPA reads the first 5,000 of a directory listing, whose order is the
file system's and can differ from name order; a comparison with TD-JEPA's
code should give both the same files, for example by sorting the listing on
TD-JEPA's side too.
:func:`relabel` computes a task's rewards from the recorded ``physics``, for
:func:`load` to train on that task (``ajax.environments.dmc``'s tasks).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np

from ajax.buffers.dataset import TransitionDataset


def episode_files(
    folder: Union[str, Path], n_episodes: Optional[int] = None
) -> list[Path]:
    """The first ``n_episodes`` episode files of ``folder`` (all with None),
    in file-name order; raises ``FileNotFoundError`` on a folder without
    any."""
    files = sorted(Path(folder).expanduser().glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no episode files (*.npz) in {folder}")
    return files if n_episodes is None else files[:n_episodes]


def load(
    folder: Union[str, Path],
    n_episodes: Optional[int] = None,
    rewards: Optional[np.ndarray] = None,
    gamma: float = 0.99,
    env: str = "exorl",
) -> TransitionDataset:
    """The transitions of ``folder``'s first ``n_episodes`` episodes.

    ``rewards`` (``[n_episodes, T]``, an episode's row per file in
    :func:`episode_files`' order) replaces the recorded rewards, which are
    those of the task ExORL collected on: a task's rewards computed from the
    recorded ``physics`` (relabelled), say. Each episode's last transition
    ends it, at a time limit unless the episode terminated there.
    """
    files = episode_files(folder, n_episodes)
    if rewards is not None and len(rewards) < len(files):
        raise ValueError(f"{len(rewards)} episodes of rewards for {len(files)} files")
    columns: dict[str, list] = {
        k: [] for k in ("obs", "action", "reward", "next_obs", "ends")
    }
    for index, file in enumerate(files):
        with np.load(file) as episode:
            observation = episode["observation"]
            columns["obs"].append(observation[:-1])
            columns["next_obs"].append(observation[1:])
            columns["action"].append(episode["action"][1:])
            reward = episode["reward"][1:, 0] if rewards is None else rewards[index]
            columns["reward"].append(np.asarray(reward, np.float32))
            columns["ends"].append(episode["discount"][1:, 0] == 0)
    terminated = np.concatenate(columns["ends"])
    truncated = np.zeros_like(terminated)
    lengths = np.cumsum([len(r) for r in columns["reward"]])
    truncated[lengths - 1] = ~terminated[lengths - 1]
    return TransitionDataset(
        obs=np.concatenate(columns["obs"]),
        action=np.concatenate(columns["action"]),
        reward=np.concatenate(columns["reward"]),
        terminated=terminated,
        truncated=truncated,
        next_obs=np.concatenate(columns["next_obs"]),
        gamma=gamma,
        env=env,
    )


def relabel(
    folder: Union[str, Path], domain: str, task: str, n_episodes: Optional[int] = None
) -> np.ndarray:
    """``task``'s rewards for :func:`load`'s ``rewards``: ``[n_episodes, T]``,
    each episode's computed from its recorded ``physics`` at the steps its
    transitions reach (:func:`ajax.environments.dmc.rewards_at`, ExORL's own
    relabelling). ``domain`` and ``task`` name one of
    ``ajax.environments.dmc.TASKS``. Needs MuJoCo (``ajax-rl[gymnasium]``)."""
    from ajax.environments.dmc import rewards_at

    states, lengths = [], []
    for file in episode_files(folder, n_episodes):
        with np.load(file) as episode:
            states.append(episode["physics"][1:])
            lengths.append(len(states[-1]))
    rewards = rewards_at(domain, task, np.concatenate(states))
    return np.stack(np.split(rewards, np.cumsum(lengths)[:-1]))


__all__ = ["episode_files", "load", "relabel"]
