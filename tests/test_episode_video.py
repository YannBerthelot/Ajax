"""Logging an animated episode of a trained policy next to a run's
evaluations.

Contract (agent.log_episode, ajax.logging.LoggingBackend,
docs/guide/logging.md, "Watching the policy"):
  - agent.log_episode(state, logging_config, step) plays one fresh episode of
    member seed_index's policy, the episode agent.evaluate(state, episodes=1,
    seed=seed) scores for that member, saves it as agent.render does, and
    hands each backend with a log_episode method (run_id, step, path,
    episode_return): the run id is the one train gave that member;
  - the animation has a frame per action: the state at the reset and after
    every step but the ending one, so an episode of n steps has n frames;
  - TensorBoardBackend writes the animation as an image and the return as a
    scalar, both at step, in the run's folder;
  - an environment with no drawing is refused before anything is logged,
    naming draw=, as agent.render refuses it;
  - a state no logged train call produced has no run to log to, and is
    refused;
  - without the package that writes the animation, the error names the
    render extra.
"""

import glob
import os
import sys

import numpy as np
import pytest
from PIL import Image
from tensorboardX.proto import event_pb2

from ajax import PPO
from ajax.logging import LoggingConfig, TensorBoardBackend
from ajax.logging.wandb_logging import iter_tfrecord


class EpisodeRecorder:
    """A backend keeping, in this process, each episode it is handed."""

    def __init__(self):
        self.episodes = []

    def open(self, run):
        pass

    def log(self, run_id, step, metrics):
        pass

    def close(self):
        pass

    def log_episode(self, run_id, step, path, episode_return):
        self.episodes.append((run_id, step, path, episode_return))


def trained(env, folder, backends, seeds=(0, 1)):
    agent = PPO(env, n_envs=2, n_steps=16)
    logging = LoggingConfig(log_frequency=32, backends=backends, folder=str(folder))
    state, _ = agent.train(seed=list(seeds), n_timesteps=32, logging_config=logging)
    return agent, state, logging


def test_the_logged_episode_is_the_one_evaluate_scores(tmp_path):
    """CartPole pays 1 a step, so its return is its length. Catches a run
    id of another member, a frame too many or too few (the video would
    show more or less than the episode the logged score describes), and a
    return that is not evaluate's."""
    recorder = EpisodeRecorder()
    agent, state, logging = trained("CartPole-v1", tmp_path, (recorder,))
    path = agent.log_episode(state, logging, step=32, seed_index=1, seed=3)
    scored = float(agent.evaluate(state, episodes=1, seed=3)[1, 0])
    assert recorder.episodes == [(agent.run_ids[1], 32, path, scored)]
    with Image.open(path) as animation:
        assert animation.format == "GIF"
        assert animation.n_frames == scored


def test_a_drawn_continuous_episode_has_a_frame_per_step(tmp_path):
    """Pendulum's episodes last 200 steps and pay a float reward each.
    The return is a sum of 200 float32 rewards, each at most about 16.3 in
    size: summed in another order it can differ by about 200 * 16.3 *
    6e-8, below 1e-3. Catches a return summed over another episode, or
    over the steps but one, and, a start angle being a float, an episode
    from another key than evaluate's for that member. Each frame is shaded by gymnax's step count, so
    no two are alike: the GIF writer merges equal frames."""
    recorder = EpisodeRecorder()
    agent, state, logging = trained("Pendulum-v1", tmp_path, (recorder,))

    def draw(env_state):
        return np.full((4, 6, 3), int(env_state.time), np.uint8)

    path = agent.log_episode(state, logging, step=32, seed_index=1, seed=3, draw=draw)
    scored = float(agent.evaluate(state, episodes=1, seed=3)[1, 0])
    np.testing.assert_allclose(recorder.episodes[0][3], scored, atol=1e-3)
    with Image.open(path) as animation:
        assert animation.n_frames == 200


def test_tensorboard_keeps_the_animation_and_its_return_at_the_step(tmp_path):
    """Catches a backend that writes nothing, or writes at another step."""
    agent, state, logging = trained(
        "CartPole-v1", tmp_path, (TensorBoardBackend(str(tmp_path)),), seeds=(0,)
    )
    path = agent.log_episode(state, logging, step=32)
    run = os.path.join(tmp_path, "tensorboard", agent.run_ids[0])
    values = {}
    for event_file in glob.glob(os.path.join(run, "events.out.tfevents.*")):
        for record in iter_tfrecord(event_file):
            event = event_pb2.Event()
            event.ParseFromString(record)
            for value in event.summary.value:
                values[(value.tag, event.step)] = value
    with open(path, "rb") as animation:
        assert values[("episode", 32)].image.encoded_image_string == animation.read()
    with Image.open(path) as animation:
        frames = animation.n_frames
    assert values[("episode/return", 32)].simple_value == frames


def test_an_environment_with_no_drawing_is_refused_before_logging(tmp_path):
    recorder = EpisodeRecorder()
    agent, state, logging = trained("Reacher-misc", tmp_path, (recorder,), seeds=(0,))
    with pytest.raises(NotImplementedError, match="draw="):
        agent.log_episode(state, logging, step=32)
    assert recorder.episodes == []


def test_a_state_of_an_unlogged_run_is_refused(tmp_path):
    """Catches logging to the run of an earlier call, or to none."""
    agent = PPO("CartPole-v1", n_envs=2, n_steps=16)
    state, _ = agent.train(seed=0, n_timesteps=32, logging_config=None)
    logging = LoggingConfig(backends=(EpisodeRecorder(),), folder=str(tmp_path))
    with pytest.raises(ValueError, match="logging_config"):
        agent.log_episode(state, logging, step=32)


def test_without_the_gif_writer_the_error_names_the_render_extra(tmp_path, monkeypatch):
    recorder = EpisodeRecorder()
    agent, state, logging = trained("Pendulum-v1", tmp_path, (recorder,), seeds=(0,))
    # A module set to None in sys.modules fails to import, as a missing one.
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(ImportError, match=r"ajax-rl\[render\]"):
        agent.log_episode(
            state, logging, step=32, max_steps=2, draw=lambda _: np.zeros((2, 2, 3))
        )
    assert recorder.episodes == []
