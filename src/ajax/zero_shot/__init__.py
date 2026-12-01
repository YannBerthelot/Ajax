"""Zero-shot reinforcement learning: one policy per task vector ``z``,
trained without rewards, and the task of a reward found at test time.

The forward-backward family (Touati and Ollivier, NeurIPS 2021) and TD-JEPA
(Bagatella et al., arXiv 2510.00739) train policies ``pi(s, z)`` for every
``z`` on a sphere, each optimal for the reward ``r(s) = task_features(s)^T z``.
Given a new reward, :func:`infer_task_from_rewards` finds its ``z`` by least
squares on rewarded samples, and the policy at that ``z`` acts.

* :func:`sample_task_vectors`: the training task vectors of a batch;
* :func:`infer_task_from_rewards`: a reward's task vector;
* :class:`ReplayRewardTask`: an evaluation's task, inferred from the rewards
  the replay holds.
"""

from ajax.zero_shot.tasks import (
    ReplayRewardTask,
    infer_task_from_rewards,
    sample_task_vectors,
)

__all__ = ["ReplayRewardTask", "infer_task_from_rewards", "sample_task_vectors"]
