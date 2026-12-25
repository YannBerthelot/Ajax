"""Zero-shot reinforcement learning: one policy per task vector z,
trained without rewards, and the task of a reward found at test time.

The forward-backward family (Touati and Ollivier, NeurIPS 2021) and TD-JEPA
(Bagatella et al., arXiv 2510.00739) train policies pi(s, z) for every
z on a sphere, each optimal for the reward r(s) = task_features(s)^T z.
Given a new reward, infer_task_from_rewards finds its z by least
squares on rewarded samples (or infer_task_from_measure by the
forward-backward measure's average), and the policy at that z acts.

* sample_task_vectors: the training task vectors of a batch;
* infer_task_from_rewards: a reward's task vector, by least squares
  (TD-JEPA);
* reward_task_vector and infer_task_from_measure: a reward's
  task vector under a forward-backward measure, E[r B], as is (for
  values) and on the sphere (for the policy);
* ReplayRewardTask: an evaluation's task, inferred from the rewards
  the replay holds.
"""

from ajax.zero_shot.tasks import (
    ReplayRewardTask,
    infer_task_from_measure,
    infer_task_from_rewards,
    reward_task_vector,
    sample_task_vectors,
)

__all__ = [
    "ReplayRewardTask",
    "infer_task_from_measure",
    "infer_task_from_rewards",
    "reward_task_vector",
    "sample_task_vectors",
]
