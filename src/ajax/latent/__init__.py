"""Latent models as components.

An encoder reads observations into latent states, a predictor predicts
latent states, a decoder reads them back into observations, a normalisation
fixes the latents' scale, and losses train them. The world models and the
latent-predictive agents are built from these pieces rather than from
networks of their own (each entry names the component, what it does, then
who uses it):

* LatentEncoder: observation (and a condition) to a latent, a trunk then a
  head; TD-MPC2's encoder h.
* LatentPredictor: latent, condition and action to a latent, a trunk then a
  head; TD-MPC2's dynamics d.
* BranchedPredictor: the same, read by two embeddings (with the action, with
  the condition) before the trunk; successor features and task-conditioned
  policies.
* concat_inputs: [x, condition, action], the condition broadcast; TD-MPC2's
  networks.
* simnorm: softmax over groups of a latent; TD-MPC2.
* unit_l2: each feature vector to unit length; actor and critic encoders.
* sphere: each feature vector to length sqrt(d); TD-JEPA's encoders and task
  vectors.
* latent_td_loss: a predictor of discounted future latents, trained by TD;
  successor features in latent space.
* orthonormality_loss: keeps a batch of features from collapsing; task
  encoders.
* symlog_mse: a decoder's reconstruction, in symlog space; DreamerV3.

The layers themselves are architecture strings (for example "256",
"layernorm(1e-5, two_pass=True)", "tanh", "50", "sphere", read by
ajax.networks.utils.parse_architecture) or shared blocks:
ajax.networks.blocks.NormedMLP for hidden layers,
ajax.networks.blocks.MLPHead for DreamerV3's decoder and heads, and
ajax.networks.ensembles.stacked for ensembles.
"""

from ajax.latent.losses import latent_td_loss, orthonormality_loss, symlog_mse
from ajax.latent.modules import (
    BranchedPredictor,
    LatentEncoder,
    LatentPredictor,
    concat_inputs,
)
from ajax.latent.normalisation import simnorm, sphere, unit_l2

__all__ = [
    "BranchedPredictor",
    "LatentEncoder",
    "LatentPredictor",
    "concat_inputs",
    "latent_td_loss",
    "orthonormality_loss",
    "simnorm",
    "sphere",
    "symlog_mse",
    "unit_l2",
]
