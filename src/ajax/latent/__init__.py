"""Latent models as components.

An encoder reads observations into latent states, a predictor predicts
latent states, a normalisation fixes the latents' scale, and losses train
them. The world models and the latent-predictive agents are built from these
pieces rather than from networks of their own:

===================  ==================================  ======================
component            what it does                        used by
===================  ==================================  ======================
``LatentEncoder``    observation (and a condition) to a  TD-MPC2's encoder h
                     latent: a trunk, then a head
``LatentPredictor``  latent, condition and action to a   TD-MPC2's dynamics d
                     latent: a trunk, then a head
``concat_inputs``    ``[x, condition, action]``, the     TD-MPC2's networks
                     condition broadcast
``simnorm``          softmax over groups of a latent     TD-MPC2
``unit_l2``          each feature vector to unit length  actor and critic
                                                         encoders
===================  ==================================  ======================

The hidden layers themselves are :class:`ajax.networks.blocks.NormedMLP` or
any flax module.
"""

from ajax.latent.modules import LatentEncoder, LatentPredictor, concat_inputs
from ajax.latent.normalisation import simnorm, unit_l2

__all__ = [
    "LatentEncoder",
    "LatentPredictor",
    "concat_inputs",
    "simnorm",
    "unit_l2",
]
