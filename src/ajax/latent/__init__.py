"""Latent models as components.

An encoder reads observations into latent states, a predictor predicts
latent states, a decoder reads them back into observations, a normalisation
fixes the latents' scale, and losses train them. The world models and the
latent-predictive agents are built from these pieces rather than from
networks of their own:

========================  ================================  ====================
component                 what it does                      used by
========================  ================================  ====================
``LatentEncoder``         observation (and a condition) to  TD-MPC2's encoder h
                          a latent: a trunk, then a head
``LatentPredictor``       latent, condition and action to   TD-MPC2's dynamics d
                          a latent: a trunk, then a head
``BranchedPredictor``     the same, read by two embeddings  successor features
                          (with the action, with the        and task-conditioned
                          condition) before the trunk       policies
``concat_inputs``         ``[x, condition, action]``, the   TD-MPC2's networks
                          condition broadcast
``simnorm``               softmax over groups of a latent   TD-MPC2
``unit_l2``               each feature vector to unit       actor and critic
                          length                            encoders
``sphere``                each feature vector to length     TD-JEPA's encoders
                          sqrt(d)                           and task vectors
``latent_td_loss``        a predictor of discounted future  successor features
                          latents, trained by TD            in latent space
``orthonormality_loss``   keeps a batch of features from    task encoders
                          collapsing
``symlog_mse``            a decoder's reconstruction, in    DreamerV3
                          symlog space
========================  ================================  ====================

The layers themselves are architecture strings (``("256", "layernorm(1e-5,
two_pass=True)", "tanh", "50", "sphere")``, :func:`ajax.networks.utils.
parse_architecture`) or shared blocks: :class:`ajax.networks.blocks.NormedMLP`
for hidden layers, :class:`ajax.networks.blocks.MLPHead` for DreamerV3's
decoder and heads, and :func:`ajax.networks.ensembles.stacked` for ensembles.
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
