"""Fit Benevolence and Impression Management with calibrated SVS and PVQ response shifts."""


import pymc as pm
import pytensor.tensor as pt

from schwartz_acq import FACTOR_ITEMS

from .im_cfa_achievement import IM


VALUE = "Benevolence"
BENEVOLENCE = FACTOR_ITEMS[VALUE]
ITEMS = BENEVOLENCE + IM

RESIDUAL_PAIRS = [
    ("PVQ_12", "PVQ_27"),  # Helping and supporting others
    ("PVQ_33", "SVS_54r"),  # Forgiving
    ("PVQ_12", "SVS_49r"),
    ("PVQ_27", "SVS_49r"),
    ("PVQ_18", "PVQ_27"),
    ("PVQ_12", "PVQ_18"),
    ("PVQ_18", "ds_Des_sociale_8"),  # Loyalty to friends / Speaking badly about a friend
]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^7 subject to positive definiteness with the fixed BIDR pair"


def residual_prior(fixed_bidr_correlation: float):
    """Put constant joint density on the seven admissible residual correlations."""
    # In the four-item block, SVS Helpful and PVQ Loyal have zero residual
    # correlation. Condition on those two to bound the remaining correlations.
    helpful = pm.Uniform("helpful_residual_correlations", -1, 1, shape=2)
    loyalty_scale = pt.sqrt(1 - helpful**2)
    loyalty_fraction = pm.Uniform("loyalty_residual_fractions", -1, 1, shape=2)
    loyalty = loyalty_fraction * loyalty_scale

    # The Schur complement for PVQ Helping and PVQ Supporting must be positive definite.
    conditional_variance = (1 - helpful**2) * (1 - loyalty_fraction**2)
    center = pt.prod(helpful) + pt.prod(loyalty)
    radius = pt.sqrt(pt.prod(conditional_variance))
    helping_fraction = pm.Uniform("helping_supporting_residual_fraction", -1, 1)
    helping_supporting = center + helping_fraction * radius

    # The scaling Jacobian makes the joint density constant in the correlations.
    pm.Potential("residual_prior_jacobian", pt.log(loyalty_scale).sum() + pt.log(radius))
    # The forgiveness pair is a separate block of the same correlation matrix.
    forgiving = pm.Uniform("forgiveness_residual_correlation", -1, 1)

    # The new pair joins the PVQ loyalty and fixed BIDR blocks. Its bound uses
    # the conditional variance of each item given the other items in its block.
    loyalty_links = loyalty / pt.sqrt(conditional_variance)
    supporting_link = (loyalty_links[1] - helping_fraction * loyalty_links[0]) / pt.sqrt(1 - helping_fraction**2)
    loyal_precision = 1 + loyalty_links[0]**2 + supporting_link**2
    friend_scale = pt.sqrt((1 - fixed_bidr_correlation**2) / loyal_precision)
    friend_fraction = pm.Uniform("loyalty_speaking_badly_residual_fraction", -1, 1)
    pm.Potential("loyalty_speaking_badly_prior_jacobian", pt.log(friend_scale))
    loyalty_friend = friend_scale * friend_fraction
    return pt.stack((helping_supporting, forgiving, helpful[0], helpful[1], loyalty[1], loyalty[0], loyalty_friend))
