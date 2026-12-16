"""Fit Spirituality and Impression Management with the calibrated SVS response shift."""

import pymc as pm
import pytensor.tensor as pt


RESIDUAL_PAIRS = [
    ("SVS_6r", "SVS_19r"),  # Spiritual Life / Mature Love
    ("SVS_2r", "SVS_14r"),  # Inner Harmony / Self Respect
    ("SVS_7r", "SVS_23r"),  # Belonging / Social Recognition
    ("SVS_6r", "SVS_10r"),  # Spiritual Life / Meaning in Life
    ("SVS_2r", "SVS_6r"),   # Inner Harmony / Spiritual Life
    ("SVS_7r", "SVS_28r"),  # Belonging / True Friendship
]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^6 subject to positive definiteness"


def residual_prior():
    """Put constant joint density on the six admissible residual correlations."""
    spiritual_love = pm.Uniform("spiritual_life_mature_love_correlation", -1, 1)
    harmony_respect = pm.Uniform("inner_harmony_self_respect_correlation", -1, 1)
    belonging_recognition = pm.Uniform("belonging_recognition_correlation", -1, 1)

    meaning_scale = pt.sqrt(1 - spiritual_love**2)
    meaning_fraction = pm.Uniform("spiritual_life_meaning_fraction", -1, 1)
    friendship_scale = pt.sqrt(1 - belonging_recognition**2)
    friendship_fraction = pm.Uniform("belonging_friendship_fraction", -1, 1)

    # Conditioning on Mature Love, Meaning in Life, and Self Respect leaves
    # a two-variable Schur complement for Spiritual Life and Inner Harmony.
    spiritual_variance = (1 - spiritual_love**2) * (1 - meaning_fraction**2)
    harmony_variance = 1 - harmony_respect**2
    harmony_scale = pt.sqrt(spiritual_variance * harmony_variance)
    harmony_fraction = pm.Uniform("inner_harmony_spiritual_life_fraction", -1, 1)

    pm.Potential(
        "residual_prior_jacobian", pt.log(meaning_scale) + pt.log(harmony_scale) + pt.log(friendship_scale),
    )
    return pt.stack((
        spiritual_love, harmony_respect, belonging_recognition, meaning_fraction * meaning_scale,
        harmony_fraction * harmony_scale, friendship_fraction * friendship_scale,
    ))
