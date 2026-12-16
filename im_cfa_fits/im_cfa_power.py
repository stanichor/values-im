"""Fit the two Power factors and Impression Management with calibrated response shifts."""


import numpy as np
import pymc as pm
import pytensor.tensor as pt

from .priors import uniform_shared_loading_fractions


DOMINANCE_ITEMS = ["PVQ_17", "PVQ_39", "SVS_3r", "SVS_27r"]
WEALTH_IMAGE_ITEMS = ["SVS_12r", "PVQ_2", "SVS_46r", "SVS_27r", "SVS_3r"]
LOADING_PARAMETERS = {
    "power_dominance_loading": DOMINANCE_ITEMS,
    "power_wealth_image_loading": WEALTH_IMAGE_ITEMS,
}
RESIDUAL_PAIRS = [
    ("SVS_46r", "SVS_58r"),  # Preserving my public image / Observing social norms
    ("SVS_58r", "ds_Des_sociale_6"),  # Observing social norms / Always obeying laws
    ("PVQ_17", "ds_Des_sociale_3"),  # Being in charge / Taking advantage of someone
    ("SVS_3r", "ds_Des_sociale_3"),  # Social power / Taking advantage of someone
]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^4 subject to positive definiteness with the fixed BIDR pair"


def residual_prior(fixed_bidr_correlation: float):
    """Put constant joint density on the admissible four free residual correlations."""
    image_norms = pm.Uniform("public_image_social_norms_residual_correlation", -1, 1)
    laws_scale = pt.sqrt(1 - image_norms**2)
    laws_fraction = pm.Uniform("social_norms_laws_residual_fraction", -1, 1)
    pm.Potential("social_norms_laws_prior_jacobian", pt.log(laws_scale))

    # The three pairs sharing Taking Advantage of Someone must have squared sum below one.
    advantage_variance = 1 - fixed_bidr_correlation**2
    charge_limit = np.sqrt(advantage_variance)
    charge_advantage = pm.Uniform(
        "being_in_charge_taking_advantage_residual_correlation", -charge_limit, charge_limit,
    )
    social_power_scale = pt.sqrt(advantage_variance - charge_advantage**2)
    social_power_fraction = pm.Uniform("social_power_taking_advantage_residual_fraction", -1, 1)
    pm.Potential("social_power_taking_advantage_prior_jacobian", pt.log(social_power_scale))
    return pt.stack((image_norms, laws_scale * laws_fraction, charge_advantage, social_power_scale * social_power_fraction))


def power_covariance_prior(items, available_variance):
    """Construct trait covariance using two loading patterns."""
    dominance_only = [items.index(item) for item in DOMINANCE_ITEMS if item not in WEALTH_IMAGE_ITEMS]
    wealth_image_only = [items.index(item) for item in WEALTH_IMAGE_ITEMS if item not in DOMINANCE_ITEMS]
    shared = [items.index(item) for item in DOMINANCE_ITEMS if item in WEALTH_IMAGE_ITEMS]
    rho = pm.Uniform("value_factor_correlation", -1, 1)

    dominance_fraction, wealth_image_fraction = uniform_shared_loading_fractions(
        rho, len(shared), first="shared_dominance_fraction", second="shared_wealth_image_fraction",
        potential="shared_power_loading_prior",
    )

    dominance = pt.zeros(len(items))
    dominance = pt.set_subtensor(
        dominance[dominance_only], pm.Uniform("dominance_only_fraction", 0, 1, shape=len(dominance_only)),
    )
    dominance = pt.set_subtensor(dominance[shared], dominance_fraction)
    wealth_image = pt.zeros(len(items))
    wealth_image = pt.set_subtensor(
        wealth_image[wealth_image_only],
        pm.Uniform("wealth_image_only_fraction", 0, 1, shape=len(wealth_image_only)),
    )
    wealth_image = pt.set_subtensor(wealth_image[shared], wealth_image_fraction)

    scale = pt.sqrt(available_variance)
    dominance = pm.Deterministic("power_dominance_loading", dominance * scale, dims="power_item")
    wealth_image = pm.Deterministic("power_wealth_image_loading", wealth_image * scale, dims="power_item")
    loadings = pt.stack((dominance, wealth_image), axis=1)
    factors = pt.stack((pt.stack((1, rho)), pt.stack((rho, 1))))
    return loadings @ factors @ loadings.T
