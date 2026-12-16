"""Fit the two Universalism factors and Impression Management with calibrated response shifts."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from .priors import uniform_residual_triplet, uniform_shared_loading_fractions


LOADING_PARAMETERS = {
    "universalism_nature_beauty_loading": ["SVS_24r", "SVS_38r", "SVS_29r", "PVQ_19", "PVQ_40", "PVQ_23"],
    "universalism_equality_concern_loading": [
        "PVQ_3", "PVQ_29", "SVS_1r", "SVS_35r", "PVQ_23", "PVQ_8", "SVS_30r", "SVS_17r", "SVS_26r",
    ],
}
RESIDUAL_PAIRS = [
    ("PVQ_3", "SVS_1r"),
    ("SVS_30r", "SVS_38r"),
    ("PVQ_3", "PVQ_29"),
    ("SVS_26r", "SVS_29r"),
    ("PVQ_8", "SVS_35r"),
    ("PVQ_19", "ds_Des_sociale_10"),  # Caring for nature / Never dropping litter
    ("SVS_38r", "ds_Des_sociale_10"),  # Protecting the environment / Never dropping litter
    ("PVQ_40", "ds_Des_sociale_10"),  # Fitting into nature / Never dropping litter
    ("PVQ_23", "SVS_17r"),  # Promoting global peace / A world at peace
]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^9 subject to positive definiteness"


def universalism_covariance_prior(items, available_variance):
    """Construct covariance for the two correlated factors and their shared indicator."""
    shared_item = "PVQ_23"
    shared = [items.index(shared_item)]
    rho = pm.Uniform("value_factor_correlation", -1, 1)
    shared_fractions = uniform_shared_loading_fractions(
        rho, len(shared), first="shared_nature_beauty_fraction", second="shared_equality_concern_fraction",
        potential="shared_universalism_loading_prior",
    )

    scale = np.sqrt(available_variance)
    columns = []
    for (name, group), shared_fraction in zip(LOADING_PARAMETERS.items(), shared_fractions, strict=True):
        exclusive = [items.index(item) for item in group if item != shared_item]
        fraction = pm.Uniform(f"{name}_only_fraction", 0, 1, shape=len(exclusive))
        loading = pt.zeros(len(items))
        loading = pt.set_subtensor(loading[exclusive], fraction)
        loading = pt.set_subtensor(loading[shared], shared_fraction)
        columns.append(pm.Deterministic(name, loading * scale, dims="universalism_item"))

    factors = pt.stack((pt.stack((1, rho)), pt.stack((rho, 1))))
    loadings = pt.stack(columns, axis=1)
    return loadings @ factors @ loadings.T


def residual_prior():
    # The first and third pairs share PVQ Equality.
    triplet = uniform_residual_triplet(
        first="cross_questionnaire_equality_residual_correlation",
        disjoint="social_justice_environment_residual_correlation",
        second_fraction="equality_justice_residual_fraction",
    )
    wisdom_beauty = pm.Uniform("wisdom_beauty_residual_correlation", -1, 1)
    broadminded = pm.Uniform("cross_questionnaire_broadminded_residual_correlation", -1, 1)
    nature_litter = pm.Uniform("caring_for_nature_litter_residual_correlation", -1, 1)
    fitting_litter_scale = pt.sqrt(1 - nature_litter**2)
    fitting_litter_fraction = pm.Uniform("fitting_into_nature_litter_residual_fraction", -1, 1)
    fitting_litter = fitting_litter_scale * fitting_litter_fraction
    pm.Potential("fitting_into_nature_litter_prior_jacobian", pt.log(fitting_litter_scale))

    # Conditioning on Social Justice and the two PVQ nature items leaves a two-item
    # block for Protecting the Environment and Never Dropping Litter.
    litter_variance = (1 - nature_litter**2) * (1 - fitting_litter_fraction**2)
    environment_litter_scale = pt.sqrt((1 - triplet[1]**2) * litter_variance)
    environment_litter_fraction = pm.Uniform("protecting_environment_litter_residual_fraction", -1, 1)
    pm.Potential("protecting_environment_litter_prior_jacobian", pt.log(environment_litter_scale))
    environment_litter = environment_litter_scale * environment_litter_fraction
    peace = pm.Uniform("cross_questionnaire_peace_residual_correlation", -1, 1)
    return pt.concatenate((
        triplet,
        pt.stack((wisdom_beauty, broadminded, nature_litter, environment_litter, fitting_litter, peace)),
    ))
