"""Fit the two Self-Direction factors and Impression Management with calibrated response shifts."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from .priors import uniform_residual_triplet, uniform_shared_loading_fractions


LOADING_PARAMETERS = {
    "self_direction_independence_loading": ["SVS_31r", "PVQ_34", "SVS_5r", "PVQ_11", "SVS_41r"],
    "self_direction_creativity_loading": ["SVS_16r", "PVQ_1", "SVS_53r", "PVQ_22", "SVS_41r"],
}
RESIDUAL_PAIRS = [("PVQ_1", "SVS_16r"), ("PVQ_11", "PVQ_34"), ("PVQ_1", "PVQ_22")]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^3 subject to positive definiteness"


def self_direction_covariance_prior(items, available_variance):
    """Construct covariance for the two correlated factors and their shared indicator."""
    first, second = LOADING_PARAMETERS.values()
    shared_items = [item for item in first if item in second]
    shared = [items.index(item) for item in shared_items]
    rho = pm.Uniform("value_factor_correlation", -1, 1)
    shared_fractions = uniform_shared_loading_fractions(
        rho, len(shared), first="shared_independence_fraction", second="shared_creativity_fraction",
        potential="shared_self_direction_loading_prior",
    )

    scale = np.sqrt(available_variance)
    columns = []
    for (name, group), shared_fraction in zip(LOADING_PARAMETERS.items(), shared_fractions, strict=True):
        exclusive = [items.index(item) for item in group if item not in shared_items]
        fraction = pm.Uniform(f"{name}_only_fraction", 0, 1, shape=len(exclusive))
        loading = pt.zeros(len(items))
        loading = pt.set_subtensor(loading[exclusive], fraction)
        loading = pt.set_subtensor(loading[shared], shared_fraction)
        columns.append(pm.Deterministic(name, loading * scale, dims="self-direction_item"))

    factors = pt.stack((pt.stack((1, rho)), pt.stack((rho, 1))))
    loadings = pt.stack(columns, axis=1)
    return loadings @ factors @ loadings.T


def residual_prior():
    return uniform_residual_triplet(
        first="cross_questionnaire_creativity_residual_correlation",
        disjoint="choice_independence_residual_correlation",
        second_fraction="creativity_curiosity_residual_fraction",
    )
