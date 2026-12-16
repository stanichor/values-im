"""Fit the two Tradition factors and Impression Management with calibrated response shifts."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from .priors import uniform_residual_triplet, uniform_shared_loading_fractions


LOADING_PARAMETERS = {
    "tradition_religion_customs_loading": ["SVS_51r", "PVQ_20", "SVS_18r", "PVQ_25", "PVQ_9"],
    "tradition_humility_loading": ["SVS_36r", "PVQ_38", "PVQ_9"],
}
RESIDUAL_PAIRS = [("PVQ_20", "SVS_51r"), ("SVS_18r", "PVQ_25"), ("SVS_32r", "SVS_44r"), ("SVS_36r", "SVS_51r")]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^4 subject to positive definiteness"


def tradition_covariance_prior(items, available_variance):
    """Construct covariance for the two correlated factors and their shared indicator."""
    shared_item = "PVQ_9"
    shared = [items.index(shared_item)]
    rho = pm.Uniform("value_factor_correlation", -1, 1)
    shared_fractions = uniform_shared_loading_fractions(
        rho, len(shared), first="shared_religion_customs_fraction", second="shared_humility_fraction",
        potential="shared_tradition_loading_prior",
    )

    scale = np.sqrt(available_variance)
    columns = []
    for (name, group), shared_fraction in zip(LOADING_PARAMETERS.items(), shared_fractions, strict=True):
        exclusive = [items.index(item) for item in group if item != shared_item]
        fraction = pm.Uniform(f"{name}_only_fraction", 0, 1, shape=len(exclusive))
        loading = pt.zeros(len(items))
        loading = pt.set_subtensor(loading[exclusive], fraction)
        loading = pt.set_subtensor(loading[shared], shared_fraction)
        columns.append(pm.Deterministic(name, loading * scale, dims="tradition_item"))

    factors = pt.stack((pt.stack((1, rho)), pt.stack((rho, 1))))
    loadings = pt.stack(columns, axis=1)
    return loadings @ factors @ loadings.T


def residual_prior():
    # The first and last pairs share SVS Devout. The other two are disjoint.
    triplet = uniform_residual_triplet(
        first="religious_belief_devout_residual_correlation", disjoint="customs_residual_correlation",
        second_fraction="humble_devout_residual_fraction",
    )
    moderation = pm.Uniform("moderate_accepting_portion_residual_correlation", -1, 1)
    return pt.stack((triplet[0], triplet[1], moderation, triplet[2]))
