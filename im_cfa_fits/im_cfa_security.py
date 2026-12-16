"""Fit the two Security factors and Impression Management with calibrated response shifts."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt


LOADING_PARAMETERS = {
    "security_safety_order_loading": ["PVQ_14", "PVQ_35", "SVS_13r", "PVQ_5", "SVS_8r", "PVQ_31"],
    "security_cleanliness_family_loading": ["SVS_56r", "PVQ_21", "SVS_15r", "SVS_22r"],
}
RESIDUAL_PAIRS = [("PVQ_21", "SVS_56r"), ("PVQ_5", "PVQ_14")]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^2 for two disjoint residual pairs"


def security_covariance_prior(items, available_variance):
    """Construct trait covariance using two correlated factors with disjoint indicators."""
    loading = pm.Uniform("security_loading", 0, np.sqrt(available_variance), dims="security_item")
    columns = [
        pm.Deterministic(name, loading * np.isin(items, indicators), dims="security_item")
        for name, indicators in LOADING_PARAMETERS.items()
    ]
    rho = pm.Uniform("value_factor_correlation", -1, 1)
    factors = pt.stack((pt.stack((1, rho)), pt.stack((rho, 1))))
    loadings = pt.stack(columns, axis=1)
    return loadings @ factors @ loadings.T
