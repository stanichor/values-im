"""Fit Stimulation and Impression Management with calibrated SVS and PVQ response shifts."""

import pymc as pm
import pytensor.tensor as pt


RESIDUAL_PAIRS = [
    ("PVQ_6", "PVQ_15"),  # Seeking variety / Taking risks
    ("PVQ_15", "ds_Des_sociale_6"),  # Taking risks / Always obeying laws
    ("SVS_37r", "ds_Des_sociale_6"),  # Daring / Always obeying laws
]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^3 subject to positive definiteness"


def residual_prior():
    """Put constant joint density on the admissible three residual correlations."""
    variety_risks = pm.Uniform("variety_risks_residual_correlation", -1, 1)
    laws_scale = pt.sqrt(1 - variety_risks**2)
    laws_fraction = pm.Uniform("risks_laws_residual_fraction", -1, 1)
    pm.Potential("risks_laws_prior_jacobian", pt.log(laws_scale))
    # After conditioning on the two PVQ items, the law item has variance 1 - laws_fraction**2.
    daring_scale = pt.sqrt(1 - laws_fraction**2)
    daring_fraction = pm.Uniform("daring_laws_residual_fraction", -1, 1)
    pm.Potential("daring_laws_prior_jacobian", pt.log(daring_scale))
    return pt.stack((variety_risks, laws_scale * laws_fraction, daring_scale * daring_fraction))
