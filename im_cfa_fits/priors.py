"""Joint uniform priors for constrained loadings and residual correlations."""

import numpy as np
import pymc as pm
import pytensor.tensor as pt


def admissible_loading_area(rho):
    """Area in [0, 1]² where x² + y² + 2*rho*x*y is below one."""
    root = pt.sqrt(1 - rho**2)
    # For negative rho the feasible upper bound on y is one up to x = -2*rho.
    positive = pt.arccos(rho) / (2 * root)
    negative = -2 * rho + (np.pi / 2 + 3 * pt.arcsin(rho)) / (2 * root)
    return pt.switch(rho >= 0, positive, pt.switch(rho <= -0.5, 1, negative))


def uniform_shared_loading_fractions(rho, count, *, first, second, potential):
    """Draw pairs of positive loading fractions uniformly within the variance constraint."""
    first_fraction = pm.Uniform(first, 0, 1, shape=count)
    second_limit = pt.minimum(1, pt.sqrt(1 - (1 - rho**2) * first_fraction**2) - rho * first_fraction)
    second_fraction = pm.Uniform(second, 0, 1, shape=count)
    # The Jacobian gives constant conditional density. The area term preserves the prior on rho.
    pm.Potential(potential, pt.log(second_limit).sum() - count * pt.log(admissible_loading_area(rho)))
    return first_fraction, second_fraction * second_limit


def uniform_residual_triplet(*, first, disjoint, second_fraction):
    """Return two correlations sharing an item, with the disjoint pair in between."""
    first_rho = pm.Uniform(first, -1, 1)
    disjoint_rho = pm.Uniform(disjoint, -1, 1)
    # Positive definiteness requires the two overlapping correlations' squared sum below one.
    scale = pt.sqrt(1 - first_rho**2)
    fraction = pm.Uniform(second_fraction, -1, 1)
    pm.Potential("residual_prior_jacobian", pt.log(scale))
    return pt.stack((first_rho, disjoint_rho, fraction * scale))
