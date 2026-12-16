"""Differentiable bivariate ordered-probit category probabilities for PyTensor."""

import numpy as np
import pytensor.tensor as pt
from pymc.distributions.dist_math import log_diff_normal_cdf
from pytensor.graph.op import Op

from ordinal_correlations import _prepare_polychoric_cell_probabilities


class _RectangleLogProbability(Op):
    """Log probability of standard bivariate normal rectangles at a shared correlation."""

    __props__ = ()
    itypes = [pt.dvector] * 4 + [pt.dscalar]
    otypes = [pt.dvector]

    def infer_shape(self, fgraph, node, shapes):
        return [shapes[0]]

    def perform(self, node, inputs, outputs):
        *bounds, rho = inputs
        probabilities = _prepare_polychoric_cell_probabilities(*bounds)(float(rho))
        outputs[0][0] = np.log(probabilities)

    def grad(self, inputs, output_grads):
        lower_x, upper_x, lower_y, upper_y, rho = inputs
        (upstream,) = output_grads
        log_probability = self(*inputs)
        active = log_probability > np.log(np.finfo(float).tiny)
        conditional_sd = pt.sqrt((1 - rho) * (1 + rho))
        log_two_pi = np.log(2 * np.pi)

        def boundary_gradient(bound, other_lower, other_upper):
            # Differentiate the rectangle by moving one boundary at a time.
            finite = ~pt.isinf(bound)
            bound = pt.where(finite, bound, 0.0)
            log_conditional = log_diff_normal_cdf(rho * bound, conditional_sd, other_upper, other_lower)
            log_flux = -0.5 * (log_two_pi + bound**2) + log_conditional
            return pt.exp(pt.where(active & finite, log_flux - log_probability, -np.inf))

        def corner_gradient(x, y):
            # The derivative of the bivariate CDF in rho is its density at the corner.
            finite = ~(pt.isinf(x) | pt.isinf(y))
            x = pt.where(finite, x, 0.0)
            y = pt.where(finite, y, 0.0)
            log_density = -log_two_pi - pt.log(conditional_sd) - 0.5 * (x**2 + ((y - rho * x) / conditional_sd)**2)
            return pt.exp(pt.where(active & finite, log_density - log_probability, -np.inf))

        rho_gradient = (
            corner_gradient(upper_x, upper_y) - corner_gradient(upper_x, lower_y)
            - corner_gradient(lower_x, upper_y) + corner_gradient(lower_x, lower_y)
        )
        return [
            -upstream * boundary_gradient(lower_x, lower_y, upper_y),
            upstream * boundary_gradient(upper_x, lower_y, upper_y),
            -upstream * boundary_gradient(lower_y, lower_x, upper_x),
            upstream * boundary_gradient(upper_y, lower_x, upper_x),
            pt.sum(upstream * rho_gradient),
        ]


_rectangle_log_probability = _RectangleLogProbability()


def category_bounds(cutpoints, category, mean, sigma):
    """Standardize category boundaries, keeping infinite bounds out of the scale derivative."""
    padded = pt.concatenate(([0.0], cutpoints, [0.0]))
    lower = pt.where(pt.eq(category, 0), -np.inf, (padded[category] - mean) / sigma)
    upper = pt.where(pt.eq(category, cutpoints.shape[0]), np.inf, (padded[category + 1] - mean) / sigma)
    return lower, upper


def bivariate_probit_logp(first_bounds, second_bounds, rho):
    """Return one joint ordered-probit log probability per observed pair."""
    args = (*first_bounds, *second_bounds, rho)
    return _rectangle_log_probability(*(pt.cast(arg, "float64") for arg in args))
