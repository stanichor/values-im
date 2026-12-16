"""Ordinal and binary correlation estimators."""

import math
from collections.abc import Callable


import numpy as np
from scipy.integrate import quad
from scipy.special import log_ndtr, ndtr, owens_t
from numpy.typing import ArrayLike

def _bivariate_normal_rectangle_probability(
    lower_x: float,
    upper_x: float,
    lower_y: float,
    upper_y: float,
    correlation: float,
) -> float:
    """Integrate ``phi(x) P(lower_y < Y <= upper_y | x)`` directly.

    Public one-dimensional quadrature is deterministic and supports infinite
    bounds. Tail-safe normal interval masses avoid subtracting four nearly
    equal bivariate CDFs. Scaling the integrand preserves small probabilities;
    explicit transition points resolve the sharp conditional distribution
    when the correlation approaches either endpoint.
    """
    if any(math.isnan(bound) for bound in (lower_x, upper_x, lower_y, upper_y)):
        raise ValueError("Rectangle bounds must not contain NaN")
    if lower_x > upper_x or lower_y > upper_y:
        raise ValueError("Rectangle lower bounds must not exceed upper bounds")
    if not math.isfinite(correlation) or abs(correlation) > 1:
        raise ValueError("correlation must be finite and between -1 and 1")
    if lower_x == upper_x or lower_y == upper_y:
        return 0.0
    x_quadrant = 1 if lower_x == 0 and upper_x == math.inf else (
        -1 if lower_x == -math.inf and upper_x == 0 else 0
    )
    y_quadrant = 1 if lower_y == 0 and upper_y == math.inf else (
        -1 if lower_y == -math.inf and upper_y == 0 else 0
    )
    if x_quadrant and y_quadrant:
        return math.acos(-correlation * x_quadrant * y_quadrant) / (2 * math.pi)

    def log_interval_mass(lower: float, upper: float) -> float:
        if lower == -math.inf:
            return float(log_ndtr(upper))
        if upper == math.inf:
            return float(log_ndtr(-lower))
        if lower > 0:
            log_larger, log_smaller = float(log_ndtr(-lower)), float(log_ndtr(-upper))
        else:
            log_larger, log_smaller = float(log_ndtr(upper)), float(log_ndtr(lower))
        difference = -math.expm1(log_smaller - log_larger)
        return log_larger + math.log(difference) if difference > 0 else -math.inf

    # Reflect Y for negative correlations; only a positive conditional slope
    # needs to be handled below, including the perfectly correlated endpoint.
    if correlation < 0:
        lower_y, upper_y, correlation = -upper_y, -lower_y, -correlation
    if correlation == 1:
        lower, upper = max(lower_x, lower_y), min(upper_x, upper_y)
        return math.exp(log_interval_mass(lower, upper)) if lower < upper else 0.0

    log_x_mass = log_interval_mass(lower_x, upper_x)
    log_y_mass = log_interval_mass(lower_y, upper_y)
    if math.exp(min(log_x_mass, log_y_mass)) == 0:
        return 0.0  # The joint mass cannot exceed either marginal mass.
    if correlation == 0:
        return math.exp(log_x_mass + log_y_mass)
    if lower_x == -math.inf and upper_x == math.inf:
        return math.exp(log_y_mass)
    if lower_y == -math.inf and upper_y == math.inf:
        return math.exp(log_x_mass)
    # Integrate over the rarer margin, so its tails are sampled directly.
    if log_y_mass < log_x_mass:
        lower_x, upper_x, lower_y, upper_y = lower_y, upper_y, lower_x, upper_x

    residual_sd = math.sqrt((1 - correlation) * (1 + correlation))
    log_normalizer = 0.5 * math.log(2 * math.pi)

    def log_integrand(x: float) -> float:
        return -0.5 * x * x - log_normalizer + log_interval_mass(
            (lower_y - correlation * x) / residual_sd,
            (upper_y - correlation * x) / residual_sd,
        )

    # Include the density mode and each conditional transition. Additional
    # points straddle narrow transitions rather than hoping adaptive sampling
    # happens to encounter them on an otherwise wide interval.
    mode = min(max(0.0, lower_x), upper_x)
    points = [mode]
    if math.isfinite(lower_x) and math.isfinite(upper_x) and upper_x - lower_x > 16:
        points.extend(mode + offset for offset in (-8.0, -1.0, 1.0, 8.0))
    for bound in (lower_y, upper_y):
        if math.isfinite(bound):
            points.append(correlation * bound)
            if correlation > 0.95:
                transition = bound / correlation
                width = 8 * residual_sd / correlation
                points.extend((transition - width, transition, transition + width))
    # Very distant conditional transitions must not create huge finite panels
    # that skip the normal density near its mode. This filters breakpoints,
    # never the actual integration bounds or their unbounded tails.
    points = sorted(set(
        point for point in points if lower_x < point < upper_x and abs(point) < 40
    ))
    scale_points = points + [bound for bound in (lower_x, upper_x) if math.isfinite(bound)]
    scale_values = [log_integrand(point) for point in scale_points]
    peak = max(range(len(scale_values)), key=scale_values.__getitem__)
    log_scale = scale_values[peak]
    if not math.isfinite(log_scale):
        raise RuntimeError("Unable to resolve the conditional normal interval probability")
    if correlation <= 0.95 and not (
        math.isfinite(lower_x) and math.isfinite(upper_x) and upper_x - lower_x > 16
    ):
        # Ordinary conditional densities are smooth; one split near the peak
        # avoids spending quadrature panels on negligible contributions.
        peak_point = scale_points[peak]
        points = [peak_point] if lower_x < peak_point < upper_x else []

    def integrand(x: float) -> float:
        return math.exp(log_integrand(x) - log_scale)

    total = 0.0
    for lower, upper in zip([lower_x, *points], [*points, upper_x]):
        result = quad(
            integrand, lower, upper, epsabs=1e-12, epsrel=1e-9,
            limit=150, full_output=True,
        )
        if len(result) != 3 or not math.isfinite(result[0]) or result[0] < 0:
            message = result[3] if len(result) > 3 else "invalid integral"
            raise RuntimeError(f"Bivariate normal rectangle integration failed: {message}")
        total += result[0]
    probability = math.exp(log_scale + math.log(total)) if total > 0 else 0.0
    marginal_bound = math.exp(min(log_x_mass, log_y_mass))
    if not math.isfinite(probability) or probability > marginal_bound * (1 + 1e-8):
        raise RuntimeError("Bivariate normal rectangle integration produced an invalid probability")
    return probability


def _prepare_polychoric_cell_probabilities(
    lower_x: ArrayLike, upper_x: ArrayLike,
    lower_y: ArrayLike, upper_y: ArrayLike,
) -> Callable[[float], np.ndarray]:
    """Prepare fast, deterministic probabilities for fixed ordinal cells.

    Owen's T evaluates all four CDF corners in compiled array operations.
    Constants are prepared once per item pair. Cells that lose precision in
    the corner subtraction fall back to direct conditional quadrature.
    Results include the same float.tiny floor used by the log likelihood.
    """
    bounds = np.broadcast_arrays(*[
        np.asarray(bound, dtype=float) for bound in (lower_x, upper_x, lower_y, upper_y)
    ])
    shape = bounds[0].shape
    lower_x, upper_x, lower_y, upper_y = [bound.ravel() for bound in bounds]

    # Reflect intervals toward the negative side to reduce complement
    # cancellation. Reflecting just one variable changes the sign of rho.
    flip_x, flip_y = upper_x > -lower_x, upper_y > -lower_y
    lx, ux = np.where(flip_x, -upper_x, lower_x), np.where(flip_x, -lower_x, upper_x)
    ly, uy = np.where(flip_y, -upper_y, lower_y), np.where(flip_y, -lower_y, upper_y)
    h = np.stack([ux, lx, ux, lx], axis=-1).ravel()
    k = np.stack([uy, uy, ly, ly], axis=-1).ravel()
    signs = np.repeat(np.where(flip_x ^ flip_y, -1.0, 1.0), 4)
    finite = np.isfinite(h) & np.isfinite(k)
    regular = finite & (h != 0) & (k != 0)
    one_zero = finite & ((h == 0) ^ (k == 0))
    both_zero = (h == 0) & (k == 0)
    hh, kk = h[regular], k[regular]
    with np.errstate(over="ignore"):
        ratio_kh, ratio_hk = kk / hh, hh / kk
    regular_sign, zero_sign, origin_sign = signs[regular], signs[one_zero], signs[both_zero]
    zero_argument = np.where(h[one_zero] == 0, k[one_zero], h[one_zero])
    zero_base = 0.5 * ndtr(zero_argument)
    regular_base = 0.5 * (ndtr(hh) + ndtr(kk))
    delta = 0.5 * ((hh < 0) != (kk < 0))
    base = np.zeros(h.shape)
    base[np.isposinf(h)] = ndtr(k[np.isposinf(h)])
    base[np.isposinf(k)] = ndtr(h[np.isposinf(k)])
    minimum_probability = np.finfo(float).tiny
    log_minimum_probability = math.log(minimum_probability)
    roundoff_scale = 40 * np.finfo(float).eps

    def evaluate(correlation: float) -> np.ndarray:
        if not math.isfinite(correlation) or abs(correlation) >= 1:
            raise ValueError("correlation must be finite and strictly between -1 and 1")
        residual_sd = math.sqrt((1 - correlation) * (1 + correlation))
        cdf, magnitudes = base.copy(), np.abs(base)
        # Phi_2(h,k) = (Phi(h)+Phi(k))/2 - T(h,a_h) - T(k,a_k) - delta.
        # Exact zeros and infinite bounds use their analytic limits.
        t_h = owens_t(hh, (ratio_kh - correlation * regular_sign) / residual_sd)
        t_k = owens_t(kk, (ratio_hk - correlation * regular_sign) / residual_sd)
        cdf[regular] = regular_base - t_h - t_k - delta
        magnitudes[regular] = regular_base + np.abs(t_h) + np.abs(t_k) + delta
        zero_term = owens_t(zero_argument, -correlation * zero_sign / residual_sd)
        cdf[one_zero] = zero_base - zero_term
        magnitudes[one_zero] = zero_base + np.abs(zero_term)
        cdf[both_zero] = np.arccos(-correlation * origin_sign) / (2 * np.pi)
        magnitudes[both_zero] = cdf[both_zero]

        probabilities = cdf.reshape(-1, 4) @ np.array([1.0, -1.0, -1.0, 1.0])
        # Track the terms before cancellation, rather than judging precision
        # from the final CDF values. Uncertain cells use the stable integrator.
        errors = roundoff_scale * magnitudes.reshape(-1, 4).sum(axis=1)
        reliable = (
            np.isfinite(probabilities) & (probabilities > 0) & (probabilities <= 1)
            & (errors <= 1e-8 * probabilities)
        )
        for index in np.flatnonzero(~reliable):
            # For rho >= 0, X-Y has variance 2(1-rho). Reflect Y otherwise.
            # Disjoint intervals force |X-Y| >= gap, giving an upper bound
            # that can certify a probability below the existing likelihood
            # floor. This avoids integrating negligible near-singular cells.
            ly_ref, uy_ref = (
                (-upper_y[index], -lower_y[index]) if correlation < 0
                else (lower_y[index], upper_y[index])
            )
            gap = max(lower_x[index] - uy_ref, ly_ref - upper_x[index], 0.0)
            log_bound = log_ndtr(-gap / math.sqrt(2 * (1 - abs(correlation))))
            if log_bound < log_minimum_probability:
                probabilities[index] = minimum_probability
            else:
                probabilities[index] = _bivariate_normal_rectangle_probability(
                    lower_x[index], upper_x[index], lower_y[index], upper_y[index], correlation
                )
        return np.maximum(probabilities, minimum_probability).reshape(shape)

    return evaluate
