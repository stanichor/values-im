"""Fit each value's IM-CFA to ordinal responses with mean-field ADVI."""

from functools import partial
from importlib import import_module
from time import perf_counter

import numpy as np
import pymc as pm
import pytensor.tensor as pt
from pymc.pytensorf import compile as compile_pymc
from scipy.special import ndtri

from schwartz_acq import (
    BIDR_RESIDUAL_PAIR, DATA_PATH, FACTOR_ITEMS, ITEM_CATEGORIES, ITEMS, ITEM_SIGN, PROJECT_DIR, load_responses,
)

from .im_cfa_achievement import (
    IM, IM_CALIBRATION_PATH, VALUE_INSTRUMENTS, build_model,
    load_im_calibration, load_im_residual_calibration, load_response_shift_calibration,
)


def ordinal_data(items):
    """Use the normal-score CFA's complete cases, with categories in keyed order."""
    indices = [ITEMS.index(item) for item in items]
    raw = load_responses(DATA_PATH)[:, indices]
    raw = raw[np.isfinite(raw).all(axis=1)].astype(int)
    counts = ITEM_CATEGORIES[indices]
    signs = ITEM_SIGN[indices]
    return np.where(signs < 0, counts - 1 - raw, raw), counts, signs


def add_ordered_probit_likelihood(responses, counts, correlation):
    """Integrate a multivariate normal over each observed response rectangle.

    Uniform positions give independent truncated standard-normal coordinates
    inside each rectangle. Its product of marginal masses and the joint-to-
    independent density ratio give the exact likelihood when integrated.
    """
    position = pm.Uniform("category_position", 0, 1, shape=responses.shape)
    latent = pt.zeros_like(position)
    log_margin = pt.as_tensor_variable(0.0)
    root_two = np.sqrt(2.0)
    min_prob = np.finfo(float).tiny
    for count in np.unique(counts):
        columns = np.flatnonzero(counts == count)
        categories = responses[:, columns]
        tally = np.stack([1 + np.bincount(column, minlength=count) for column in categories.T])
        initial = ndtri(np.cumsum(tally, axis=1)[:, :-1] / tally.sum(axis=1, keepdims=True))
        cutpoints = pm.Normal(
            f"cutpoints_{count}", mu=ndtri(np.arange(1, count) / count), sigma=1.0,
            shape=initial.shape, transform=pm.distributions.transforms.ordered, initval=initial,
        )
        zeros = pt.zeros((len(columns), 1))
        ones = pt.ones_like(zeros)
        cdf = pt.concatenate((zeros, 0.5 * pt.erfc(-cutpoints / root_two), ones), axis=1)
        survival = pt.concatenate((ones, 0.5 * pt.erfc(cutpoints / root_two), zeros), axis=1)
        item = np.arange(len(columns))[None, :]
        lower, upper = cdf[item, categories], cdf[item, categories + 1]
        survival_lower, survival_upper = survival[item, categories], survival[item, categories + 1]
        mass = pt.where(upper <= survival_lower, upper - lower, survival_lower - survival_upper)
        log_margin = log_margin + pt.log(pt.maximum(mass, min_prob)).sum()

        fraction = position[:, columns]
        p = (1 - fraction) * lower + fraction * upper
        q = (1 - fraction) * survival_lower + fraction * survival_upper
        tail = pt.maximum(pt.where(p <= q, p, q), min_prob)
        quantile = root_two * pt.erfcinv(2 * tail)
        latent = pt.set_subtensor(latent[:, columns], pt.where(p <= q, -quantile, quantile))

    lower = pt.linalg.cholesky(correlation)
    whitened = pt.linalg.solve_triangular(lower, latent.T, lower=True)
    log_ratio = 0.5 * (pt.sum(latent**2) - pt.sum(whitened**2)) - len(responses) * pt.log(pt.diag(lower)).sum()
    pm.Potential("ordered_probit_log_likelihood", log_margin + log_ratio)


def ordinal_model(value, responses, counts, baseline):
    slug = value.lower().replace("-", "_")
    specification = import_module(f".im_cfa_{slug}", package=__package__)
    value_items = FACTOR_ITEMS[value]
    items = value_items + IM
    im = load_im_calibration()
    fixed_residual = load_im_residual_calibration()
    shifts, shift_correlation, shift_covariance = load_response_shift_calibration(value_items)
    if (
        baseline["item_codes"].tolist() != items
        or baseline["sample_size"].item() != len(responses)
        or baseline["residual_pairs"].tolist() != [list(pair) for pair in specification.RESIDUAL_PAIRS]
    ):
        raise ValueError(f"The current {value} specification and normal-score archive disagree.")

    residual_prior = getattr(specification, "residual_prior", None)
    if value in ("Benevolence", "Power"):
        residual_prior = partial(residual_prior, fixed_residual)
    model = build_model(
        responses, im, shift_covariance, value=value,
        residual_pairs=specification.RESIDUAL_PAIRS, residual_prior=residual_prior,
        value_covariance_prior=getattr(specification, f"{slug}_covariance_prior", None),
        im_residual_correlation=fixed_residual,
        add_likelihood=partial(add_ordered_probit_likelihood, responses, counts),
    )
    metadata = {
        "value": value,
        "item_codes": np.array(items),
        "category_counts": counts,
        "sample_size": len(responses),
        "residual_pairs": np.array(specification.RESIDUAL_PAIRS),
        "residual_prior": specification.RESIDUAL_PRIOR,
        "im_calibration_source": IM_CALIBRATION_PATH.name,
        "im_residual_pair": np.array(BIDR_RESIDUAL_PAIR),
        "im_residual_correlation": fixed_residual,
        "response_shift_instruments": np.array(VALUE_INSTRUMENTS),
        "response_shift_loadings": shifts,
        "response_shift_correlation": shift_correlation,
        "response_shift_covariance": shift_covariance,
        "bidr_response_shift_loading": np.sqrt(shift_covariance[-1, -1]),
    }
    return model, metadata


def category_correlation_check(samples, responses, counts, signs, seed):
    """Compare observed and replicated correlations of the original integer categories."""
    rng = np.random.default_rng(seed)
    latent_correlation = samples["item_correlation"]
    size = min(800, len(latent_correlation))
    selected = rng.choice(len(latent_correlation), size=size, replace=False)
    lower = np.linalg.cholesky(latent_correlation[selected])
    latent = rng.standard_normal((size, *responses.shape)) @ lower.transpose(0, 2, 1)
    categories = np.empty(latent.shape, dtype=int)
    for count in np.unique(counts):
        columns = np.flatnonzero(counts == count)
        cutpoints = samples[f"cutpoints_{count}"][selected]
        categories[:, :, columns] = (latent[:, :, columns, None] > cutpoints[:, None, :, :]).sum(axis=-1)
    observed = np.corrcoef(responses, rowvar=False) * np.outer(signs, signs)
    centered = categories - categories.mean(axis=1, keepdims=True)
    sd = categories.std(axis=1, keepdims=True)
    variable = (sd > 0).all(axis=(1, 2))
    if not np.any(variable):
        raise ValueError("All posterior predictive datasets contained a constant item.")
    standardized = centered[variable] / sd[variable]
    replicated = standardized.transpose(0, 2, 1) @ standardized / len(responses) * np.outer(signs, signs)
    fitted = replicated.mean(axis=0)
    upper = np.triu_indices(len(counts), 1)
    observed_gaps = (observed - fitted)[upper]
    replicated_gaps = replicated[:, upper[0], upper[1]] - fitted[upper]
    rms = np.sqrt(np.mean(observed_gaps**2))
    maximum = np.max(np.abs(observed_gaps))
    return {
        "observed_category_correlation": observed,
        "fitted_category_correlation": fitted,
        "category_correlation_rms": rms,
        "predictive_replications": len(replicated),
        "predictive_degenerate_replications": size - len(replicated),
        "predictive_rms_at_least_observed": np.sum(np.sqrt(np.mean(replicated_gaps**2, axis=1)) >= rms),
        "predictive_max_at_least_observed": np.sum(np.max(np.abs(replicated_gaps), axis=1) >= maximum),
    }


def run_fit(value, iterations, draws, seed, output_root):
    items = FACTOR_ITEMS[value] + IM
    responses, counts, signs = ordinal_data(items)
    baseline_path = PROJECT_DIR / "models" / "starts" / f"{value}.npz"
    with np.load(baseline_path) as archive:
        baseline = dict(archive)
    model, metadata = ordinal_model(value, responses, counts, baseline)
    start = {rv.name: baseline[rv.name] for rv in model.free_RVs if rv.name in baseline}
    start_sigmas = {
        variable.name: 1.6 if rv.name == "category_position" else 0.15
        for rv, variable in model.rvs_to_values.items() if rv in model.free_RVs
    }
    output = output_root / f"{value}.npz"
    started = perf_counter()

    def progress(_approx, loss, iteration):
        if iteration == 1 or iteration % 5000 == 0 or iteration == iterations:
            print(f"{value} {iteration:,}/{iterations:,}, loss {np.mean(loss[-500:]):.1f}, "
                  f"{perf_counter() - started:.1f}s elapsed", flush=True)

    with model:
        approximation = pm.fit(
            n=iterations, method="advi", random_seed=seed, progressbar=False,
            start=start, start_sigma=start_sigmas, callbacks=[progress],
        )
    loss = approximation.hist
    if len(loss) != iterations or not np.isfinite(loss).all():
        raise ValueError(f"{value} ADVI did not finish with a finite loss history.")
    variables = [rv for rv in [*model.free_RVs, *model.deterministics] if rv.name != "category_position"]
    posterior = compile_pymc(
        [], approximation.sample_node(variables, size=draws), random_seed=seed,
    )()
    samples = {rv.name: result for rv, result in zip(variables, posterior, strict=True)}
    if not all(np.isfinite(values).all() for values in samples.values()):
        raise ValueError(f"{value} produced nonfinite posterior draws.")
    if draws >= 800:
        metadata.update(category_correlation_check(samples, responses, counts, signs, seed))
    np.savez_compressed(output, **samples, **metadata, item_signs=signs, loss=loss, iterations=iterations, seed=seed)
