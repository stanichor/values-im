"""Fit joint ordinal or normal-score factor models with mean-field ADVI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from scipy.special import ndtri


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "input/responses.csv"
INSTRUMENTS = ("BIDR", "SVS", "PVQ")
ITEMS = ([f"ds_Des_sociale_{i}" for i in range(1, 17)]
         + [f"SVS_{i}r" for i in range(1, 59)]
         + [f"PVQ_{i}" for i in range(1, 41)])
INSTRUMENT_BY_PREFIX = {"ds": 0, "SVS": 1, "PVQ": 2}
ITEM_INSTRUMENT = np.array([INSTRUMENT_BY_PREFIX[item.split("_", 1)[0]] for item in ITEMS])
ITEM_MINIMUM = np.array([1, -1, 1])[ITEM_INSTRUMENT]
ITEM_CATEGORIES = np.array([6, 9, 6])[ITEM_INSTRUMENT]
ITEM_SIGN = np.array([-1 if item in ['ds_Des_sociale_2', 'ds_Des_sociale_3', 'ds_Des_sociale_8', 'ds_Des_sociale_13', 'ds_Des_sociale_15', 'ds_Des_sociale_16'] else 1 for item in ITEMS])
BIDR_RESIDUAL_PAIR = ("ds_Des_sociale_3", "ds_Des_sociale_8")

FACTOR_ITEMS = {
    "Impression Management": [f"ds_Des_sociale_{i}" for i in [2, 3, 6, 8, 10, 13, 15, 16]],
    "Self-Deceptive Enhancement": [f"ds_Des_sociale_{i}" for i in [1, 4, 5, 7, 9, 11, 12, 14]],
    "Universalism": [f"PVQ_{i}" for i in [3, 8, 19, 23, 29, 40]] + [f"SVS_{i}r" for i in [1, 17, 24, 26, 29, 30, 35, 38]],
    "Benevolence": [f"PVQ_{i}" for i in [12, 18, 27, 33]] + [f"SVS_{i}r" for i in [33, 45, 49, 52, 54]],
    "Tradition": [f"PVQ_{i}" for i in [9, 20, 25, 38]] + [f"SVS_{i}r" for i in [18, 32, 36, 44, 51]],
    "Conformity": [f"PVQ_{i}" for i in [7, 16, 28, 36]] + [f"SVS_{i}r" for i in [11, 20, 40, 47]],
    "Security": [f"PVQ_{i}" for i in [5, 14, 21, 31, 35]] + [f"SVS_{i}r" for i in [8, 13, 15, 22, 56]],
    "Power": [f"PVQ_{i}" for i in [2, 17, 39]] + [f"SVS_{i}r" for i in [3, 12, 27, 46, 58]],
    "Achievement": [f"PVQ_{i}" for i in [4, 13, 24, 32]] + [f"SVS_{i}r" for i in [34, 39, 43, 55]],
    "Hedonism": [f"PVQ_{i}" for i in [10, 26, 37]] + [f"SVS_{i}r" for i in [4, 50, 57]],
    "Stimulation": [f"PVQ_{i}" for i in [6, 15, 30]] + [f"SVS_{i}r" for i in [9, 25, 37]],
    "Self-Direction": [f"PVQ_{i}" for i in [1, 11, 22, 34]] + [f"SVS_{i}r" for i in [5, 16, 31, 41, 53]],
    "Spirituality": [f"SVS_{i}r" for i in [2, 6, 7, 10, 14, 19, 21, 23, 28, 42, 48]],
}
FACTOR_NAMES = list(FACTOR_ITEMS)


def load_responses(path: Path) -> np.ndarray:
    """Read zero-based ordinal responses and preserve blank cells as NaN."""
    data = pd.read_csv(path, usecols=ITEMS, dtype=str, keep_default_na=False)[ITEMS]
    values = data.replace(r"^\s*$", np.nan, regex=True).apply(pd.to_numeric).to_numpy(dtype=float)
    responses = values - ITEM_MINIMUM
    observed = ~np.isnan(responses)
    valid = (np.floor(responses) == responses) & (responses >= 0) & (responses < ITEM_CATEGORIES)
    if np.any(observed & ~valid):
        row, item = np.argwhere(observed & ~valid)[0]
        raise ValueError(f"Invalid response {values[row, item]:g} for {ITEMS[item]} on CSV row {row + 2}.")
    if not observed.any(axis=0).all():
        empty_items = [item for item, has_response in zip(ITEMS, observed.any(axis=0)) if not has_response]
        raise ValueError(f"No observed responses for {', '.join(empty_items)}.")
    return responses[observed.any(axis=1)]


def empirical_cumulative_probabilities(responses: np.ndarray) -> list[np.ndarray]:
    """Smooth each item's category counts, including unobserved categories."""
    probabilities = []
    for column, category_count in zip(responses.T, ITEM_CATEGORIES, strict=True):
        observed = column[~np.isnan(column)].astype(int)
        counts = 1 + np.bincount(observed, minlength=category_count)
        probabilities.append(np.r_[0, np.cumsum(counts) / counts.sum()])
    return probabilities


def within_item_normal_scores(responses: np.ndarray, cumulative: list[np.ndarray]) -> np.ndarray:
    """Map each observed category midpoint to a standardized score within its item."""
    scores = np.full_like(responses, np.nan)
    for j, probabilities in enumerate(cumulative):
        observed = ~np.isnan(responses[:, j])
        midpoints = (probabilities[:-1] + probabilities[1:]) / 2
        values = ndtri(midpoints)[responses[observed, j].astype(int)]
        if np.unique(values).size < 2:
            raise ValueError(f"Normal scoring requires at least two observed categories for {ITEMS[j]}.")
        # The Gaussian model fixes total item variance at one and has no item intercept.
        scores[observed, j] = (values - values.mean()) / values.std()
    return scores


def build_model(
    responses: np.ndarray, likelihood: str = "ordered-probit", *,
    correlate_svs_pvq: bool = False, bidr_residual_pair: bool = False,
) -> pm.Model:
    """Model observed cells with unit total variance on each item's latent scale."""
    if likelihood not in ("ordered-probit", "normal-score"):
        raise ValueError(f"Unknown likelihood {likelihood!r}.")

    factor_by_item = {item: k for k, items in enumerate(FACTOR_ITEMS.values()) for item in items}
    if set(factor_by_item) != set(ITEMS) or sum(map(len, FACTOR_ITEMS.values())) != len(ITEMS):
        raise ValueError("Each response column must be assigned to exactly one substantive factor.")
    item_factor = np.array([factor_by_item[item] for item in ITEMS])
    cumulative = empirical_cumulative_probabilities(responses)
    person, item = np.nonzero(~np.isnan(responses))
    coords = {
        "person": np.arange(len(responses)),
        "item": ITEMS,
        "factor": FACTOR_NAMES,
        "factor_other": FACTOR_NAMES,
        "instrument": INSTRUMENTS,
    }

    with pm.Model(coords=coords) as model:
        chol, factor_correlation, trait_sd = pm.LKJCholeskyCov(
            "trait_covariance",
            n=len(FACTOR_NAMES),
            eta=1.0,
            sd_dist=pm.HalfNormal.dist(1.0, shape=len(FACTOR_NAMES)),
            store_in_trace=False,
        )
        pm.Deterministic("factor_correlation", factor_correlation, dims=("factor", "factor_other"))
        trait_z = pm.Normal("trait_z", dims=("person", "factor"))
        theta = trait_z @ (chol / trait_sd[:, None]).T

        if correlate_svs_pvq:
            acquiescence_z = pm.Normal("acquiescence_z", dims=("person", "instrument"))
            svs_pvq_rho = pm.Uniform("svs_pvq_acquiescence_correlation", -1, 1)
            pvq = (
                svs_pvq_rho * acquiescence_z[:, 1]
                + pt.sqrt((1 - svs_pvq_rho) * (1 + svs_pvq_rho)) * acquiescence_z[:, 2]
            )
            # BIDR stays independent; SVS and PVQ each retain unit variance.
            acquiescence = pt.stack((acquiescence_z[:, 0], acquiescence_z[:, 1], pvq), axis=1)
        else:
            acquiescence = pm.Normal("acquiescence", dims=("person", "instrument"))
        acq_loading = pm.Uniform(
            "acquiescence_loading", 0, 1, dims="instrument", initval=np.full(len(INSTRUMENTS), 0.25),
        )
        acq_share = pm.Deterministic("acquiescence_share", acq_loading**2, dims="instrument")
        if correlate_svs_pvq:
            pm.Deterministic("svs_pvq_acquiescence_covariance", acq_loading[1] * acq_loading[2] * svs_pvq_rho)

        # Scale signed Uniform magnitudes by the variance left after acquiescence.
        magnitude = pm.Uniform("loading_magnitude", 0, 1, dims="item")
        remaining_variance = 1 - acq_share[ITEM_INSTRUMENT]
        loadings = pm.Deterministic(
            "loadings", ITEM_SIGN * magnitude * pt.sqrt(remaining_variance), dims="item",
        )
        residual_variance = pm.Deterministic(
            "residual_variance", remaining_variance * (1 - magnitude**2), dims="item",
        )

        # Acquiescence shifts all responses upward in their original coding.
        mean = (
            loadings[item] * theta[person, item_factor[item]]
            + acq_loading[ITEM_INSTRUMENT[item]] * acquiescence[person, ITEM_INSTRUMENT[item]]
        )
        sigma = pt.sqrt(residual_variance[item])
        if bidr_residual_pair:
            pair_columns = [ITEMS.index(code) for code in BIDR_RESIDUAL_PAIR]
            jointly_observed = np.isfinite(responses[:, pair_columns]).all(axis=1)[person]
            first, second = (np.flatnonzero(jointly_observed & (item == col)) for col in pair_columns)
            if not len(first):
                raise ValueError("The BIDR residual pair requires jointly observed responses.")

            rho = pm.Uniform("bidr_residual_correlation", -1, 1)
            a, b = pair_columns
            covariance = pm.Deterministic(
                "bidr_residual_covariance", rho * pt.sqrt(residual_variance[a] * residual_variance[b]),
            )
            pm.Deterministic("bidr_pair_correlation", loadings[a] * loadings[b] + acq_share[0] + covariance)

        if likelihood == "normal-score":
            scores = within_item_normal_scores(responses, cumulative)
            if bidr_residual_pair:
                pair_error = pm.Normal("bidr_pair_error", shape=len(first))
                # This allocation avoids a singular derivative at rho = 0 while
                # preserving both variances and the product of the two weights.
                smoothing = 0.05
                first_share = pt.sqrt(smoothing**2 + (1 - smoothing**2) * rho**2)
                first_weight = pt.sqrt(first_share)
                second_weight = rho / first_weight
                mean = pt.inc_subtensor(mean[first], sigma[first] * first_weight * pair_error)
                mean = pt.inc_subtensor(mean[second], sigma[second] * second_weight * pair_error)
                conditional_scale = pt.set_subtensor(sigma[first], sigma[first] * pt.sqrt(1 - first_share))
                sigma = pt.set_subtensor(conditional_scale[second], sigma[second] * pt.sqrt(1 - second_weight**2))
            pm.Normal("responses", mu=mean, sigma=sigma, observed=scores[person, item])
        else:
            # Group by category count so each likelihood handles all its observed cells at once.
            univariate = np.ones(len(person), dtype=bool)
            if bidr_residual_pair:
                from bivariate_probit import bivariate_probit_logp, category_bounds

                # A respondent with only one of the two answers stays in this likelihood.
                univariate[first] = False
                univariate[second] = False
            categories = ITEM_CATEGORIES[item]
            for count in np.unique(ITEM_CATEGORIES):
                group_items = np.flatnonzero(ITEM_CATEGORIES == count)
                observations = np.flatnonzero((categories == count) & univariate)
                item_index = np.searchsorted(group_items, item[observations])
                cutpoints = pm.Normal(
                    f"cutpoints_{count}",
                    mu=ndtri(np.arange(1, count) / count),
                    sigma=1.0,
                    shape=(len(group_items), count - 1),
                    transform=pm.distributions.transforms.ordered,
                    initval=np.stack([ndtri(cumulative[j][1:-1]) for j in group_items]),
                )
                pm.OrderedProbit(
                    f"responses_{count}",
                    eta=mean[observations],
                    cutpoints=cutpoints[item_index],
                    sigma=sigma[observations],
                    compute_p=False,
                    observed=responses[person[observations], item[observations]].astype(int),
                )
                if bidr_residual_pair and count == ITEM_CATEGORIES[a]:
                    first_bounds, second_bounds = (
                        category_bounds(
                            cutpoints[np.searchsorted(group_items, col)],
                            responses[person[rows], col].astype(int), mean[rows], sigma[rows],
                        )
                        for rows, col in zip((first, second), pair_columns, strict=True)
                    )
                    pm.Potential("bidr_pair_log_likelihood", bivariate_probit_logp(first_bounds, second_bounds, rho).sum())

    return model
