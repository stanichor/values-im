"""Build a Bayesian Achievement CFA with item-level Impression Management loadings."""

from functools import partial

import numpy as np
import pymc as pm
import pytensor.tensor as pt

from schwartz_acq import (
    BIDR_RESIDUAL_PAIR,
    FACTOR_ITEMS,
    ITEM_SIGN,
    ITEMS,
    PROJECT_DIR,
)

from .priors import uniform_residual_triplet


ACHIEVEMENT = FACTOR_ITEMS["Achievement"]
IM = FACTOR_ITEMS["Impression Management"]
RESIDUAL_PAIRS = [
    ("PVQ_4", "PVQ_13"),
    ("PVQ_24", "SVS_34r"),
    ("PVQ_32", "ds_Des_sociale_3"),
    ("SVS_39r", "ds_Des_sociale_3"),
]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^4 subject to positive definiteness with the fixed BIDR pair"
import os
IM_CALIBRATION_PATH = PROJECT_DIR / os.environ.get("CALIBRATION", "models") / "joint.npz"
VALUE_INSTRUMENTS = ("SVS", "PVQ")


def load_im_calibration() -> np.ndarray:
    """Use joint-fit posterior means oriented to the keying of the keyed scores."""
    with np.load(IM_CALIBRATION_PATH, allow_pickle=False) as fit:
        columns = {item: i for i, item in enumerate(fit["items"])}
        loadings = fit["loadings"][:, [columns[item] for item in IM]].mean(axis=0)
    keyed = loadings * ITEM_SIGN[[ITEMS.index(item) for item in IM]]
    if not np.all((keyed > 0) & (keyed < 1)):
        raise ValueError("The joint fit must give each keyed IM item a loading between 0 and 1.")
    return keyed


def load_im_residual_calibration() -> float:
    """Read the fixed residual correlation on the keyed BIDR score scale."""
    with np.load(IM_CALIBRATION_PATH, allow_pickle=False) as fit:
        pair = tuple(fit["bidr_residual_pair"].item().split(" / "))
        if pair != BIDR_RESIDUAL_PAIR:
            raise ValueError("The joint fit must contain the specified BIDR residual pair.")
        residual = float(fit["bidr_residual_correlation"].mean())
    if not -1 < residual < 1:
        raise ValueError("The calibrated BIDR residual correlation must be between −1 and 1.")
    return residual * int(ITEM_SIGN[[ITEMS.index(item) for item in pair]].prod())


def load_response_shift_calibration(value_items=ACHIEVEMENT) -> tuple[np.ndarray, float, np.ndarray]:
    """Build keyed item covariance from the calibrated SVS, PVQ, and BIDR shifts."""
    with np.load(IM_CALIBRATION_PATH, allow_pickle=False) as fit:
        instruments = fit["instruments"].tolist()
        by_instrument = fit["acquiescence_loading"].mean(axis=0)
        loadings = by_instrument[[instruments.index(instrument) for instrument in VALUE_INSTRUMENTS]]
        bidr_loading = by_instrument[instruments.index("BIDR")]
        rho = float(fit["svs_pvq_acquiescence_correlation"].mean())
    if not np.all((loadings > 0) & (loadings < 1)) or not 0 <= bidr_loading < 1 or not -1 < rho < 1:
        raise ValueError("The calibrated response shifts must have valid loadings and correlation.")
    shift_loadings = np.zeros((len(value_items) + len(IM), len(VALUE_INSTRUMENTS)))
    for i, item in enumerate(value_items):
        instrument = VALUE_INSTRUMENTS.index(item.split("_", 1)[0])
        shift_loadings[i, instrument] = loadings[instrument]
    correlation = np.array([[1, rho], [rho, 1]])
    covariance = shift_loadings @ correlation @ shift_loadings.T
    bidr_keyed_loadings = bidr_loading * ITEM_SIGN[[ITEMS.index(item) for item in IM]]
    covariance[len(value_items):, len(value_items):] = np.outer(bidr_keyed_loadings, bidr_keyed_loadings)
    return loadings, rho, covariance


def _achievement_residual_prior(fixed_bidr_correlation: float):
    """Scale the two overlapping correlations to the disk left by the fixed BIDR pair."""
    triplet = uniform_residual_triplet(
        first="getting_ahead_taking_advantage_fraction",
        disjoint="abilities_impressing_residual_correlation",
        second_fraction="influential_taking_advantage_fraction",
    )
    ambition = pm.Uniform("ambition_residual_correlation", -1, 1)
    radius = np.sqrt(1 - fixed_bidr_correlation**2)
    return pt.stack((triplet[1], ambition, radius * triplet[0], radius * triplet[2]))


def build_model(
    scores: np.ndarray, im_calibration: np.ndarray, response_shift_covariance: np.ndarray | None = None,
    *, value="Achievement", residual_pairs=RESIDUAL_PAIRS, residual_prior=None, value_covariance_prior=None,
    im_residual_correlation: float | None = None, add_likelihood=None,
) -> pm.Model:
    """Build the CFA covariance and attach a likelihood for the observed items."""
    value_items = FACTOR_ITEMS[value]
    items = value_items + IM
    value_item_dim = f"{value.lower()}_item"
    n_people = len(scores)
    if response_shift_covariance is None:
        response_shift_covariance = np.zeros((len(items), len(items)))
    available_variance = 1 - np.diag(response_shift_covariance)
    available_value_variance = available_variance[:len(value_items)]
    im_residual_variance = available_variance[len(value_items):] - im_calibration**2
    if np.any(im_residual_variance <= 0):
        raise ValueError("The fixed IM loadings and BIDR shift must leave positive residual variances.")
    left, right = map(np.array, zip(*(
        (items.index(first), items.index(second)) for first, second in residual_pairs
    )))
    residual_limit = 1.0
    if im_residual_correlation is not None:
        if not -1 < im_residual_correlation < 1:
            raise ValueError("The fixed BIDR residual correlation must be between −1 and 1.")
        fixed_pair = set(BIDR_RESIDUAL_PAIR)
        if any(set(pair) == fixed_pair for pair in residual_pairs):
            raise ValueError("The calibrated BIDR residual pair is already fixed.")
    if residual_prior is None and value == "Achievement" and list(residual_pairs) == RESIDUAL_PAIRS:
        residual_prior = partial(_achievement_residual_prior, im_residual_correlation or 0.0)
    if residual_prior is None:
        if len(set(left) | set(right)) != 2 * len(residual_pairs):
            raise ValueError("Overlapping free residual pairs require a joint prior.")
        if im_residual_correlation is not None:
            shares_fixed_item = np.array([bool(fixed_pair.intersection(pair)) for pair in residual_pairs])
            if shares_fixed_item.sum() > 1:
                raise ValueError("Multiple free pairs connected to the fixed BIDR pair require a joint prior.")
            if shares_fixed_item.any():
                # With two edges in a three-item block, their squared correlations must sum to less than one.
                residual_limit = np.where(shares_fixed_item, np.sqrt(1 - im_residual_correlation**2), 1.0)
    coords = {
        value_item_dim: value_items,
        "im_item": IM,
        "item": items,
        "other_item": items,
        "residual_pair": [f"{left} / {right}" for left, right in residual_pairs],
    }
    with pm.Model(coords=coords) as model:
        if value_covariance_prior is None:
            value_loading = pm.Uniform(
                f"{value.lower()}_loading", 0, np.sqrt(available_value_variance), dims=value_item_dim,
            )
            value_covariance = pt.outer(value_loading, value_loading)
        else:
            value_covariance = value_covariance_prior(value_items, available_value_variance)
        im = pm.Deterministic("im_loading", pt.as_tensor_variable(im_calibration), dims="im_item")
        cross_fraction = pm.Uniform("cross_fraction", -1, 1, dims=value_item_dim)

        # Allocate variance to the calibrated shift, value factor, and IM in that order.
        remaining_variance = available_value_variance - pt.diagonal(value_covariance)
        cross = pm.Deterministic(
            "im_cross_loading", cross_fraction * pt.sqrt(remaining_variance), dims=value_item_dim,
        )
        im_loadings = pt.concatenate((cross, im))
        trait_covariance = pt.outer(im_loadings, im_loadings)
        trait_covariance = pt.inc_subtensor(trait_covariance[:len(value_items), :len(value_items)], value_covariance)
        residual_variance = pt.concatenate((remaining_variance * (1 - cross_fraction**2), im_residual_variance))
        if residual_prior is None:
            residual_rho = pm.Uniform("residual_correlation", -residual_limit, residual_limit, dims="residual_pair")
        else:
            residual_rho = pm.Deterministic("residual_correlation", residual_prior(), dims="residual_pair")
        residual_covariance = residual_rho * pt.sqrt(residual_variance[left] * residual_variance[right])
        residual_matrix = pt.diag(residual_variance)
        residual_matrix = pt.set_subtensor(residual_matrix[left, right], residual_covariance)
        residual_matrix = pt.set_subtensor(residual_matrix[right, left], residual_covariance)
        if im_residual_correlation is not None:
            a, b = (items.index(code) for code in BIDR_RESIDUAL_PAIR)
            covariance = im_residual_correlation * pt.sqrt(residual_variance[a] * residual_variance[b])
            residual_matrix = pt.set_subtensor(residual_matrix[a, b], covariance)
            residual_matrix = pt.set_subtensor(residual_matrix[b, a], covariance)
        predicted = pm.Deterministic(
            "item_correlation", trait_covariance + residual_matrix + response_shift_covariance,
            dims=("item", "other_item"),
        )
        if add_likelihood is None:
            # The centered score cross-product is sufficient for the Gaussian likelihood.
            data_cholesky = np.linalg.cholesky(scores.T @ scores / n_people)
            lower = pt.linalg.cholesky(predicted)
            whitened = pt.linalg.solve_triangular(lower, data_cholesky, lower=True)
            pm.Potential(
                "score_log_likelihood",
                -n_people * (pt.log(pt.diag(lower)).sum() + 0.5 * pt.sum(whitened**2)),
            )
        else:
            add_likelihood(predicted)
    return model
