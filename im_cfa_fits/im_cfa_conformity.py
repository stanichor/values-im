"""Fit Conformity and Impression Management with calibrated SVS and PVQ response shifts."""

import pymc as pm
import pytensor.tensor as pt

from .priors import uniform_residual_triplet


RESIDUAL_PAIRS = [
    ("PVQ_7", "SVS_47r"),   # Following rules / Obedient
    ("PVQ_28", "SVS_40r"),  # Respecting elders
    ("PVQ_7", "PVQ_16"),    # Following rules / Behaving properly
    ("PVQ_7", "ds_Des_sociale_6"),  # Following rules / Always obeying laws
    ("SVS_47r", "ds_Des_sociale_6"),  # Obedient / Always obeying laws
    ("PVQ_16", "ds_Des_sociale_6"),  # Behaving properly / Always obeying laws
    ("PVQ_7", "ds_Des_sociale_10"),  # Following rules / Never dropping litter
    ("PVQ_36", "SVS_11r"),  # Being polite / Politeness
    ("PVQ_28", "SVS_47r"),  # Obedience and respect for elders / Obedient
]
RESIDUAL_PRIOR = "joint uniform over (-1, 1)^9 subject to positive definiteness"


def residual_prior():
    """Put constant joint density on the nine admissible residual correlations."""
    triplet = uniform_residual_triplet(
        first="rules_obedient_residual_correlation", disjoint="respecting_elders_residual_correlation",
        second_fraction="rules_behaving_properly_residual_fraction",
    )
    obedient_laws = pm.Uniform("obedient_laws_residual_correlation", -1, 1)
    proper_laws_scale = pt.sqrt(1 - obedient_laws**2)
    proper_laws_fraction = pm.Uniform("behaving_properly_laws_residual_fraction", -1, 1)
    proper_laws = proper_laws_scale * proper_laws_fraction

    # Obedient and Behaving Properly have zero residual correlation. Conditioning on both
    # leaves a two-item block for Following Rules and Always Obeying Laws.
    rules_obedient = triplet[0]
    rules_proper = triplet[2]
    rules_laws_center = rules_obedient * obedient_laws + rules_proper * proper_laws
    rules_variance = 1 - rules_obedient**2 - rules_proper**2
    laws_variance = 1 - obedient_laws**2 - proper_laws**2
    rules_laws_scale = pt.sqrt(rules_variance * laws_variance)
    rules_laws_partial = pm.Uniform("rules_laws_partial_residual_correlation", -1, 1)
    rules_laws = rules_laws_center + rules_laws_scale * rules_laws_partial
    pm.Potential("law_obedience_prior_jacobian", pt.log(proper_laws_scale) + pt.log(rules_laws_scale))

    # Never Dropping Litter connects only to Following Rules. Its residual correlation must
    # fit within the variance of Following Rules conditional on the other three items.
    litter_scale = pt.sqrt(rules_variance * (1 - rules_laws_partial**2))
    litter_fraction = pm.Uniform("rules_litter_residual_fraction", -1, 1)
    rules_litter = litter_scale * litter_fraction
    pm.Potential("rules_litter_prior_jacobian", pt.log(litter_scale))

    # The new obedience pair joins two blocks. The diagonal of the inverse in each
    # block gives the reciprocal variance of that item conditional on its block.
    laws_link = obedient_laws / pt.sqrt(laws_variance)
    rules_conditional_sd = litter_scale * pt.sqrt(1 - litter_fraction**2)
    rules_link = (rules_obedient - rules_laws_partial * pt.sqrt(rules_variance) * laws_link) / rules_conditional_sd
    obedient_precision = 1 + laws_link**2 + rules_link**2
    obedience_scale = pt.sqrt((1 - triplet[1]**2) / obedient_precision)
    obedience_fraction = pm.Uniform("cross_questionnaire_obedience_residual_fraction", -1, 1)
    pm.Potential("cross_questionnaire_obedience_prior_jacobian", pt.log(obedience_scale))
    obedience = obedience_scale * obedience_fraction
    politeness = pm.Uniform("cross_questionnaire_politeness_residual_correlation", -1, 1)
    return pt.concatenate((
        triplet,
        pt.stack((rules_laws, obedient_laws, proper_laws, rules_litter, politeness, obedience)),
    ))
