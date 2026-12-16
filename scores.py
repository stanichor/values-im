"""Score the two opposite BIDR patterns under the joint ordinal model."""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import ndtr, owens_t


def cdf(h, k, rho):
    """Bivariate normal CDF with draw-specific correlation, via Owen's T."""
    scale = np.sqrt(1 - rho**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        first = owens_t(h, (k/h - rho)/scale)
        second = owens_t(k, (h/k - rho)/scale)
    result = (ndtr(h)+ndtr(k))/2 - first - second - (np.signbit(h) != np.signbit(k))*.5
    result = np.where(h == 0, ndtr(k)/2 + owens_t(k, rho/scale), result)
    return np.where(k == 0, ndtr(h)/2 + owens_t(h, rho/scale), result)


def im_scores(fit):
    # Original item direction. Items 3 and 8 occupy positions 1 and 3.
    codes = [f'ds_Des_sociale_{i}' for i in (2, 3, 6, 8, 10, 13, 15, 16)]
    idx = [fit['items'].tolist().index(code) for code in codes]
    assert fit['bidr_residual_pair'].item() == ' / '.join([codes[1], codes[3]])
    cols = np.searchsorted(np.flatnonzero(fit['item_categories'] == 6), idx)
    cuts = fit['cutpoints_6'][:, cols]
    beta = fit['loadings'][:, None, idx]
    shift = fit['acquiescence_loading'][:, None, 0, None]
    sd = np.sqrt(1 - beta**2 - shift**2)
    rho = fit['bidr_residual_correlation'][:, None]
    x, weights = hermegauss(56)
    scores = []
    for high in (False, True):
        # 5 = Agree, 2 = Disagree. Only items 6 and 10 are positively keyed.
        category = np.where(np.isin(np.arange(8), [2, 4]) == high, 5, 2)
        mass = np.zeros_like(x)
        for a, weight in zip(*hermegauss(7)):
            mean = beta*x[None, :, None] + shift*a
            lo, hi = [(cuts[:, None, np.arange(8), category-j]-mean)/sd for j in (2, 1)]
            prob = ndtr(hi) - ndtr(lo)
            l, h = lo[:, :, 1], hi[:, :, 1]
            m, u = lo[:, :, 3], hi[:, :, 3]
            prob[:, :, 1] = cdf(h,u,rho)-cdf(h,m,rho)-cdf(l,u,rho)+cdf(l,m,rho)
            prob[:, :, 3] = 1
            mass += weight * weights * prob.prod(axis=2).sum(axis=0)
        # Integrate likelihood over draws and BIDR response shift before normalizing.
        scores.append(mass @ x / mass.sum())
    return np.array(scores)
