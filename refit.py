"""Run from the repository root. All new draws stay under output/."""
import argparse
import os
from pathlib import Path

import numpy as np
import pymc as pm
import schwartz_acq as joint


def fit_joint(data, out, smoke):
    model = joint.build_model(data, correlate_svs_pvq=True, bidr_residual_pair=True)
    iterations = 2 if smoke else 70000
    with model:
        approx = pm.fit(n=iterations, method='advi', random_seed=42, progressbar=False)
    if len(approx.hist) != iterations or not np.isfinite(approx.hist).all():
        raise RuntimeError('Incomplete joint fit')
    posterior = approx.sample(4 if smoke else 1000, random_seed=42).posterior
    fields = ('loadings acquiescence_loading acquiescence_share factor_correlation '
              'cutpoints_6 bidr_residual_correlation svs_pvq_acquiescence_correlation '
              'svs_pvq_acquiescence_covariance').split()
    arrays = {k: posterior[k].values[0] for k in fields}
    np.savez_compressed(out/'joint.npz', **arrays, items=joint.ITEMS,
                        instruments=joint.INSTRUMENTS, factor_names=joint.FACTOR_NAMES,
                        item_categories=joint.ITEM_CATEGORIES, respondents=len(data),
                        observed_responses=np.isfinite(data).sum(), iterations=iterations,
                        seed=42, bidr_residual_pair=' / '.join(joint.BIDR_RESIDUAL_PAIR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['check', 'smoke', 'joint', 'values', 'all'])
    stage = parser.parse_args().stage
    data = joint.load_responses(joint.DATA_PATH)
    assert data.shape == (224, 114) and np.isfinite(data).sum() == 25312
    out = Path('output/smoke' if stage == 'smoke' else 'output/refit')
    out.mkdir(exist_ok=True, parents=True)
    if stage in ('joint', 'all', 'smoke'):
        fit_joint(data, out, stage == 'smoke')
    if stage == 'joint':
        return
    # Two ADVI steps cannot calibrate the submodels. Smoke-test them with the saved calibration.
    os.environ['CALIBRATION'] = str(out) if stage == 'all' else 'models'
    from im_cfa_fits import ordered_probit as op
    for path in sorted(Path('models/starts').glob('*.npz')):
        value = path.stem
        responses, counts, signs = op.ordinal_data(joint.FACTOR_ITEMS[value] + op.IM)
        with np.load(path) as start:
            model, meta = op.ordinal_model(value, responses, counts, start)
            assert all(rv.name in start or rv.name == 'category_position' or rv.name.startswith('cutpoints_') for rv in model.free_RVs)
        print(value, len(responses), flush=True)
        if stage != 'all':
            with np.load(Path('models')/path.name) as original:
                np.testing.assert_allclose(meta['response_shift_covariance'], original['response_shift_covariance'])
                np.testing.assert_allclose(original['im_loading'], np.broadcast_to(op.load_im_calibration(), original['im_loading'].shape))
        if stage == 'smoke' and value == 'Achievement':
            op.run_fit(value, 2, 4, 42, out)
        elif stage in ('all', 'values'):
            op.run_fit(value, 20000, 2000, 42, out)


if __name__ == '__main__':
    main()
