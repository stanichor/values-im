"""Rebuild the post tables and check the archived draws against the website."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scores import im_scores


def summary(draws):
    ordered = np.sort(draws)
    n = int(.9 * len(draws))
    i = np.argmin(ordered[n:] - ordered[:-n])
    return float(draws.mean()), ordered[i], ordered[i+n]


def interval(lo, hi):
    def fmt(x):
        return ('−' if x < -.005 else '') + f'{abs(x):.2f}'.removeprefix('0')
    return f'[{fmt(lo)}, {fmt(hi)}]'


def ratings(fit, levels):
    slopes = fit['im_cross_loading']
    counts = fit['category_counts']
    shifts = np.diag(fit['response_shift_covariance'])
    assert np.all(fit['item_signs'][:slopes.shape[1]] == 1)
    for instrument, count, minimum in [('SVS', 9, -1), ('PVQ', 6, 1)]:
        all_cols = np.flatnonzero(counts == count)
        cols = all_cols[all_cols < slopes.shape[1]]
        if not len(cols):
            continue
        cuts = fit[f'cutpoints_{count}'][:, np.searchsorted(all_cols, cols)]
        assert np.all(np.diff(cuts, axis=-1) > 0)
        beta = slopes[:, cols]
        # Condition on IM and zero shift. Integrate the other Gaussian components.
        sd = np.sqrt(1 - shifts[cols] - beta**2)
        z = (beta[:, :, None, None]*levels - cuts[:, :, :, None])/sd[:, :, None, None]
        scores = (minimum + ndtr(z).sum(axis=2)).mean(axis=1)
        low, high = scores.mean(axis=0)
        yield instrument, high, low, *summary(scores[:, 1]-scores[:, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit', action='store_true', help='summarize fresh fits without exact checks')
    fresh = parser.parse_args().refit
    out = Path('output/new' if fresh else 'output/replay')
    out.mkdir(exist_ok=True, parents=True)
    source = Path('output/refit' if fresh else 'models')
    ref = json.loads(Path('results/reference.json').read_text())
    def save(name, header, rows):
        with (out/name).open('w', newline='') as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(rows)

    def check(actual, expected, tol=1e-10):
        if not fresh:
            np.testing.assert_allclose(actual, expected, rtol=0, atol=tol)

    joint = np.load(source/'joint.npz')
    matrix = joint['factor_correlation'].mean(axis=0)
    names = joint['factor_names'].tolist()
    assert names == ref['names']
    for i, row in enumerate(ref['matrix']):
        check(matrix[i, :len(row)], row, .005)
    save('correlations.csv', 'factor '+' '.join(n.replace(' ', '_') for n in names),
         [[n, *row] for n, row in zip(names, matrix, strict=True)])
    levels = im_scores(joint).round(8)
    check(levels, [-1.61182053, 1.22249188])
    shares = joint['acquiescence_share'].mean(axis=0)*100
    rho = joint['svs_pvq_acquiescence_correlation'].mean()
    check(shares, [.065205, 24.229543, 11.240118], .000001)
    check(rho, .69, .005)
    print('BIDR, SVS, PVQ percentages', shares, 'shift correlation', rho, 'IM scores', levels)
    metrics = dict(zip(joint['instruments'].tolist(), shares))
    metrics.update(shift_r=rho, low_im=levels[0], high_im=levels[1])
    items, groups, profiles = [], [], {}
    for value, domain in ref['domains'].items():
        with np.load(source/f'{value}.npz') as fit:
            keys = [k for k in fit if k.endswith('_loading') and k not in
                    ('im_loading', 'im_cross_loading', 'bidr_response_shift_loading', 'security_loading')]
            # Match the two named subfactors in display order.
            if len(keys) == 2:
                first = ('dominance', 'safety_order', 'independence', 'religion_customs', 'nature_beauty')
                keys.sort(key=lambda k: not any(part in k for part in first))
            assert len(keys) == len(domain['factors'])
            loadings = np.column_stack([fit[k].mean(axis=0) for k in keys])
            slopes = fit['im_cross_loading']
            assert slopes.shape[1] == len(domain['items'])
            for i, samples in enumerate(slopes.T):
                code = str(fit['item_codes'][i])
                x, label, coefficients = domain['items'][code]
                mean, lo, hi = summary(samples)
                check(mean, x)
                check([*loadings[i], mean], [t or 0 for t in coefficients], .00000051)
                if not fresh:
                    assert interval(lo, hi) == label, code
                entries = [field for pair in zip(domain['factors'], loadings[i]) for field in pair]
                items.append([value, code, mean, lo, hi, *entries, *(['',''] if len(keys)==1 else [])])
            mean, lo, hi = summary(slopes.mean(axis=1))
            row = next(r for r in ref['means'] if r['group'] == value)
            check(mean, row['x'])
            if not fresh:
                assert interval(lo, hi) == row['interval']
            groups.append([value, int(fit['sample_size']), mean, lo, hi])
            for q, high, low, gap, lower, upper in ratings(fit, levels):
                profiles.setdefault(q, {})[value] = [high, low, gap, lower, upper]
    metrics['median_absolute_im'] = float(np.median([abs(r[2]) for r in items]))
    assert len(items) == len({r[1] for r in items}) == 98
    check(metrics['median_absolute_im'], .10448068, 1e-8)
    save('loadings.csv', 'value item im lower90 upper90 factor1 loading1 factor2 loading2', items)
    save('means.csv', 'value n im lower90 upper90', groups)
    rows = []
    for q, expected in ref['ratings'].items():
        data = profiles[q]
        ranks = [sorted(data, key=lambda v: -data[v][i]) for i in (0, 1)]
        for value, *numbers in expected:
            high, low, gap, lower, upper = data[value]
            check([high, low, -upper, -lower], numbers)
            rows.append([q, value, high, low, gap, lower, upper, *[r.index(value)+1 for r in ranks]])
    save('ratings.csv', 'instrument value high low high_minus_low lower90 upper90 high_rank low_rank', rows)
    (out/'summary.json').write_text(json.dumps(metrics, indent=2)+'\n')
    print(len(items), 'items,', len(groups), 'domains,', len(rows), 'ratings in', out)


if __name__ == '__main__':
    main()
