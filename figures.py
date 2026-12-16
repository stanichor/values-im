"""Redraw the empirical figures from replayed tables in a compact print layout."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path('output/new' if '--refit' in sys.argv else 'output/replay')
blue, red, grey = '#16568a', '#a03920', '#475364'


def read(name):
    with (root/name).open() as stream:
        return list(csv.DictReader(stream))


def save(fig, name):
    fig.text(.98, .012, 'Stanichor · Dec 2026', ha='right', color=grey, fontsize=9)
    fig.savefig(root/name, dpi=160, bbox_inches='tight')
    plt.close(fig)


rows = read('correlations.csv')
names = [r['factor'] for r in rows]
matrix = np.array([list(row.values())[1:] for row in rows], dtype=float)
fig, ax = plt.subplots(figsize=(9, 8))
ax.imshow(np.ma.masked_array(matrix, np.triu(np.ones_like(matrix), 1)),
          cmap='RdBu', vmin=-1, vmax=1)
for i, j in zip(*np.tril_indices(len(rows))):
    x = matrix[i, j]
    ax.text(j, i, f'{x:.2f}', ha='center', va='center', fontsize=8,
            color='white' if abs(x) > .55 else 'black')
ax.set_xticks(range(len(rows)), names, rotation=55, ha='right')
ax.set_yticks(range(len(rows)), names)
ax.set_title('Latent correlations', loc='left', weight='bold')
fig.subplots_adjust(bottom=.27)
save(fig, 'correlations.png')

groups = sorted(read('means.csv'), key=lambda row: -float(row['im']))
items = read('loadings.csv')
fig, ax = plt.subplots(figsize=(9, 6))
ax.axvline(0, color='#bac4d0', lw=1)
for i, group in enumerate(groups):
    name = group['value']
    offsets = []
    for row in sorted((r for r in items if r['value'] == name), key=lambda r: float(r['im'])):
        x = float(row['im'])
        dy = next(t for t in [0, 1, -1, 2, -2, 3, -3, 4, -4]
                  if all(t != y or x-a > .013 for a, y in offsets))
        offsets.append((x, dy))
        ax.scatter(x, i+dy*.15, s=22, color=blue if x >= 0 else red)
    ax.plot([float(group['im'])]*2, [i-.32, i+.32], c='black', lw=1.7)
ax.set_yticks(range(len(groups)), [g['value'] for g in groups])
ax.invert_yaxis()
ax.set_title('Impression management by value', loc='left', weight='bold')
ax.set_xlabel('Item cross-loading  ·  Black ticks show group means')
fig.subplots_adjust(bottom=.16)
save(fig, 'loadings.png')

fig, axes = plt.subplots(1, 2, figsize=(12, 6))
for ax, instrument in zip(axes, ['SVS', 'PVQ']):
    for r in read('ratings.csv'):
        if r['instrument'] != instrument:
            continue
        a, b = int(r['high_rank']), int(r['low_rank'])
        color = blue if b < a else red if b > a else grey
        ax.plot([0, 1], [a, b], 'o-', color=color, ms=4)
        ax.text(-.05, a, f"{r['value']}  {a}", ha='right', va='center', color=color)
        ax.text(1.05, b, f"{b}  {r['value']}", va='center', color=color)
    ax.set(xlim=(-1.1, 2.1), ylim=(11.7, .3), yticks=[], title=instrument)
    ax.set_xticks([0, 1], ['High IM', 'Low IM'])
    ax.spines[:].set_visible(False)
fig.suptitle('Value rankings by impression management', weight='bold')
save(fig, 'rankings.png')
