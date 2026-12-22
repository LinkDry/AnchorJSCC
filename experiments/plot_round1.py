"""Render figures directly from the round 1 CSVs; no training dependencies."""

import csv

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt

from experiments.round1 import OUTPUT

INK = '#172d45'
LINES = {
    'freeze': ('Freeze', '#8392a4', ':'),
    'pure': ('Innovation', '#875ea4', '-'),
    'periodic': ('Hard refresh', '#bd6b32', '--'),
    'filtered': ('Intra + filter', '#2c63ac', '-'),
    'fixed': ('Fixed anchor', '#d64e5d', '--'),
    'adaptive': ('Adaptive anchor', '#007d70', '-'),
}
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#acbaca', 'xtick.color': INK, 'ytick.color': INK})


def read(name):
    with (OUTPUT / f'{name}.csv').open(encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def sweep():
    rows = read('summary')
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    fig.subplots_adjust(left=.09, bottom=.1, top=.83, right=.98, hspace=.39, wspace=.23)
    fig.text(.055, .946, 'Where does adaptive anchoring reduce error?', fontsize=18, weight='bold')
    fig.text(.055, .905, 'All-frame MSE reduction (%)   /   teal: adaptive wins    red: comparator wins    '
             '/   separate color scales per column', fontsize=10)
    for panels, db in zip(axes, [10, 20]):
        data = {(float(row['rate']), int(row['length'])): row for row in rows
                if int(row['db']) == db and float(row['rate']) > 0}
        rates = sorted({key[0] for key in data})
        lengths = sorted({key[1] for key in data})
        for panel, base, limit in zip(panels, ['fixed', 'filtered'], [20, 85]):
            grid = np.array([[100 * (1 - float(data[rate, length]['adaptive']) /
                                      float(data[rate, length][base])) for length in lengths]
                             for rate in rates])
            palette = mpl.colors.LinearSegmentedColormap.from_list('gain', ['#a2293a', '#f5f6f3', '#006858'])
            panel.imshow(grid, cmap=palette, vmin=-limit, vmax=limit, aspect='auto')
            for (row, column), value in np.ndenumerate(grid):
                panel.text(column, row, f'{value:+.1f}', ha='center', va='center',
                           color='white' if abs(value) > limit * .58 else INK, weight='medium')
            panel.set(xticks=range(len(lengths)), xticklabels=lengths, yticks=range(len(rates)),
                      yticklabels=[f'{rate:.0%}' for rate in rates])
            panel.set_title(f'{db} dB   /   vs. {LINES[base][0]}', loc='left', weight='bold', pad=10)
            panel.tick_params(length=0, pad=6)
            panel.spines[['left', 'bottom']].set_visible(False)
        panels[0].set_ylabel('Erasure rate')
    for panel in axes[-1]:
        panel.set_xlabel('Mean burst length (frames)', labelpad=7)
    fig.savefig(OUTPUT / 'sweep.png', dpi=170)
    plt.close(fig)


def dynamics():
    blocks = read('blocks')
    events = [row for row in read('events') if row['db'] == '20' and row['rate'] == '0.1'
              and row['length'] == '4' and row['event'].startswith('matched')]
    fig, (long, recovery) = plt.subplots(1, 2, figsize=(12, 5.3))
    fig.subplots_adjust(left=.075, bottom=.18, top=.71, right=.975, wspace=.28)
    fig.text(.043, .914, 'Long-run drift and post-burst recovery', weight='bold', fontsize=18)
    for key, (label, color, style) in LINES.items():
        options = dict(label=label, color=color, ls=style, lw=2.3 if key == 'adaptive' else 1.65)
        long.plot([(int(row['start']) + 250) / 1000 for row in blocks],
                  [float(row[key]) for row in blocks], **options)
        recovery.plot(range(1, 9), [float(row[key]) for row in events], marker='o', ms=4, **options)
    for panel in (long, recovery):
        panel.grid(axis='y', color='#e0e5e9')
        panel.set_axisbelow(True)
        panel.set_ylabel('MSE per coordinate')
    long.set_title('10 dB   /   10% erasure   /   mean burst 8', loc='left', weight='bold', pad=10)
    long.set(xlim=(0, 24), xticks=range(0, 25, 4), ylim=(0, .34), xlabel='Frames (thousands)')
    recovery.set_title('20 dB   /   10% erasure   /   mean burst 4', loc='left', weight='bold', pad=10)
    recovery.set(yscale='log', xticks=range(1, 9), xlabel='Consecutive received frame after a burst')
    recovery.set_yticks([.008, .01, .02, .04, .08, .16], ['0.008', '0.01', '0.02', '0.04', '0.08', '0.16'])
    fig.legend(*long.get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(.5, .884),
               ncol=6, frameon=False, columnspacing=1.8, handlelength=2.5)
    fig.text(.075, .035, '500-frame blocks averaged over 16 seeds.', fontsize=9)
    fig.text(.58, .035, f'Same {int(events[0]["count"]):,} bursts throughout. Log scale. Hard refresh = freeze here.', fontsize=9)
    fig.savefig(OUTPUT / 'dynamics.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    sweep()
    dynamics()
