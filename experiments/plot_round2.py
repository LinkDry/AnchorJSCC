"""Plot held-out errors and validation decisions for the compressed experiment."""

import csv

import matplotlib as mpl
import numpy as np

mpl.use('Agg')
import matplotlib.pyplot as plt

from experiments.round2 import DB, OUT, SETTINGS


def read(name):
    with (OUT / name).open(encoding='utf-8') as handle:
        return [{key: float(value) if key not in ('scheme', 'intra_scheme') and value else value
                 for key, value in row.items()} for row in csv.DictReader(handle)]


def main():
    curves = read('curves.csv')
    selected = read('selection.csv')
    ink = '#152d47'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, (sweep, panel) = plt.subplots(1, 2, figsize=(11, 4.7), layout='constrained')
    fig.suptitle('Compression: 32 real coordinates, 4 constant-energy complex symbols', weight='bold')
    for db, color in zip(DB, ['#b33e53', '#ce7527', '#3457a6', '#007b75']):
        rows = [row for row in curves if row['db'] == db and row['rate'] == .1 and row['scheme'] == 'dense']
        sweep.plot([row['share'] for row in rows], [row['test'] for row in rows],
                   '.-', label=f'{db} dB', color=color)
    sweep.set(xlabel='Anchor share', ylabel='Test MSE', xticks=np.linspace(0, 1, 5))
    sweep.set_title('Dense anchors  /  10% loss, mean burst 8', loc='left', pad=10)
    sweep.legend(frameon=False, ncol=2)
    sweep.grid(alpha=.2)
    values = np.array([row['share'] for row in selected]).reshape(len(DB), len(SETTINGS))
    panel.imshow(values, vmin=.7, vmax=1, aspect='auto', cmap='GnBu')
    for (level, group), share in np.ndenumerate(values):
        panel.text(group, level, f'{share:g}', ha='center', va='center',
                   color='white' if share > .9 else ink, weight='bold')
    panel.set(xticks=range(len(SETTINGS)), xticklabels=['none', '5% / 4', '10% / 8', '35% / 2', '35% / 16'],
              yticks=range(len(DB)), yticklabels=[f'{db} dB' for db in DB], xlabel='Loss rate / mean burst length')
    panel.set_title('Anchor share selected on validation', loc='left', pad=10)
    fig.savefig(OUT / 'allocation.png', dpi=160)
    plt.close(fig)

    fig, panel = plt.subplots(figsize=(9.4, 4.6), layout='constrained')
    for index, (scheme, title, color) in enumerate([
            ('fixed_local', 'Fixed crop', '#a84c52'), ('local', 'Rotating crop', '#586d86'),
            ('priority', 'Priority modes', '#cb8229'), ('dense', 'Dense rotation', '#007d71')]):
        row = next(row for row in curves if row['db'] == 10 and row['rate'] == .1
                   and row['share'] == .5 and row['scheme'] == scheme)
        bars = panel.bar(np.arange(3) + (index - 1.5) * .21, [row[key] for key in ('test', 'pair1', 'pair2')],
                         .19, label=title, color=color)
        panel.bar_label(bars, fmt='%.3f', padding=2, fontsize=9)
    panel.set(ylabel='Test MSE', ylim=(0, .62), xticks=range(3),
              xticklabels=['All frames', '1st received frame', '2nd received frame'])
    panel.legend(ncol=4, frameon=False, loc='upper center')
    panel.set_title(f'50% anchors   /   10 dB   /   10% loss   /   {int(row["pair_n"])} matched recoveries',
                    weight='bold', pad=12)
    fig.savefig(OUT / 'recovery.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
