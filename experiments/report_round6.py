"""Build video-paired tables and figures using only committed round-6 data."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anchorjscc.temporal import NAMES
from experiments.eval_round6 import SEEDS
from experiments.gate_round5 import paired_ci
from experiments.train_round6 import REPORT

LABELS = ('Framewise', 'Rx-Temporal', 'Predictive')
COLORS = ('#596575', '#006D77', '#C34517')


def save(figure, name):
    figure.savefig(REPORT / name, dpi=160, bbox_inches='tight')
    plt.close(figure)


def tables():
    raw = pd.read_csv(REPORT / 'metrics.csv')
    history = pd.read_csv(REPORT / 'history.csv')
    expected = {(row.sequence, seed+1000*index, case, name, row.frames)
                for index, row in history.iterrows() for seed in SEEDS
                for case in ('clean', 'probe4', 'probe8') for name in NAMES[:3]}
    actual = raw[['sequence','seed','case','method','frames']].itertuples(index=False, name=None)
    if len(expected) != 810 or len(raw) != len(expected) or set(actual) != expected:
        raise ValueError('Missing or duplicate video pairs')
    count = (3*raw.height*raw.width + 127)//128
    for column in ('uses', 'min_energy', 'max_energy'):
        np.testing.assert_allclose(raw[column], count, rtol=2e-5)
    probes = raw[raw['case'] != 'clean']
    if probes.isna().drop(columns='history_loss').any().any() or raw[['psnr', 'ms_ssim']].isna().any().any():
        raise ValueError('Missing metrics')
    videos = raw.groupby(['case','method','sequence']).mean(numeric_only=True).reset_index()
    summary = videos.groupby(['case','method'])[['psnr','ms_ssim','lost_psnr','history_loss']].mean()
    summary.to_csv(REPORT / 'summary.csv')
    print(summary.to_string())
    clean = videos[videos['case'] == 'clean'].pivot(index='sequence', columns='method', values='psnr')
    comparisons = []
    for name in NAMES[:2]:
        gain = clean[NAMES[2]] - clean[name]
        lower, upper = paired_ci(gain.to_numpy())
        comparisons.append(dict(baseline=name, gain=gain.mean(), lower=lower, upper=upper,
                                wins=int((gain > 0).sum()), passed=bool(gain.mean() > .5 and lower > 0)))
    gate = dict(comparisons=comparisons, proceed=all(item['passed'] for item in comparisons))
    print(gate)
    (REPORT / 'gate.json').write_text(json.dumps(gate, indent=2)+'\n')
    recovery = []
    for (case, name), group in videos[videos['case'] != 'clean'].groupby(['case','method']):
        for offset in range(1, 9):
            drops = group[f'drop{offset}']
            lower, upper = paired_ci(drops.to_numpy())
            recovery.append(dict(case=case, method=name, offset=offset, videos=len(group),
                                 psnr=group[f'abs{offset}'].mean(), drop=drops.mean(), lower=lower, upper=upper))
    curves = pd.DataFrame(recovery)
    curves.to_csv(REPORT / 'recovery.csv', index=False)
    return clean, curves, history


def figures(clean, curves, history):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for index, label in enumerate(LABELS):
        training = pd.read_csv(REPORT / f'train{index}.csv')
        for axis, column in zip(axes, ['train_psnr', 'monitor_psnr']):
            axis.plot(training.step, training[column], label=label, color=COLORS[index])
    for axis, title in zip(axes, ['Training windows', 'Fixed validation crops']):
        axis.set(title=title, xlabel='Updates', ylabel='PSNR (dB)')
        axis.grid(alpha=.2)
    axes[1].legend(loc='lower right')
    save(figure, 'training.png')
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    axes[0].hist(history.loss, bins=10, color=COLORS[0])
    axes[0].set(title='Round 5: sender history removed', xlabel='PSNR loss (dB)', ylabel='Videos')
    for index, name in enumerate(NAMES[:2]):
        gain = (clean[NAMES[2]] - clean[name]).sort_values()
        axes[1].step(gain, np.arange(1, len(gain)+1)/len(gain), label='vs '+LABELS[index], color=COLORS[index])
    axes[1].axvline(0, color='black', lw=.9)
    axes[1].axvline(.5, color=COLORS[2], ls='--', lw=1)
    axes[1].set(title='Round 6: paired clean gain', xlabel='Predictive gain (dB)', ylabel='Fraction at or below')
    axes[1].legend(loc='lower right')
    save(figure, 'history.png')
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.8), layout='constrained')
    for column, case in enumerate(['probe4','probe8']):
        axes[0, column].set_title(f'{case[-1]} consecutive erasures')
        for index, name in enumerate(NAMES[:3]):
            part = curves[(curves['case']==case) & (curves.method==name)]
            for row, metric in enumerate(['psnr', 'drop']):
                axis = axes[row, column]
                axis.plot(part.offset, part[metric], marker=['s','^','o'][index], ms=4,
                          color=COLORS[index], label=LABELS[index])
                axis.set(xticks=range(1,9), ylabel=['PSNR (dB)', 'Clean minus probe (dB)'][row])
                axis.grid(alpha=.18)
            if index == 2:
                axes[1, column].fill_between(part.offset, part.lower, part.upper, alpha=.14, color=COLORS[index])
        axes[1, column].set_xlabel('Successful frames after burst')
    axes[0, 1].legend(loc='center left', bbox_to_anchor=(1, .5))
    save(figure, 'recovery.png')
    figure, axes = plt.subplots(4, 1, figsize=(10, 8), layout='constrained')
    for axis, suffix, label in zip(axes, ['source', 0, 1, 2], ['Source', *LABELS]):
        axis.imshow(plt.imread(REPORT / f'example_{suffix}.png'))
        axis.set(xticks=[], yticks=[], ylabel=label)
    axes[0].set_xticks(112+224*np.arange(5), ['Last lost', '+1', '+2', '+4', '+8'])
    axes[0].xaxis.tick_top()
    save(figure, 'probe.jpg')


if __name__ == '__main__':
    figures(*tables())
