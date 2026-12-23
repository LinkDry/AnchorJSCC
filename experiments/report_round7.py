"""Rebuild paired tables and figures from the archived CSVs and image strips."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from anchorjscc.compensated import PRED, RX
from anchorjscc.temporal import NAMES
from experiments.diagnose_round7 import REPORT, OLD
from experiments.gate_round5 import paired_ci

METHODS = (*NAMES[:3], RX, PRED)
LABELS = ['Framewise', 'Rx-6', 'Pure-6', 'Rx-7', 'Predictive-7']
COLORS = ['#737780', '#42758f', '#9d7abe', '#00796b', '#c7431c']


def paired():
    old = pd.read_csv(OLD/'metrics.csv')
    new = pd.read_csv(REPORT/'metrics.csv')
    keys = ['sequence','seed','case','frames','width','height','uses']
    reference = old[old.method==METHODS[0]][keys].sort_values(keys).reset_index(drop=True)
    if len(reference)!=270 or reference.duplicated().any() or len(old)!=810 or len(new)!=540:
        raise ValueError('Incomplete experiment')
    raw = pd.concat([old, new], ignore_index=True)
    for method in METHODS:
        group = raw[raw.method==method][keys].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(group, reference)
    count = (raw.height*raw.width*3+127)//128
    for column in ['min_energy','max_energy','uses']:
        np.testing.assert_allclose(raw[column], count, rtol=2e-5)
    data = raw.groupby(['sequence','case','method'], as_index=False).mean(numeric_only=True)
    summary = data.groupby(['case','method'])[['psnr','ms_ssim','lost_psnr']].mean()
    print(summary.to_string())
    summary.to_csv(REPORT/'summary.csv')
    clean = data[data['case']=='clean'].pivot(index='sequence', columns='method', values='psnr')
    clean.to_csv(REPORT/'clean.csv')
    rows = []
    for method in METHODS[:-1]:
        gain = clean[PRED]-clean[method]
        lower, upper = paired_ci(gain.to_numpy())
        rows.append(dict(baseline=method, mean=gain.mean(), median=gain.median(), lower=lower,
                         upper=upper, wins=int((gain>0).sum())))
    passed = all(row['mean']>.5 and row['lower']>0 for row in rows if row['baseline']!=NAMES[2])
    print(rows, passed)
    (REPORT/'gate.json').write_text(json.dumps(dict(comparisons=rows, passed=passed), indent=2)+'\n')
    recovery = []
    for (case, name), group in data[data['case']!='clean'].groupby(['case','method']):
        for offset in range(1, 9):
            drops = group[f'drop{offset}']
            if len(group)!=30 or not np.isfinite(drops+group[f'abs{offset}']).all():
                raise ValueError('Invalid recovery')
            lower, upper = paired_ci(drops.to_numpy())
            recovery.append(dict(case=case, method=name, offset=offset, videos=len(group),
                                 psnr=group[f'abs{offset}'].mean(), drop=drops.mean(), lower=lower, upper=upper))
    curves = pd.DataFrame(recovery)
    curves.to_csv(REPORT/'recovery.csv', index=False)
    return clean, curves


def save(figure, name):
    figure.savefig(REPORT/name, dpi=165, bbox_inches='tight')
    plt.close(figure)


def plot(clean, curves):
    diagnostic = pd.read_csv(REPORT/'diagnosis.csv', index_col='sequence')
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for group, color in zip(['win', 'other', 'bottom'], [COLORS[3], COLORS[0], COLORS[4]]):
        part = diagnostic[diagnostic.group==group]
        axes[0].scatter(part.flow, part.gain, color=color, label=group.title())
        axes[1].scatter(part.flow, 100*part.norm_cv, color=color)
    axes[0].set(xlabel='Mean flow (px/frame)', ylabel='Pure-6 minus Framewise (dB)')
    axes[0].legend(frameon=False, fontsize=8, loc='lower left')
    axes[1].set(xlabel='Mean flow (px/frame)', ylabel='Residual norm CV (%)')
    axes[2].scatter(diagnostic.flow, (clean[PRED]-clean[RX]).loc[diagnostic.index], color=COLORS[4])
    axes[2].set(xlabel='Mean flow (px/frame)', ylabel='Predictive-7 minus Rx-7 (dB)')
    for axis in (axes[0], axes[2]):
        axis.axhline(0, color='black', lw=.7)
    save(figure, 'motion.png')
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for method, color in zip([PRED, RX], [COLORS[4], COLORS[3]]):
        log = pd.read_csv(REPORT/f'{method}.csv')
        axes[0].plot(log.step, log.monitor_psnr, label=method, color=color)
    axes[0].axvline(3000, ls=':', color='black')
    axes[0].set(xlabel='Updates', ylabel='Training-set monitor PSNR (dB)')
    axes[0].legend(fontsize=8)
    for index, method in enumerate(METHODS[:4]):
        gain = (clean[PRED]-clean[method]).sort_values()
        axes[1].step(gain, np.arange(1,31)/30, label=LABELS[index], color=COLORS[index])
    axes[1].axvline(0, color='black', lw=.7)
    axes[1].set(xlabel='Predictive-7 minus baseline (dB)', ylabel='Fraction at or below')
    axes[1].legend(loc='center left', bbox_to_anchor=(1,.5), fontsize=8)
    save(figure, 'clean.png')
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout='constrained')
    for column, case in enumerate(['probe4', 'probe8']):
        axes[0, column].set_title(f'{case[-1]} consecutive erasures')
        for index, method in enumerate(METHODS):
            part = curves[(curves['case']==case) & (curves.method==method)]
            for row, metric in enumerate(['psnr', 'drop']):
                axis = axes[row, column]
                axis.plot(part.offset, part[metric], color=COLORS[index], label=LABELS[index],
                          marker='o', ms=3, ls='--' if index<3 else '-')
                axis.set(xticks=range(1,9), ylabel=['PSNR (dB)', 'Clean minus probe (dB)'][row])
                axis.grid(alpha=.18)
            if method==PRED:
                axes[1, column].fill_between(part.offset, part.lower, part.upper, alpha=.14, color=COLORS[index])
        axes[1, column].set_xlabel('Successful frames after burst')
    axes[0, 1].legend(loc='center left', bbox_to_anchor=(1,.5))
    save(figure, 'recovery.png')
    figure, axes = plt.subplots(5, 1, figsize=(10, 10), layout='constrained')
    for axis, suffix, label in zip(axes, ['source', RX+'_clean', PRED+'_clean', RX+'_probe8', PRED+'_probe8'],
                                   ['Source', 'Rx-7 clean', 'Pred-7 clean', 'Rx-7 probe', 'Pred-7 probe']):
        axis.imshow(plt.imread(REPORT/f'{suffix}.png'))
        axis.set(xticks=[], yticks=[], ylabel=label)
    axes[0].set_xticks(112+224*np.arange(5), ['Last lost', '+1', '+2', '+4', '+8'])
    axes[0].xaxis.tick_top()
    save(figure, 'probe.jpg')


if __name__ == '__main__':
    plot(*paired())
