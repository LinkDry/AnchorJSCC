"""Summaries and figures for round 8, using only executed CSV files."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.gate_round5 import paired_ci
from experiments.train_round5 import ROOT

REPORT = ROOT / 'reports/08'
OLD = ROOT / 'reports/07'
METHODS = ('SparseControl', 'ImplicitPredictive')
LABELS = {'SparseControl':'SparseControl-8',
          'ImplicitPredictive':'Implicit-8'}
COLORS = {'SparseControl':'#00796b', 'ImplicitPredictive':'#8064a2'}


def paired_tables():
    raw = pd.read_csv(REPORT/'metrics.csv')
    if len(raw) != 540 or raw.groupby(['sequence','seed','method','case']).size().max() != 1:
        raise ValueError('Incomplete round-8 metrics')
    count = (raw.height*raw.width*3+127)//128
    np.testing.assert_allclose(raw.uses, count)
    np.testing.assert_allclose(raw.min_energy, count, rtol=2e-5)
    np.testing.assert_allclose(raw.max_energy, count, rtol=2e-5)
    old = pd.read_csv(OLD/'clean.csv', index_col=0)
    clean = raw[raw.case=='clean'].groupby(['sequence','method']).psnr.mean().unstack()
    for method in METHODS:
        gain = clean[method] - old['Rx-Multiscale']
        lower, upper = paired_ci(gain.to_numpy())
        print(method, gain.mean(), lower, upper, int((gain > 0).sum()))
    summary = raw.groupby(['case','method'])[['psnr','ms_ssim','lost_psnr']].mean()
    summary.to_csv(REPORT/'summary.csv')
    clean.to_csv(REPORT/'clean.csv')
    rows = []
    for method in METHODS:
        gain = clean[method] - old['Rx-Multiscale']
        lower, upper = paired_ci(gain.to_numpy())
        rows.append(dict(method=method, label=LABELS[method], mean=gain.mean(), median=gain.median(),
                         lower=lower, upper=upper, wins=int((gain>0).sum())))
    primary = next(row for row in rows if row['method'] == 'SparseControl')
    passed = bool(primary['mean'] > .5 and primary['lower'] > 0)
    (REPORT/'gate.json').write_text(json.dumps(dict(baseline='Rx-Multiscale', comparisons=rows,
                                                    passed=passed),
                                                   indent=2)+'\n')
    curves = []
    grouped = raw.groupby(['sequence','case','method']).mean(numeric_only=True).reset_index()
    for (case, method), group in grouped[grouped.case!='clean'].groupby(['case','method']):
        for offset in range(1,9):
            drop = group[f'drop{offset}']
            lower, upper = paired_ci(drop.to_numpy())
            curves.append(dict(case=case, method=method, offset=offset, psnr=group[f'abs{offset}'].mean(),
                               drop=drop.mean(), lower=lower, upper=upper, videos=len(group)))
    recovery = pd.DataFrame(curves)
    recovery.to_csv(REPORT/'recovery.csv', index=False)
    return clean, recovery


def save(fig, name):
    fig.savefig(REPORT/name, dpi=165, bbox_inches='tight')
    plt.close(fig)


def figures(clean, recovery):
    diagnosis = pd.read_csv(ROOT/'reports/07/diagnosis.csv', index_col='sequence')
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    for method in METHODS:
        gap = clean[method] - pd.read_csv(OLD/'clean.csv', index_col=0)['Rx-Multiscale']
        axes[0].scatter(diagnosis.flow, gap.loc[diagnosis.index], color=COLORS[method], label=LABELS[method], s=23)
    axes[0].axhline(0, color='black', lw=.7); axes[0].set(xlabel='Mean flow (px/frame)', ylabel='Gain over Rx-Multiscale (dB)')
    power = pd.read_csv(REPORT/'power.csv')
    axes[1].scatter(power.high_motion, power.ratio, s=5, alpha=.25, color='#006d77')
    axes[1].axhline(1, color='black', lw=.7); axes[1].set(xlabel='High-motion token magnitude', ylabel='High/low payload energy')
    screen = pd.read_csv(REPORT/'screen.csv').groupby('variant').psnr.mean()
    axes[2].bar(screen.index, screen.values, color=['#00796b','#6495ed','#8064a2','#b39ddb'])
    axes[2].tick_params(axis='x', rotation=35); axes[2].set(ylabel='PSNR (dB)', title='Frozen screening')
    axes[0].legend(fontsize=8, frameon=False)
    save(figure, 'diagnosis.png')
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for method in ('SparseControl','ImplicitPredictive'):
        log = pd.read_csv(REPORT/f'{method}.csv')
        axes[0].plot(log.step, log.monitor_psnr, label=LABELS[method], color=COLORS[method])
    axes[0].set(xlabel='Updates', ylabel='Training monitor PSNR (dB)'); axes[0].legend(frameon=False)
    old = pd.read_csv(OLD/'clean.csv', index_col=0)['Rx-Multiscale']
    for method in METHODS:
        gain = (clean[method]-old).sort_values()
        axes[1].step(gain, np.arange(1,31)/30, label=LABELS[method], color=COLORS[method])
    axes[1].axvline(0,color='black',lw=.7); axes[1].set(xlabel='Gain over Rx-Multiscale (dB)', ylabel='Fraction at or below')
    axes[1].legend(frameon=False, fontsize=8)
    save(figure, 'clean.png')
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout='constrained')
    for column, case in enumerate(('probe4','probe8')):
        axes[0,column].set_title(f'{case[-1]} consecutive erasures')
        for method in METHODS:
            part = recovery[(recovery.case==case)&(recovery.method==method)]
            axes[0,column].plot(part['offset'], part['psnr'], color=COLORS[method], label=LABELS[method], marker='o', ms=3)
            axes[1,column].plot(part['offset'], part['drop'], color=COLORS[method], label=LABELS[method], marker='o', ms=3)
            if method=='SparseControl': axes[1,column].fill_between(part['offset'], part['lower'], part['upper'], color=COLORS[method], alpha=.13)
        axes[0,column].set(xticks=range(1,9), ylabel='PSNR (dB)'); axes[1,column].set(xticks=range(1,9), xlabel='Successful frames', ylabel='Clean minus probe (dB)')
        axes[0,column].grid(alpha=.18); axes[1,column].grid(alpha=.18)
    axes[0,1].legend(loc='center left', bbox_to_anchor=(1,.5), fontsize=8); save(figure, 'recovery.png')
    figure, axes = plt.subplots(4,1,figsize=(10,8),layout='constrained')
    for axis,suffix,label in zip(axes,['source','Predictive-JSCC_clean','SparseControl_clean','SparseControl_probe8'],['Source','Predictive-JSCC-7','SparseControl-8 clean','SparseControl-8 probe8']):
        axis.imshow(plt.imread(REPORT/f'{suffix}.png')); axis.set(xticks=[],yticks=[],ylabel=label)
    axes[0].set_xticks(112+224*np.arange(5), ['Last lost','+1','+2','+4','+8']); axes[0].xaxis.tick_top(); save(figure,'probe.jpg')


if __name__ == '__main__': figures(*paired_tables())
