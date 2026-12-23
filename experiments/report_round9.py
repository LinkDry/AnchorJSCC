"""Summaries and figures for Round 9, based only on executed CSV files."""
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.gate_round5 import paired_ci
from experiments.train_round5 import ROOT

REPORT = ROOT / 'reports/09'
OLD = ROOT / 'reports/08'
RX = ROOT / 'reports/07'
METHODS = ('SparseGate', 'SoftTrust', 'GateTrust')
LABELS = {'SparseGate': 'EnergyGate', 'SoftTrust': 'SoftTrust', 'GateTrust': 'EnergyGate+SoftTrust'}
COLORS = {'SparseGate': '#00796b', 'SoftTrust': '#d97706', 'GateTrust': '#6d28d9'}


def sign_p(wins, total):
    tail = sum(math.comb(total, k) for k in range(wins, total + 1)) / 2 ** total
    return min(1., 2 * min(tail, 1 - tail + math.comb(total, wins - 1) / 2 ** total if wins else 1.))


def paired_tables():
    raw = pd.read_csv(REPORT / 'metrics.csv')
    if len(raw) != 810 or raw.groupby(['sequence', 'seed', 'method', 'case']).size().max() != 1:
        raise ValueError('Incomplete round-9 metrics')
    count = (raw.height * raw.width * 3 + 127) // 128
    np.testing.assert_allclose(raw.uses, count)
    np.testing.assert_allclose(raw.min_energy, count, rtol=2e-5)
    np.testing.assert_allclose(raw.max_energy, count, rtol=2e-5)
    old = pd.read_csv(OLD / 'clean.csv', index_col=0)['SparseControl']
    rx = pd.read_csv(RX / 'clean.csv', index_col=0)['Rx-Multiscale']
    clean = raw[raw.case == 'clean'].groupby(['sequence', 'method']).psnr.mean().unstack()
    summary = raw.groupby(['case', 'method'])[['psnr', 'ms_ssim', 'lost_psnr']].mean()
    summary.to_csv(REPORT / 'summary.csv')
    clean.to_csv(REPORT / 'clean.csv')
    rows = []
    for method in METHODS:
        gain_old = clean[method] - old
        gain_rx = clean[method] - rx
        lower_old, upper_old = paired_ci(gain_old.to_numpy())
        lower_rx, upper_rx = paired_ci(gain_rx.to_numpy())
        rows.append(dict(method=method, label=LABELS[method], mean_old=gain_old.mean(), lower_old=lower_old,
                         upper_old=upper_old, mean_rx=gain_rx.mean(), lower_rx=lower_rx, upper_rx=upper_rx,
                         wins_old=int((gain_old > 0).sum()), wins_rx=int((gain_rx > 0).sum()),
                         sign_p_rx=sign_p(int((gain_rx > 0).sum()), len(gain_rx))))
    primary = next(row for row in rows if row['method'] == 'GateTrust')
    (REPORT / 'gate.json').write_text(json.dumps(dict(baseline='Rx-Multiscale', comparisons=rows,
                                                       passed=bool(primary['mean_rx'] > .5 and primary['lower_rx'] > 0)),
                                                      indent=2) + '\n')
    worst = pd.DataFrame({'round8_gain': old - rx}).join(clean, how='inner')
    worst['round9_gain'] = worst['GateTrust'] - rx
    worst['improvement'] = worst['round9_gain'] - worst['round8_gain']
    worst.sort_values('round8_gain').head(5).to_csv(REPORT / 'worst5.csv')
    grouped = raw.groupby(['sequence', 'case', 'method']).mean(numeric_only=True).reset_index()
    curves = []
    for (case, method), group in grouped[grouped.case != 'clean'].groupby(['case', 'method']):
        for offset in range(1, 9):
            drop = group[f'drop{offset}']
            lower, upper = paired_ci(drop.to_numpy())
            curves.append(dict(case=case, method=method, offset=offset, psnr=group[f'abs{offset}'].mean(),
                               drop=drop.mean(), lower=lower, upper=upper, videos=len(group)))
    recovery = pd.DataFrame(curves)
    recovery.to_csv(REPORT / 'recovery.csv', index=False)
    return raw, clean, rx, old, recovery, pd.DataFrame(rows)


def save(fig, name):
    fig.savefig(REPORT / name, dpi=165, bbox_inches='tight')
    plt.close(fig)


def figures(raw, clean, rx, old, recovery, gates):
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout='constrained')
    diagnosis = pd.read_csv(REPORT / 'video_diagnosis.csv', index_col='sequence') if (REPORT / 'video_diagnosis.csv').exists() else None
    for method in METHODS:
        gain = clean[method] - rx
        axes[0].scatter(diagnosis.flow if diagnosis is not None else np.arange(len(gain)),
                        gain.loc[diagnosis.index] if diagnosis is not None else gain,
                        color=COLORS[method], label=LABELS[method], s=23)
    axes[0].axhline(0, color='black', lw=.7)
    axes[0].set(xlabel='Mean flow (px/frame)', ylabel='Gain over Rx-Multiscale (dB)')
    power = pd.read_csv(REPORT / 'power.csv')
    for method in METHODS:
        part = power[power.variant == method]
        axes[1].scatter(part.high_motion, part.ratio, s=5, alpha=.2, color=COLORS[method], label=LABELS[method])
    axes[1].axhline(1, color='black', lw=.7)
    axes[1].set(xlabel='High-motion token magnitude', ylabel='High/low payload energy')
    screen = pd.read_csv(OLD / 'screen.csv').groupby('variant').psnr.mean()
    axes[2].bar(screen.index, screen.values, color='#94a3b8')
    axes[2].set(ylabel='Round-8 frozen PSNR (dB)', title='Parent screening')
    axes[2].tick_params(axis='x', rotation=35)
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].legend(fontsize=8, frameon=False)
    save(figure, 'diagnosis.png')

    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout='constrained')
    for method in METHODS:
        log = pd.read_csv(REPORT / f'{method}.csv')
        axes[0].plot(log.step, log.monitor_psnr, label=LABELS[method], color=COLORS[method])
        gain = (clean[method] - rx).sort_values()
        axes[1].step(gain, np.arange(1, 31) / 30, label=LABELS[method], color=COLORS[method])
    axes[0].set(xlabel='Updates', ylabel='Training monitor PSNR (dB)')
    axes[1].axvline(0, color='black', lw=.7)
    axes[1].set(xlabel='Gain over Rx-Multiscale (dB)', ylabel='Fraction at or below')
    axes[0].legend(frameon=False); axes[1].legend(frameon=False, fontsize=8)
    save(figure, 'clean.png')

    figure, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout='constrained')
    for column, case in enumerate(('probe4', 'probe8')):
        axes[0, column].set_title(f'{case[-1]} consecutive erasures')
        for method in METHODS:
            part = recovery[(recovery.case == case) & (recovery.method == method)]
            axes[0, column].plot(part['offset'], part['psnr'], color=COLORS[method], label=LABELS[method], marker='o', ms=3)
            axes[1, column].plot(part['offset'], part['drop'], color=COLORS[method], label=LABELS[method], marker='o', ms=3)
            if method == 'GateTrust':
                axes[1, column].fill_between(part['offset'], part['lower'], part['upper'], color=COLORS[method], alpha=.13)
        axes[0, column].set(xticks=range(1, 9), ylabel='PSNR (dB)')
        axes[1, column].set(xticks=range(1, 9), xlabel='Successful frames', ylabel='Clean minus probe (dB)')
        axes[0, column].grid(alpha=.18); axes[1, column].grid(alpha=.18)
    axes[0, 1].legend(loc='center left', bbox_to_anchor=(1, .5), fontsize=8)
    save(figure, 'recovery.png')


if __name__ == '__main__':
    figures(*paired_tables())