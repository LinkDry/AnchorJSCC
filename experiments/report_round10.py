"""Rebuild paired tables and figures from the archived per-seed measurements."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.eval_round10 import CASES, FIXED, FRAME, GE, METHODS, REPORT, ROOT, RX, SEEDS
from experiments.gate_round5 import paired_ci

SOFT = 'SoftTrust'
GATE = 'GateTrust'
PROBES = ('probe4', 'probe8')
ANCHORS = ('LF4', 'LF8', 'LF12')
REFERENCES = (RX, SOFT, GATE, 'Soft16', FIXED)
EXAMPLES = ('motocross-jump', 'shooting', 'bike-packing', 'goat')


def read_results():
    files = [REPORT / f'metrics_{name}.csv' for name in METHODS]
    raw = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
    if len(raw) != 30 * len(SEEDS) * len(CASES) * len(METHODS) or raw.duplicated(['sequence', 'seed', 'method', 'case']).any():
        raise ValueError('Incomplete or duplicate rollout')
    if set(raw.method) != set(METHODS) or set(raw.case) != set(CASES) or raw.sequence.nunique() != 30:
        raise ValueError('Cohort mismatch')
    if raw.manifest.nunique() != 1 or raw.groupby('method').checkpoint.nunique().max() != 1:
        raise ValueError('Mixed manifests/checkpoints')
    paired = raw.groupby(['sequence', 'seed', 'case'])
    if paired['mask'].nunique().max() != 1 or paired.size().min() != len(METHODS):
        raise ValueError('Unpaired GE traces')
    if not np.isfinite(raw[['psnr', 'ms_ssim']]).all().all():
        raise ValueError('Missing quality')
    count = (3 * raw.height * raw.width + 127) // 128
    for field in ('uses', 'min_energy', 'max_energy'):
        np.testing.assert_allclose(raw[field], count, rtol=2e-5)
    np.testing.assert_array_equal(raw.control + raw.anchor + raw.innovation, count)
    for name, number in [(FRAME, '06'), (RX, '07'), (SOFT, '09'), (GATE, '09')]:
        old = pd.read_csv(ROOT / f'reports/{number}/metrics.csv')
        def series(table):
            return table[table.method.eq(name) & table.case.isin(['clean', *PROBES])].set_index(
                ['sequence', 'seed', 'case']).sort_index()[['frames', 'psnr', 'ms_ssim']]
        before, now = series(old), series(raw)
        if not before.index.equals(now.index) or now.frames.sum() != 1999 * 9:
            raise ValueError('Cohort differs from historical baseline')
        print(name, 'max replay discrepancy', (before - now).abs().max().to_dict())
        np.testing.assert_allclose(before.psnr, now.psnr, atol=.003)
    probe = raw[raw.case.isin(PROBES)]
    for offset in range(1, 9):
        if not np.isfinite(probe[[f'abs{offset}', f'drop{offset}']]).all().all():
            raise ValueError('Missing recovery')
    raw['abs_auc'] = raw[[f'abs{offset}' for offset in range(1, 5)]].mean(axis=1)
    raw['drop_auc'] = raw[[f'drop{offset}' for offset in range(1, 5)]].mean(axis=1)
    return raw


def stats(values):
    if len(values) != 30 or not np.isfinite(values).all():
        raise ValueError('Bootstrap unit must be one paired video')
    lower, upper = paired_ci(values.to_numpy())
    return dict(mean=values.mean(), lower=lower, upper=upper, wins=int((values > 0).sum()))


def event_counts(raw):
    rows = []
    for case in GE:
        records = raw[raw.method.eq(RX) & raw.case.eq(case)]
        offsets = np.zeros(8, dtype=int)
        for row in records.itertuples():
            bits = np.frombuffer(bytes.fromhex(row.mask[1:]), dtype=np.uint8)
            lost = np.unpackbits(bits)[:row.frames].astype(bool)
            if lost.sum() != row.erased_frames:
                raise ValueError('Corrupt mask')
            for start in np.flatnonzero(lost[:-1] & ~lost[1:]) + 1:
                for offset, flag in enumerate(lost[start:start+8]):
                    if flag:
                        break
                    offsets[offset] += 1
        rows.append(dict(case=case, frames=records.frames.sum(), losses=records.erased_frames.sum(),
                         **{f'plus{number}': count for number, count in enumerate(offsets, 1)}))
    pd.DataFrame(rows).to_csv(REPORT / 'events.csv', index=False)


def tables(raw):
    event_counts(raw)
    macro = raw.groupby(['case', 'method', 'sequence']).mean(numeric_only=True)
    summary, paired, recovery, trade = [], [], [], []
    for case in CASES:
        scores = macro.loc[case]
        for name in METHODS:
            block = scores.loc[name]
            original = raw[raw.method.eq(name) & raw.case.eq(case)]
            summary.append(dict(method=name, case=case, ms_ssim=block.ms_ssim.mean(),
                                frame_weighted=np.average(original.psnr, weights=original.frames),
                                losses=original.erased_frames.sum(), frames=original.frames.sum(),
                                psnr=block.psnr.mean(), **dict(zip(('lower', 'upper'), paired_ci(block.psnr.to_numpy())))))
            metrics = ['psnr', 'ms_ssim']
            if case in PROBES:
                metrics.extend(['abs_auc', 'drop_auc'])
                for offset in range(1, 9):
                    absolute, drop = f'abs{offset}', f'drop{offset}'
                    metrics.extend([absolute, drop])
                    recovery.append(dict(method=name, case=case, offset=offset, absolute=block[absolute].mean(),
                                         drop=block[drop].mean(), videos=len(block),
                                         **dict(zip(('lower', 'upper'), paired_ci(block[drop].to_numpy())))))
            for ref in REFERENCES:
                if ref == name:
                    continue
                for field in metrics:
                    gain = block[field] - scores.loc[ref][field]
                    paired.append(dict(method=name, case=case, reference=ref, metric=field,
                                       **stats(-gain if field.startswith('drop') else gain)))
    pairs = pd.DataFrame(paired)
    index = pairs.set_index(['method', 'reference', 'case', 'metric'])
    decisions = {}
    for name in (*ANCHORS, FIXED):
        def result(ref, case='clean', field='psnr'):
            return index.loc[(name, ref, case, field)]
        row = dict(method=name, clean_tax=-result(SOFT)['mean'], clean_vs_rx=result(RX)['mean'])
        tests = [result(RX)]
        for case in PROBES:
            for field in ('abs_auc', 'drop_auc'):
                score = result(SOFT, case, field)
                tests.append(score)
                row[f'{case}_{field}'] = score['mean']
        for case in GE:
            tests.extend(result(ref, case) for ref in (RX, SOFT, GATE))
            row[case] = result(RX, case)['mean']
        decisions[name] = dict(positive_means=all(score['mean'] > 0 for score in tests),
                               positive_lower_bounds=all(score.lower > 0 for score in tests))
        trade.append(row)
    cases = macro.reset_index()
    extract = cases[cases.sequence.isin(EXAMPLES) & cases.case.isin(PROBES)]
    extract[['sequence', 'case', 'method', 'abs1', 'abs2', 'abs4', 'abs8', 'drop1', 'drop2', 'drop4', 'drop8',
             'abs_auc', 'drop_auc']].to_csv(REPORT / 'motion.csv', index=False)
    (REPORT / 'gate.json').write_text(json.dumps(decisions, indent=2) + '\n')
    for label, data in [('summary', summary), ('paired', pairs), ('recovery', recovery), ('pareto', trade)]:
        pd.DataFrame(data).to_csv(REPORT / f'{label}.csv', index=False)
    print(pd.DataFrame(summary).pivot(index='method', columns='case', values='psnr').round(4))
    print(pd.DataFrame(trade).round(4).to_string(index=False))
    return pd.DataFrame(recovery), pd.DataFrame(trade), index


def save(figure, name):
    figure.savefig(REPORT / name, dpi=240, bbox_inches='tight')
    plt.close(figure)


def figures(recovery, trade, index):
    colors = {RX: '#243b55', SOFT: '#956f27', GATE: '#8338a0', 'Soft16': '#337abd',
              'LF4': '#008269', FIXED: '#e54b40', 'LF8': '#a33674', 'LF12': '#50752f'}
    selected = [RX, SOFT, GATE, 'Soft16', FIXED, 'LF4']
    figure, axes = plt.subplots(2, 2, figsize=(11, 6.5), layout='constrained')
    for column, case in enumerate(PROBES):
        for name in selected:
            part = recovery[recovery.case.eq(case) & recovery.method.eq(name)]
            for axis, field in zip(axes[:, column], ['absolute', 'drop']):
                axis.plot(part.offset, part[field], marker='o', ms=3, color=colors[name], label=name,
                          ls='--' if name in [FIXED, GATE] else '-')
                if name == 'LF4' and field == 'drop':
                    axis.fill_between(part.offset, part.lower, part.upper, color=colors[name], alpha=.13)
                axis.set_xticks(range(1, 9))
                axis.grid(alpha=.18)
        axes[0, column].set(title=f'{case[-1]} consecutive losses', ylabel='Absolute PSNR (dB)')
        axes[1, column].set(xlabel='Successful frames after burst', ylabel='Clean minus probe (dB)')
    axes[0, 1].legend(loc='center left', bbox_to_anchor=(1, .5), frameon=False)
    save(figure, 'recovery.png')
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained')
    for axis, case in zip(axes, PROBES):
        for row in trade.itertuples():
            axis.scatter(row.clean_tax, getattr(row, case + '_abs_auc'), label=row.method,
                         color=colors[row.method], s=62, marker='x' if row.method == FIXED else 'o')
        axis.axhline(0, color='black', lw=.6)
        axis.axvline(0, color='black', lw=.6)
        axis.set(title=f'{case[-1]} losses vs SoftTrust', xlabel='Clean cost (dB, lower is better)',
                 ylabel='Mean gain at +1 to +4 (dB)')
        axis.grid(alpha=.18)
    axes[1].legend(loc='center left', bbox_to_anchor=(1, .5), frameon=False)
    save(figure, 'pareto.png')
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout='constrained')
    for axis, ref in zip(axes, (RX, 'Soft16')):
        for order, name in enumerate(ANCHORS):
            data = index.loc[[(name, ref, case, 'psnr') for case in ('clean', *GE)]]
            axis.errorbar(np.arange(5) + (order-1)*.16, data['mean'], color=colors[name],
                          yerr=[data['mean']-data.lower, data.upper-data['mean']], fmt='o', capsize=3, label=name)
        axis.set_xticks(range(5), ['Clean', '10% / 4', '10% / 8', '20% / 4', '20% / 8'])
        axis.set(title='Paired gain vs ' + ref, ylabel='All-frame PSNR difference (dB)', xlabel='GE rate / mean burst length')
        axis.axhline(0, color='black', lw=.8)
        axis.grid(axis='y', alpha=.2)
    axes[1].legend(loc='center left', bbox_to_anchor=(1, .5), frameon=False)
    save(figure, 'ge.png')
    labels = ['source', RX, SOFT, 'Soft16', FIXED, 'LF4']
    figure, axes = plt.subplots(len(labels), 1, figsize=(10, 11.8), layout='constrained')
    for axis, label in zip(axes, labels):
        axis.imshow(plt.imread(REPORT / f'{label}.png'))
        axis.set(xticks=[], yticks=[])
        axis.set_ylabel(label, rotation=0, ha='right', va='center', labelpad=8)
    axes[0].set_xticks(112 + 224 * np.arange(5), ['Last lost', '+1', '+2', '+4', '+8'])
    axes[0].xaxis.tick_top()
    save(figure, 'probe.jpg')


if __name__ == '__main__':
    figures(*tables(read_results()))
