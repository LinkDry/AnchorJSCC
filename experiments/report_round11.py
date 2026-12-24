"""Rebuild the ordered tax decomposition, paired estimates and figures."""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.eval_round10 import CASES, GE, REPORT as OLD, RX, SEEDS
from experiments.eval_round11 import LOW, NEW, OFF, REPORT
from experiments.report_round10 import EXAMPLES, PROBES, stats
from experiments.train_round11 import RATES

PRIMARY = 'Reset1'
METHODS = (RX, 'Soft16', 'LF4', *NEW)
KEYS = ['sequence', 'seed', 'frames']
COLORS = {RX: '#273b52', 'Soft16': '#546db1', 'LF4': '#be7135', 'Reset1': '#008473',
          'Reset2': '#ab4c7e', OFF: '#818a97'}


def load():
    blocks = []
    for name in METHODS:
        directory = REPORT if name in NEW else OLD
        block = pd.read_csv(directory / f'metrics_{name}.csv')
        assert len(block) == 630 and set(block.method) == {name} and set(block.case) == set(CASES)
        assert block.checkpoint.nunique() == 1 and not block.duplicated(['sequence', 'seed', 'case']).any()
        assert block.groupby('case').frames.sum().eq(5997).all()
        for index, (_, group) in enumerate(block.groupby('sequence', sort=False)):
            assert set(group.seed) == {base + 1000 * index for base in SEEDS} and len(group) == 21
        count = (3 * block.height * block.width + 127) // 128
        assert (block.uses == count).all() and (block.control + block.anchor + block.innovation == count).all()
        if name in NEW:
            np.testing.assert_array_equal(block.anchor, (count * RATES.get(name, 1/96)).round())
        for field in ('min_energy', 'max_energy'):
            np.testing.assert_allclose(block[field], count, rtol=2e-5)
        blocks.append(block)
    raw = pd.concat(blocks, ignore_index=True)
    assert raw.manifest.nunique() == 1 and raw.sequence.nunique() == 30
    assert np.isfinite(raw[['psnr', 'ms_ssim']]).all().all()
    grouped = raw.groupby(['sequence', 'seed', 'case'])
    assert grouped.size().eq(len(METHODS)).all()
    assert grouped[['mask', 'frames', 'width', 'height', 'erased_frames']].nunique().eq(1).all().all()
    clean = raw[raw.case.eq('clean') & raw.method.isin((PRIMARY, OFF, LOW))]
    assert clean.groupby(KEYS)[['psnr', 'ms_ssim', 'checkpoint']].nunique().eq(1).all().all()
    return raw


def taxes(raw):
    scores = raw[raw.case.eq('clean')].pivot(index=KEYS, columns='method', values='psnr')
    data = pd.read_csv(REPORT / 'tax_raw.csv').set_index(KEYS)
    assert scores.index.equals(data.sort_index().index)
    values = scores.join(data).groupby('sequence').mean()
    path = ['Soft16', 'nested', 'layout', 'matched', 'noiseless', 'direct', 'base', 'LF4']
    rows = []
    for before, after in zip(path, path[1:]):
        rows.append(dict(stage=after, psnr=values[after].mean(), **stats(values[after]-values[before])))
    for name, delta in {'slot_total': values.layout-values.Soft16, 'noise_total': values.base-values.noiseless,
                        'extra_lf': values.LF4plus-values.LF4, 'extra_soft': values.Soft20-values.Soft16,
                        'extra_net': (values.LF4plus-values.Soft20)-(values.LF4-values.Soft16)}.items():
        rows.append(dict(stage=name, **stats(delta)))
    table = pd.DataFrame(rows)
    table.to_csv(REPORT / 'tax.csv', index=False)
    print(table.round(5).to_string(index=False))
    return table.iloc[:7]


def paired_tables(raw):
    macro = raw.groupby(['case', 'method', 'sequence']).mean(numeric_only=True)
    macro['sum4'] = sum(macro[f'abs{offset}'] for offset in range(1, 5))
    summary, pairs, recovery = [], [], []
    for case in CASES:
        cohort = macro.loc[case]
        fields = ['psnr', 'ms_ssim']
        if case in PROBES:
            fields += ['sum4'] + [f'{key}{offset}' for key in ('abs', 'drop') for offset in range(1, 9)]
        for name in METHODS:
            block = cohort.loc[name]
            summary.append(dict(case=case, method=name, **block[fields].mean().to_dict()))
            if case in PROBES:
                for offset in range(1, 9):
                    recovery.append(dict(case=case, method=name, offset=offset,
                                         psnr=block[f'abs{offset}'].mean(), drop=block[f'drop{offset}'].mean()))
            if name not in NEW:
                continue
            for ref in (RX, 'Soft16', 'Soft20', 'LF4', OFF, LOW):
                if name == ref or (ref == LOW and name != PRIMARY):
                    continue
                for field in fields:
                    delta = block[field] - cohort.loc[ref][field]
                    pairs.append(dict(case=case, method=name, reference=ref, metric=field, **stats(delta)))
    examples = macro.reset_index()
    examples = examples[examples.sequence.isin(EXAMPLES) & examples.case.isin(PROBES)]
    examples.dropna(axis=1, how='all').to_csv(REPORT / 'motion.csv', index=False)
    for key, rows in [('summary', summary), ('paired', pairs), ('recovery', recovery)]:
        pd.DataFrame(rows).to_csv(REPORT / f'{key}.csv', index=False)
    table = pd.DataFrame(summary)
    print(table.pivot(index='method', columns='case', values='psnr').round(5).to_string())
    index = pd.DataFrame(pairs).set_index(['method', 'reference', 'case', 'metric']).sort_index()
    decisions = {}
    for name in (PRIMARY, 'Reset2'):
        tests = [index.loc[name, ref, case, 'psnr'] for ref in (RX, 'Soft16', 'Soft20') for case in GE]
        decisions[name] = dict(clean_tax=float(-index.loc[(name, 'Soft16', 'clean', 'psnr'), 'mean']),
                               clean_vs_rx_lower=float(index.loc[(name, RX, 'clean', 'psnr'), 'lower']),
                               probe8_gain=float(index.loc[(name, 'Soft16', 'probe8', 'abs1'), 'mean']),
                               all_ge_positive=all(row['mean'] > 0 for row in tests),
                               all_ge_significant=all(row.lower > 0 for row in tests))
    (REPORT / 'gate.json').write_text(json.dumps(decisions, indent=2) + '\n')
    return pd.DataFrame(recovery), index


def figures(tax, recovery, index):
    figure, panels = plt.subplots(2, 2, figsize=(12, 8.4), layout='constrained')
    axis = panels[0, 0]
    axis.barh(['Nested puncture', 'Layout switch', 'Matched base', 'Local reference', 'Instant noise',
               'Noise carryover', 'Weight change'], tax['mean'], color=np.where(tax['mean'] > 0, '#008473', '#bc503e'))
    axis.invert_yaxis()
    axis.set(title='A   LF4 cost by ordered intervention', xlabel='Incremental clean PSNR (dB)')
    axis.axvline(0, color='black', linewidth=.8)
    axis = panels[0, 1]
    for shift, ref in zip((-.12, .12), ('Soft16', RX)):
        scores = index.loc[(PRIMARY, ref)].xs('psnr', level='metric').loc[['clean', *GE]]
        axis.errorbar(np.arange(5) + shift, scores['mean'], yerr=[scores['mean']-scores.lower, scores.upper-scores['mean']],
                      fmt='o', color=COLORS[ref], capsize=3, label=f'vs {ref}')
    axis.set_xticks(range(5), ['Clean', '10/4', '10/8', '20/4', '20/8'])
    axis.set(title='B   Reset1: paired 95% intervals', ylabel='PSNR gain (dB)', xlabel='Clean or GE rate (%) / length')
    axis.axhline(0, color='black', linewidth=.8)
    axis.legend(loc='upper center', ncol=2, bbox_to_anchor=(.5, -.23), frameon=False)
    for axis, case in zip(panels[1], PROBES):
        for name, color in COLORS.items():
            values = recovery[recovery.case.eq(case) & recovery.method.eq(name)]
            axis.plot(values.offset, values.psnr, '.-' if name != OFF else '.--', color=color, label=name)
        axis.set(title=f'Probe{case[-1]}   |   Absolute recovery', xlabel='Consecutive received frame', ylabel='PSNR (dB)')
        axis.set_xticks(range(1, 9))
        axis.grid(alpha=.2)
        axis.legend(ncol=3, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.18), frameon=False)
    figure.savefig(REPORT / 'results.png', dpi=240, bbox_inches='tight')
    plt.close(figure)
    figure, axes = plt.subplots(5, 1, figsize=(11, 10), layout='constrained')
    for axis, name in zip(axes, ('source', RX, 'Soft16', OFF, PRIMARY)):
        directory = REPORT if name in NEW or name == 'source' else OLD
        axis.imshow(plt.imread(directory / f'{name}.png'))
        axis.set_ylabel(name, rotation=0, ha='right', va='center')
        axis.set_yticks([])
        axis.set_xticks([])
    axes[0].set_xticks(np.arange(5)*224 + 112, ['Last lost', '+1', '+2', '+4', '+8'])
    axes[0].xaxis.tick_top()
    figure.savefig(REPORT / 'probe.jpg', dpi=170, bbox_inches='tight')
    plt.close(figure)


if __name__ == '__main__':
    results = load()
    figures(taxes(results), *paired_tables(results))
