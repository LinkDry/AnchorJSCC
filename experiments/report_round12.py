"""Audit paired cohorts and reproduce both Round 12 tables and figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.eval_round10 import CASES, GE, RX, SEEDS
from experiments.eval_round12 import FIRST, NEW, REPORT, UVG
from experiments.gate_round5 import paired_ci
from experiments.report_round10 import EXAMPLES, PROBES
from experiments.uvg_round12 import REV

OLD = {RX: '10', 'Soft16': '10', 'Soft20': '11', 'Reset1': '11'}
COHORTS = {'DAVIS': (*OLD, *NEW), 'UVG': UVG}
METRICS = ['psnr', 'ms_ssim']
RECOVERY = [f'{field}{offset}' for field in ('abs', 'drop') for offset in range(1, 9)]


def read(dataset, methods):
    count, frames = (7, 672) if dataset == 'UVG' else (30, 1999)
    blocks = []
    for name in methods:
        if dataset == 'UVG':
            block = pd.read_csv(REPORT / f'uvg_{name}.csv')
            assert block.revision.eq(REV).all() and block.frames.eq(96).all()
            assert block.height.eq(540).all() and block.width.eq(960).all()
        else:
            block = pd.read_csv(REPORT.parent / OLD.get(name, '12') / f'metrics_{name}.csv')
        assert set(block.method) == {name} and set(block.case) == set(CASES)
        assert len(block) == len(CASES)*count*len(SEEDS) and block.sequence.nunique() == count
        assert block.checkpoint.nunique() == 1 and not block.duplicated(['sequence', 'seed', 'case']).any()
        assert block.groupby('case').frames.sum().eq(frames*len(SEEDS)).all()
        for index, (_, group) in enumerate(block.groupby('sequence', sort=False)):
            assert set(group.seed) == {base + 1000*index for base in SEEDS}
        uses = (3*block.width*block.height + 127)//128
        assert (block.uses == uses).all() and (block.anchor+block.innovation+block.control == uses).all()
        if name in NEW:
            assert (block.anchor == (uses/96).round()).all()
        for key in ('min_energy', 'max_energy'):
            np.testing.assert_allclose(block[key], uses, rtol=2e-5)
        assert np.isfinite(block[METRICS]).all().all()
        assert np.isfinite(block[block.case.isin(PROBES)][RECOVERY]).all().all()
        blocks.append(block)
    raw = pd.concat(blocks, ignore_index=True)
    assert raw.manifest.nunique() == 1
    paired = raw.groupby(['sequence', 'seed', 'case'])
    assert paired.size().eq(len(methods)).all()
    assert paired[['frames', 'width', 'height', 'mask', 'erased_frames']].nunique().eq(1).all().all()
    shared_clean = raw[raw.method.isin(['Shared', FIRST]) & raw.case.eq('clean')]
    assert shared_clean.groupby(['sequence', 'seed'])[METRICS+['checkpoint']].nunique().eq(1).all().all()
    if dataset == 'DAVIS':
        for name in ('Shared', 'Sensor'):
            variants = [name, name+'-Off'] + ([FIRST] if name == 'Shared' else [])
            same = raw[raw.method.isin(variants) & raw.case.eq('clean')]
            assert same.groupby(['sequence', 'seed'])[METRICS+['checkpoint']].nunique().eq(1).all().all()
    return raw


def summarize():
    differences, totals, events, examples = [], [], [], []
    hashes = {}
    for dataset, methods in COHORTS.items():
        raw = read(dataset, methods)
        for name, block in raw.groupby('method'):
            checkpoint = block.checkpoint.iloc[0]
            assert hashes.setdefault(name, checkpoint) == checkpoint
        for case in CASES:
            subset = raw[raw.case.eq(case)]
            if case in GE:
                group = subset[subset.method.eq(RX)]
                starts = 0
                for row in group.itertuples():
                    lost = np.unpackbits(np.frombuffer(bytes.fromhex(row.mask[1:]), dtype=np.uint8))[:row.frames]
                    assert lost.sum() == row.erased_frames
                    starts += int(((lost[:-1] == 1) & (lost[1:] == 0)).sum())
                events.append(dict(dataset=dataset, case=case, frames=group.frames.sum(), lost=group.erased_frames.sum(), plus1=starts))
            fields = METRICS + (RECOVERY if case in PROBES else [])
            video = subset.groupby(['method', 'sequence'])[fields].mean()
            if case in PROBES:
                video['sum4'] = video[['abs1', 'abs2', 'abs3', 'abs4']].sum(axis=1)
            examples.append(video.reset_index().assign(dataset=dataset, case=case))
            for name in methods:
                block = video.loc[name]
                totals.append(dict(dataset=dataset, method=name, case=case, **block.mean().to_dict()))
                if name not in ('Shared', 'Sensor', 'Soft16', 'Soft20', FIRST):
                    continue
                for reference in methods:
                    if name == reference or (name.startswith('Soft') and reference != RX):
                        continue
                    delta = block - video.loc[reference]
                    for metric, values in delta.items():
                        lower, upper = paired_ci(values.to_numpy())
                        differences.append(dict(dataset=dataset, method=name, case=case, reference=reference,
                                                metric=metric, mean=values.mean(), lower=lower, upper=upper,
                                                wins=(values > 0).sum(), videos=len(values)))
    videos = pd.concat(examples, ignore_index=True)
    motion = videos[videos.sequence.isin(EXAMPLES) & videos.case.isin(PROBES)]
    for label, table in [('summary', totals), ('paired', differences), ('events', events), ('motion', motion), ('videos', videos)]:
        pd.DataFrame(table).to_csv(REPORT / f'{label}.csv', index=False)
    return pd.DataFrame(totals), pd.DataFrame(differences)


def figures(summary, paired):
    colors = {RX: '#252b48', 'Soft16': '#427ac0', 'Soft20': '#7b5ca4', 'Reset1': '#bd6b35',
              'Shared': '#008460', FIRST: '#bd3660'}
    figure, panels = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    for dataset, axes in zip(COHORTS, panels):
        for axis, case in zip(axes[:2], PROBES):
            scores = summary[(summary.dataset == dataset) & (summary.case == case)].set_index('method')
            for name, color in colors.items():
                if name in scores.index:
                    axis.plot(range(1, 9), scores.loc[name, RECOVERY[:8]].astype(float), '.-', label=name, color=color)
            axis.set(title=f'{dataset} | Probe {case[-1]}', xlabel='Consecutive received frame', ylabel='PSNR (dB)')
            axis.set_xticks(range(1, 9))
            axis.grid(alpha=.2)
            axis.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=2, fontsize=8, frameon=False)
        axis = axes[2]
        for shift, ref in zip((-.12, .12), (RX, 'Soft20')):
            rows = paired[(paired.dataset == dataset) & (paired.method == 'Shared') & (paired.reference == ref)
                          & (paired.metric == 'psnr')].set_index('case').loc[['clean', *GE]]
            axis.errorbar(np.arange(5)+shift, rows['mean'], yerr=[rows['mean']-rows.lower, rows.upper-rows['mean']],
                          fmt='o', capsize=3, color=colors[ref], label=f'vs {ref}')
        axis.axhline(0, color='black', lw=.8)
        axis.set_xticks(range(5), ['Clean', '10/4', '10/8', '20/4', '20/8'])
        axis.set(title=f'{dataset} | Shared, paired 95% CI', xlabel='Clean or GE rate (%) / length', ylabel='PSNR gain (dB)')
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.19), ncol=2, fontsize=8, frameon=False)
    figure.savefig(REPORT / 'comparison.png', dpi=220, bbox_inches='tight')
    plt.close(figure)


if __name__ == '__main__':
    figures(*summarize())
