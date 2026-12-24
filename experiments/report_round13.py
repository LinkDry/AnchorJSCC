"""Paired video contrasts, recovery denominators, interaction and figures."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.eval_round10 import CASES, GE, SEEDS
from experiments.eval_round13 import BLANK, CELLS, FRAME, FULL, MAIN, REPORT, RX, SOFT, metrics
from experiments.gate_round5 import paired_ci

KEY = ['sequence', 'seed', 'case']
METHODS = (*MAIN[:-1], *CELLS)
BASE = ['psnr', 'ms_ssim', 'p5', 'p10']
WINDOW = ['first', 'recovery', 'recovery_ms']
PROBE = ['sum4'] + [f'{kind}{offset}' for kind in ('abs', 'drop') for offset in range(1, 9)]


def read(dataset, count, frames):
    blocks = []
    for name in (*MAIN, BLANK):
        block = pd.read_csv(REPORT / f'{dataset}_{name}.csv')
        assert set(block.method) == (set(CELLS) if name == FULL else {name})
        assert block.checkpoint.nunique() == 1
        blocks.append(block)
    raw = pd.concat(blocks, ignore_index=True)
    assert raw.manifest.nunique() == 1 and not raw.duplicated(KEY + ['method']).any()
    expected = (3 * raw.width * raw.height + 127) // 128
    assert (raw.uses == expected).all() and (raw.control + raw.innovation + raw.anchor == expected).all()
    assert (raw.anchor == np.where(raw.method.isin((*CELLS, BLANK)), (expected/96).round(), 0)).all()
    for key in ('min_energy', 'max_energy'):
        np.testing.assert_allclose(raw[key], expected, rtol=2e-5)
    assert np.isfinite(raw[['psnr', 'ms_ssim']]).all().all()
    assert set(raw.case) == set(CASES)
    for case in CASES:
        group = raw[raw.case.eq(case)]
        paired = group.groupby(KEY)
        assert set(group.method) == set(METHODS + ((BLANK,) if case == 'clean' else ()))
        assert paired.size().eq(group.method.nunique()).all()
        assert paired[['frames', 'mask', 'received', 'eligible', 'events', 'width', 'height']].nunique().eq(1).all().all()
        assert group.groupby('method').frames.sum().eq(frames * len(SEEDS)).all()
        assert group.sequence.nunique() == count
        for index, (_, video) in enumerate(group.groupby('sequence', sort=False)):
            assert set(video.seed) == {base + index*1000 for base in SEEDS}
        if case == 'clean':
            assert group[group.method.isin(CELLS)].groupby(KEY)[BASE].nunique().eq(1).all().all()
        if case.startswith('probe'):
            assert np.isfinite(group[PROBE]).all().all()
        if case in GE:
            assert group[WINDOW].notna().eq(group.eligible.gt(0), axis=0).all().all()
    for name in (FRAME, RX):
        file = REPORT.parent / (f'10/metrics_{name}.csv' if dataset == 'DAVIS' else f'12/uvg_{name}.csv')
        old = pd.read_csv(file).set_index(KEY).sort_index()
        new = raw[raw.method.eq(name)].set_index(KEY).sort_index()
        assert old.index.equals(new.index) and old['mask'].equals(new['mask'])
        assert old.checkpoint.equals(new.checkpoint) and old.manifest.equals(new.manifest)
        np.testing.assert_allclose(old.psnr, new.psnr, atol=.003)
    return raw


def stats(series):
    values = series.dropna().to_numpy()
    lower, upper = paired_ci(values)
    return dict(mean=values.mean(), lower=lower, upper=upper, videos=len(values), wins=(values > 0).sum())


def effects(matrix):
    off, struct, decay, full = [matrix[name] for name in CELLS]
    return {'structure': ((struct-off)+(full-decay))/2, 'decay': ((decay-off)+(full-struct))/2,
            'interaction': full-struct-decay+off, 'combined': full-off}


def summarize():
    summary, paired, factors, videos = [], [], [], []
    hashes = {}
    for dataset, count, frames in [('DAVIS', 30, 1999), ('UVG', 7, 672)]:
        raw = read(dataset, count, frames)
        for name, group in raw.groupby('method'):
            assert hashes.setdefault(name, group.checkpoint.iloc[0]) == group.checkpoint.iloc[0]
        for case in CASES:
            block = raw[raw.case.eq(case)]
            fields = BASE + ([] if case == 'clean' else WINDOW) + (PROBE if case.startswith('probe') else [])
            macro = block.groupby(['method', 'sequence'])[fields].mean()
            videos.append(macro.reset_index().assign(dataset=dataset, case=case))
            for name, group in block.groupby('method'):
                row = dict(dataset=dataset, case=case, method=name, **macro.loc[name].mean().to_dict())
                if case in GE:
                    valid = group[group.eligible.gt(0)]
                    row.update(eligible=valid.eligible.sum(), events=valid.events.sum(), traces=len(valid),
                               videos=valid.sequence.nunique(), received=group.received.sum())
                    for field in WINDOW:
                        row['pooled_'+field] = np.average(valid[field], weights=valid.events if field == 'first' else valid.eligible)
                summary.append(row)
            for field in fields:
                matrix = macro[field].unstack('method')
                for reference in matrix.columns:
                    if reference != FULL:
                        paired.append(dict(dataset=dataset, case=case, reference=reference, metric=field,
                                           **stats(matrix[FULL]-matrix[reference])))
                for term, values in effects(matrix).items():
                    factors.append(dict(dataset=dataset, case=case, metric=field, term=term, **stats(values)))
    for label, rows in [('summary', summary), ('paired', paired), ('factorial', factors)]:
        pd.DataFrame(rows).to_csv(REPORT / f'{label}.csv', index=False)
    pd.concat(videos, ignore_index=True).to_csv(REPORT / 'videos.csv', index=False)
    return pd.DataFrame(paired), pd.DataFrame(summary)


def appendix(table):
    lines = ['# 双集完整指标（视频等权）', '', '全帧与恢复窗口列为 PSNR / MS-SSIM；P5、P10 是接收帧尾均值。']
    for dataset, group in table.groupby('dataset'):
        lines.extend(['', f'## {dataset}', '', '|场景|方法|全帧|恢复首帧|恢复窗口|P5|P10|',
                      '|---|---|---:|---:|---:|---:|---:|'])
        for row in group.itertuples():
            if row.method not in MAIN:
                continue
            recovery = '—|—' if row.case == 'clean' else f'{row.first:.3f}|{row.recovery:.3f} / {row.recovery_ms:.5f}'
            lines.append(f'|{row.case}|{row.method}|{row.psnr:.3f} / {row.ms_ssim:.5f}|{recovery}|{row.p5:.3f}|{row.p10:.3f}|')
        lines.extend(['', '探针绝对 PSNR（dB）及前四帧和（dB·帧），含四格消融。', '',
                      '|探针|方法|+1|+2|+4|+8|前四帧和|', '|---|---|---:|---:|---:|---:|---:|'])
        for row in group[group.case.str.startswith('probe')].itertuples():
            lines.append(f'|{row.case}|{row.method}|{row.abs1:.3f}|{row.abs2:.3f}|{row.abs4:.3f}|{row.abs8:.3f}|{row.sum4:.3f}|')
    (REPORT / 'tables.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


def audit():
    for dataset in ('DAVIS', 'UVG'):
        for name in (*MAIN, BLANK):
            stem = REPORT / f'{dataset}_{name}'
            table = pd.read_csv(stem.with_suffix('.csv'))
            with np.load(stem.with_suffix('.npz'), allow_pickle=False) as archive:
                assert len(archive.files) == len(table)
                for row in table.itertuples():
                    scores, similarity, lost = archive[f'{row.sequence}_{row.seed}_{row.case}_{row.method}']
                    assert len(scores) == row.frames and 'm'+np.packbits(lost.astype(bool)).tobytes().hex() == row.mask
                    result = metrics(scores, similarity, lost.astype(bool))
                    np.testing.assert_allclose(list(result.values()), [getattr(row, key) for key in result], equal_nan=True)
            print(dataset, name, len(table), 'verified')


def figures(paired, summary):
    appendix(summary)
    figure, panels = plt.subplots(2, 3, figsize=(15, 8), layout='constrained')
    colors = ['#526476', '#337ab7', '#ae681b', '#02856e']
    for dataset, axes in zip(('DAVIS', 'UVG'), panels):
        for axis, case in zip(axes[:2], ('ge20_len4', 'ge20_len8')):
            order = ['psnr', 'first', 'recovery', 'p5', 'p10']
            rows = paired[(paired.dataset == dataset) & (paired.case == case) & (paired.reference == SOFT)].set_index('metric').loc[order]
            axis.errorbar(rows['mean'], range(5), xerr=[rows['mean']-rows.lower, rows.upper-rows['mean']],
                          fmt='o', color=colors[-1], capsize=4)
            axis.set_yticks(range(5), ['All frames', 'First received', 'Recovery 1-4', 'Worst 5%', 'Worst 10%'])
            axis.axvline(0, color='0.4', lw=.8)
            axis.invert_yaxis()
            axis.set(title=f'{dataset} | GE 20% / {case[-1]}', xlabel='OneShot minus Soft-Synth (dB), paired 95% CI')
        axis = axes[-1]
        rows = summary[(summary.dataset == dataset) & (summary.case == 'probe8')].set_index('method')
        for name, color in zip(CELLS, colors):
            axis.plot(range(1, 9), [rows.loc[name, f'abs{index}']-rows.loc['Off', f'abs{index}'] for index in range(1, 9)],
                      '.-', label=name, color=color)
        axis.set(title=f'{dataset} | Probe 8, fixed maps', xlabel='Consecutive received frame', ylabel='PSNR vs Off (dB)')
        axis.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncol=2, fontsize=8, frameon=False)
    figure.savefig(REPORT / 'decision.png', dpi=240, bbox_inches='tight')
    plt.close(figure)


if __name__ == '__main__':
    figures(*summarize())
