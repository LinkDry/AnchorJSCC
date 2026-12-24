"""Rebuild round 14 summaries from versioned measurements, without data or weights."""
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[1] / 'reports/14'
SOFT, FULL, RX, ACK, PERIOD = 'Soft-Synth','OneShot-Reset','Rx-Multiscale','Oracle-ACK','Periodic16'
KEY = ['dataset','case','sequence','seed']
BLUE, RED = '#006b92', '#bb462c'


def estimate(series):
    values = series.dropna().to_numpy()
    if not len(values):
        return dict(videos=0, positive=0, mean=np.nan, low=np.nan, high=np.nan)
    draws = np.random.default_rng(50).choice(values, (10000,len(values))).mean(1)
    low, high = np.quantile(draws,[.025,.975])
    return dict(videos=len(values), positive=int((values>0).sum()),mean=values.mean(),low=low,high=high)


def save(data, name):
    data.to_csv(REPORT/f'{name}.csv',index=False,float_format='%.8f')


def duration():
    table = pd.read_csv(REPORT/'duration.csv')
    events = pd.read_csv(REPORT/'gates.csv')
    assert len(table)==864 and not table.duplicated(KEY+['method']).any()
    events['direct'] = events.full-events.off
    gates = events.groupby(KEY)[['ms','gate','direct']].mean()
    paired = table.set_index(KEY+['method'])[['psnr','first','recovery','p5','p10']].unstack()
    delta = paired.xs(FULL,axis=1,level=1)-paired.xs(SOFT,axis=1,level=1)
    assert table[table.method==FULL].events.sum()==len(events)
    by_video = delta.join(gates).groupby(KEY[:3]).mean()
    rows = []
    for (dataset,case), group in by_video.groupby(level=[0,1]):
        for metric in group:
            rows.append(dict(dataset=dataset,case=case,metric=metric,**estimate(group[metric])))
    results = pd.DataFrame(rows)
    save(results,'duration_ci')
    save(by_video.reset_index(),'duration_video')
    timeseries = by_video.loc['UVG']['first'].unstack(0)
    save(pd.DataFrame([dict(contrast=f'{case}-probe4',**estimate(timeseries[case]-timeseries.probe4))
                       for case in ('probe8','probe16','probe24','probe32','probe40')]),'duration_change')
    probes = results[(results.dataset=='UVG') & results.case.str.startswith('probe')]
    fig, axes = plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    for metric,label,color in [('first','First received',BLUE),('recovery','Recovery window',RED)]:
        data = probes[probes.metric==metric].set_index('case').reindex([f'probe{count}' for count in (4,8,16,24,32,40)])
        times = np.array([4,8,16,24,32,40])*1000/120
        axes[0].plot(times,data['mean'],'o-',label=label,color=color)
        axes[0].fill_between(times,data.low,data.high,color=color,alpha=.10)
    axes[0].set(xlabel='Nominal outage (ms)',ylabel='OneShot minus Soft-Synth (dB)',title='UVG96 at 120 fps / paired video 95% CI')
    axes[0].legend(frameon=False,loc='upper left')
    for dataset,color in [('DAVIS',BLUE),('UVG',RED)]:
        points = events[(events.dataset==dataset)&(events.case=='ge20_len4')]
        axes[1].scatter(points.gate,points.direct,s=14,alpha=.55,label=dataset,color=color)
    axes[1].set(xlabel='Spatial mean of reset gate',ylabel='Immediate reset effect (dB)',title='GE20/4 / same incoming state')
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.axhline(0,color='#505050',lw=.8,ls='--')
        axis.spines[['top','right']].set_visible(False)
    fig.savefig(REPORT/'duration.png',dpi=260)
    plt.close(fig)


def check(data):
    keys = KEY+['kind','snr']
    assert not data.duplicated(keys+['method']).any()
    assert (data.groupby(keys)['mask'].nunique()==1).all()
    packets = pd.read_csv(REPORT/'packets.csv')
    assert packets.sent.all() and (packets.used<=packets.budget).all() and len(packets)==3343
    for dataset,total,count in [('DAVIS',1999,30),('UVG',672,7),('HD',672,7)]:
        part = data[data.dataset==dataset]
        assert len(part)==count*(49 if dataset=='HD' else 7*21+5*6+3)
        primary = part[(part.kind=='awgn')&(part.snr==10)]
        assert primary.groupby(['method','case']).frames.sum().eq(total*(1 if dataset=='HD' else 3)).all()
        if dataset=='HD':
            continue
        for method in ('Framewise-Freeze', RX, SOFT, FULL):
            old = pd.read_csv(REPORT.parent/'13'/f'{dataset}_{method}.csv')
            key = ['sequence','seed','case']
            reference = old[old.method==method].set_index(key).sort_index()
            now = primary[primary.method==method].set_index(key).sort_index()
            assert reference.index.equals(now.index) and reference['mask'].equals(now['mask'])
            np.testing.assert_allclose(now.psnr, reference.psnr, atol=1e-4)


def account_outage(data):
    """Keep the paired radio mask; rate outage leaves no decoded frames."""
    data = data.copy()
    outage = (data.method == 'x265-IDR') & (data.snr == 5) & (data.kind == 'awgn')
    data['rate_outage'] = outage
    data.loc[outage, ['received', 'events', 'eligible']] = 0
    conditional = ['first', 'recovery', 'recovery_ms', 'p5', 'p10', 'sum4']
    conditional += [f'{prefix}{offset}' for prefix in ('abs', 'lp') for offset in (1, 2, 4, 8)]
    data.loc[outage, conditional] = np.nan
    return data


def summary():
    data = pd.read_csv(REPORT/'matrix.csv')
    check(data)
    data = account_outage(data)
    save(data,'matrix')
    channels = ['dataset','kind','snr','case']
    keys = channels+['method']
    scores = ['psnr','ms_ssim','lpips','first','recovery','recovery_ms','p5','p10','abs1','abs2','abs4','abs8','sum4','lp1','lp2']
    videos = data.groupby(keys+['sequence'])[scores].mean()
    means = videos.groupby(keys).mean().join(data.groupby(keys)[['events','eligible']].sum())
    save(means.reset_index(),'summary')
    paired = []
    for key,group in videos.groupby(channels):
        group = group.droplevel(channels)
        for other in group.index.unique('method'):
            if other==FULL:
                continue
            diff = group.loc[FULL]-group.loc[other]
            for score in scores:
                if diff[score].notna().any():
                    paired.append(dict(zip(channels,key),reference=other,metric=score,**estimate(diff[score])))
    save(pd.DataFrame(paired),'paired')
    main = data[(data.kind=='awgn')&(data.snr==10)]
    pivot = main.pivot(index=KEY,columns='method',values='psnr')
    pivot['delta'] = pivot[PERIOD]-pivot[SOFT]
    pivot['hit'] = main[main.method==PERIOD].set_index(KEY).missed_keys>0
    save(pivot.groupby(['dataset','case','hit']).delta.agg(['mean','size']).reset_index(),'key_hits')
    single = data[(data.seed%1000==605) & data.method.isin(['Framewise-Freeze',SOFT,FULL,RX,'x265-IDR'])]
    save(single.groupby(keys)[scores].mean().reset_index(),'single_seed')
    paired_hd = single[(single.kind=='awgn') & (single.snr==10) & single.dataset.isin(['UVG','HD'])]
    gain = paired_hd.pivot(index=['sequence','case','dataset'],columns='method',values='psnr')
    contrast = []
    for reference in (SOFT,RX,'x265-IDR'):
        diff = (gain[FULL]-gain[reference]).unstack('dataset')
        for label,group in diff.groupby('case'):
            contrast.append(dict(case=label,reference=reference,mean540=group.UVG.mean(),
                                 mean1080=group.HD.mean(),**estimate(group.HD-group.UVG)))
    save(pd.DataFrame(contrast),'resolution')
    gaps = []
    for label,group in pivot.groupby(['dataset','case']):
        for field in ['psnr','first','recovery','p5']:
            block = means.loc[(label[0],'awgn',10,label[1]),field]
            gap = block[ACK]-block[SOFT]
            gain_over_soft = block[FULL]-block[SOFT]
            gaps.append(dict(dataset=label[0],case=label[1],metric=field,ack_minus_soft=gap,
                             full_minus_soft=gain_over_soft,residual=block[ACK]-block[FULL],
                             fraction=gain_over_soft/gap if gap>.01 else np.nan))
    save(pd.DataFrame(gaps),'ack_gap')
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for row,dataset in enumerate(('DAVIS','UVG')):
        for column,case in enumerate(('clean','ge20_len8')):
            axis = axes[row,column]
            group = single[(single.kind=='awgn')&(single.dataset==dataset)&(single.case==case)]
            for name,block in group.groupby('method'):
                series = block.groupby('snr').psnr.mean()
                axis.plot(series.index,series,'o-',label=name)
            axis.set(title=f'{dataset} / {case}',xticks=[5,10,15],xlabel='AWGN SNR (dB)',ylabel='All-frame PSNR (dB)')
            axis.spines[['top','right']].set_visible(False)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside lower center',ncol=5,frameon=False)
    fig.savefig(REPORT/'channels.png',dpi=260)
    plt.close(fig)


if __name__ == '__main__':
    duration()
    if '--time-only' not in sys.argv:
        summary()
