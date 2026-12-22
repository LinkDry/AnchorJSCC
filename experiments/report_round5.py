"""Reduce seed-level results, then aggregate over videos and draw English figures."""
import argparse
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from anchorjscc.temporal import NAMES
from experiments.gate_round5 import OUT, REPORT, paired_ci

LABELS = ['Freeze','Rx-Temporal','Predictive','Fixed','AgeGate']
KEY = ['video','seed','case','method']
DATA = OUT/'evaluation'


def collect():
    videos = sorted(file.stem for file in DATA.glob('*.done'))
    if len(videos) != 30:
        raise ValueError('Incomplete evaluation')
    shutil.copyfile(DATA/'weights.json', REPORT/'weights.json')
    for name in ['stable','original','pool','fit1','fit2','fit3','fit4']:
        shutil.copyfile(OUT/f'{name}.csv',REPORT/f'{name}.csv')
    for ext,filename,columns in [('csv','metrics.csv',['frames','lost','psnr','ms_ssim','lost_psnr','lost_ms_ssim','steady_k']),
                                 ('events','events.csv.gz',['frame','offset','psnr','drop','ms_ssim','kappa'])]:
        raw = pd.concat([pd.read_csv(DATA/f'{video}.{ext}',names=KEY+columns) for video in videos])
        raw.to_csv(REPORT/filename,index=False,float_format='%.8g',lineterminator='\n')
    for label in ['Source',*NAMES]:
        image = Image.open(OUT/f'{label}.png')
        width = image.width//6
        tiles = [image.crop((index*width+295,90,index*width+615,410)) for index in range(6)]
        strip = Image.new('RGB',(1920,320))
        for index,tile in enumerate(tiles):
            strip.paste(tile,(320*index,0))
        strip.save(OUT/f'crop_{label}.png')
    fig, axes = plt.subplots(6,1,figsize=(14,14),layout='constrained')
    for axis,label,short in zip(axes,['Source',*NAMES],['Source',*LABELS]):
        axis.imshow(Image.open(OUT/f'crop_{label}.png'))
        axis.set(xticks=[],yticks=[],ylabel=short)
        for column in range(1,6):
            axis.axvline(320*column,color='white',lw=1)
    axes[0].set_xticks(np.arange(160,1920,320),['Before','Last lost','Rx +1','Rx +2','Rx +4','Rx +8'])
    axes[0].xaxis.tick_top()
    fig.savefig(REPORT/'probe.jpg',dpi=150)
    plt.close(fig)


def summarize(metrics,events):
    if len(metrics)!=4050 or metrics.duplicated(KEY).any():
        raise ValueError('Incomplete or duplicated video/seed records')
    if (metrics.groupby(KEY[:3]).lost.nunique()!=1).any():
        raise ValueError('Unpaired traces')
    controlled = events[events.case.str.startswith('probe')]
    counts = controlled.groupby(['case','method','offset']).video.nunique()
    if len(counts)!=80 or not (counts==30).all() or len(controlled)!=2400:
        raise ValueError('Controlled probe coverage failed')
    group = ['case','method']
    metrics['rate'] = metrics.lost/metrics.frames
    video = metrics.groupby(group+['video']).mean(numeric_only=True)
    averages = video.groupby(group)[['psnr','ms_ssim','rate','lost_psnr','lost_ms_ssim','steady_k']].mean()
    averages['lost_videos'] = video.groupby(group).lost_psnr.count()
    averages.to_csv(REPORT/'summary.csv',float_format='%.7f',lineterminator='\n')
    comparisons = []
    for case, frame in video.reset_index().groupby('case'):
        wide = frame.pivot(index='video',columns='method',values='psnr')
        for left,right in [(2,1),(3,2),(4,2),(4,3),(4,1)]:
            gains = wide[NAMES[left]]-wide[NAMES[right]]
            comparisons.append([case,NAMES[left],NAMES[right],gains.mean(),*paired_ci(gains.to_numpy()),(gains>0).sum()])
    pd.DataFrame(comparisons,columns=['case','method','reference','gain','low','high','wins']).to_csv(
        REPORT/'paired.csv',index=False,float_format='%.6f',lineterminator='\n')
    keys = group+['offset']
    recovery = events.groupby(keys+['video'])[['psnr','drop','ms_ssim','kappa']].mean().groupby(keys).mean()
    recovery['events'] = events.groupby(keys).size()
    recovery['videos'] = events.groupby(keys).video.nunique()
    recovery.to_csv(REPORT/'recovery.csv',float_format='%.7f',lineterminator='\n')
    return recovery.reset_index()


def finish(fig, filename):
    for axis in fig.axes:
        axis.grid(alpha=.2)
    handles,labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=5,frameon=False)
    fig.savefig(REPORT/filename,dpi=160)
    plt.close(fig)


def plot(recovery):
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for name,label in [('original','Original'),('stable','Stabilized')]:
        data = pd.read_csv(REPORT/f'{name}.csv')
        axes[0].plot(data.step,data.monitor_psnr,label=label)
    pool = pd.read_csv(REPORT/'pool.csv')
    for column,label in [('train_psnr','Training'),('monitor_psnr','Validation crops')]:
        axes[1].plot(pool.step,pool[column],label=label)
    axes[1].legend(loc='lower right',frameon=False)
    for axis,title in zip(axes,['One image / fresh AWGN','Spatial training / 30 monitor crops']):
        axis.set(title=title,xlabel='Optimizer updates',ylabel='PSNR (dB)')
    finish(fig,'training.png')
    fig,axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for row,length in enumerate((4,8)):
        subset = recovery[recovery.case==f'probe{length}']
        for axis,column,title in zip(axes[row],['psnr','drop'],['PSNR (dB)','Clean minus burst (dB)']):
            for name,label in zip(NAMES,LABELS):
                data = subset[subset.method==name]
                axis.plot(data.offset,data[column],'.-',label=label)
            axis.set(title=f'{length} lost frames / 30 videos',ylabel=title,xlabel='Received frame after burst',xticks=range(1,9))
    finish(fig,'recovery.png')
    fig,axes = plt.subplots(1,2,figsize=(11,4),layout='constrained')
    data = pd.read_csv(REPORT/'fit4.csv')
    for column,label in [('steady_k','Steady'),('after_k','First received')]:
        axes[0].plot(data.step,data[column],'.-',label=label)
    axes[0].set(title='AgeGate during training',xlabel='Optimizer updates',ylabel='Mean anchor weight')
    for length in (4,8):
        data = recovery[(recovery.method==NAMES[4]) & (recovery.case==f'probe{length}')]
        axes[1].plot(data.offset,data.kappa,'.-',label=f'{length} lost')
    axes[1].axhline(.25,color='grey',ls='--',label='Fixed')
    axes[1].legend(frameon=False,loc='center right')
    axes[1].set(title='Controlled recovery',xlabel='Received frame after burst',ylabel='Mean anchor weight')
    finish(fig,'gate.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect',action='store_true')
    if parser.parse_args().collect:
        collect()
    plot(summarize(pd.read_csv(REPORT/'metrics.csv'),pd.read_csv(REPORT/'events.csv.gz')))
