"""Publication plots and checks against the committed per-video results."""
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT/'reports/15'
FIG = REPORT/'paper_figs'
CACHE = ROOT/'outputs/round15'
BLUE, RED, GREEN, PURPLE, GRAY = '#0072B2', '#CC5500', '#008561', '#97437C', '#465368'
RX, SOFT, FULL = 'Rx-Multiscale', 'Soft-Synth', 'OneShot-Reset'
mpl.rcParams.update({'font.size': 10, 'axes.spines.right': False, 'axes.spines.top': False,
    'axes.edgecolor': GRAY, 'text.color': '#172638', 'axes.axisbelow': True, 'pdf.fonttype': 42,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'legend.frameon': False,
    'lines.linewidth': 1.8, 'legend.fontsize': 9, 'axes.labelsize': 10})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(FIG/f'fig_{name}.{ext}', dpi=300, bbox_inches='tight', pad_inches=.09)
    plt.close(fig)


def read(path):
    return pd.read_csv(REPORT.parent/path)


def duration():
    data = read('14/duration_video.csv')
    raw = data[(data.dataset == 'UVG') & data.case.str.startswith('probe')]
    assert len(raw) == 42
    group = raw.groupby('case')[['ms','first','gate']].mean().sort_values('ms')
    stats = read('14/duration_ci.csv').query("dataset == 'UVG' and metric == 'first'")
    group = group.join(stats.set_index('case')[['low','high','mean']])
    np.testing.assert_allclose(group['first'], group['mean'], atol=1e-7)
    time, gain = group.ms, group['first']
    slope, intercept = np.polyfit(time, gain, 1)
    local, linear = np.interp(0, gain, time), -intercept/slope
    print('Interpolation / LS:', local, linear, 'r:', time.corr(gain), gain.corr(group.gate))
    group.to_csv(REPORT/'duration.csv')
    fig, left = plt.subplots(figsize=(7.3, 3.5))
    right = left.twinx()
    right.spines['right'].set_visible(True)
    left.axhline(0, color=GRAY, lw=.8, ls=':')
    left.grid(axis='y', alpha=.18)
    band = left.axvspan(local, linear, color='#E8D186', alpha=.46, label='Zero estimates: 142–157 ms')
    line = left.errorbar(time, gain, yerr=[gain-group.low, group.high-gain], capsize=3,
                         fmt='o-', color=BLUE, label='Gain (95% CI)')
    gate, = right.plot(time, group.gate, 's--', color=RED, label='Mean gate')
    left.set(xticks=time, xticklabels=[str(round(value)) for value in time], xlabel='Nominal outage (ms)',
             ylim=(-.86,.91), ylabel='First-frame PSNR gain (dB)')
    left.yaxis.label.set_color(BLUE)
    left.text(.035,.91, f'UVG96   /   Duration vs. gain: r = {time.corr(gain):.4f}', transform=left.transAxes)
    right.set_ylim(.066,.195)
    right.set_ylabel('Reset gate', color=RED)
    fig.legend(handles=[line, gate, band], loc='lower center', bbox_to_anchor=(.5,.89), ncol=3)
    save(fig, 'duration_law')


def factorial():
    data = read('13/summary.csv').query("dataset == 'DAVIS' and case == 'probe8'").set_index('method')
    table = data.loc[['Off', 'Struct-Only', 'Decay-Only', FULL], ['sum4']].copy()
    table['gain'] = table.sum4-table.sum4.iloc[0]
    table.to_csv(REPORT/'cells.csv')
    interaction = read('13/factorial.csv').query(
        "dataset=='DAVIS' and case=='probe8' and metric=='sum4' and term=='interaction'").iloc[0]
    off, struct, decay, full = table.gain
    delta = full-struct-decay
    np.testing.assert_allclose(delta, interaction['mean'])
    fig, axis = plt.subplots(figsize=(6.6,3.3))
    axis.grid(axis='y', alpha=.2)
    axis.axhline(0, color=GRAY, lw=.8)
    axis.bar(range(4), table.gain, width=.57, color=[GRAY,BLUE,PURPLE,GREEN])
    axis.plot([2.6,3.4],[struct+decay]*2,color='#172638',ls='--',lw=1.1)
    axis.annotate('', (3.48,full), (3.48,struct+decay), arrowprops={'arrowstyle':'<->','color':RED})
    for idx, gain in enumerate(table.gain):
        axis.text(idx, gain+.065 if gain>=0 else -.17, f'{gain:+.3f}', ha='center')
    axis.set(xticks=range(4), xticklabels=['Off','Struct-Only','Decay-Only','Full'],
             ylabel='Gain vs. Off (dB·frame)', ylim=(-.25,1.92), xlim=(-.6,3.72))
    axis.set_title(f'Interaction: +{delta:.3f} dB·frame   /   95% CI [{interaction.lower:.3f}, {interaction.upper:.3f}]', pad=12)
    axis.text(.03,.88,'DAVIS  /  Probe8\nRecovery +1 to +4', transform=axis.transAxes, va='top', fontsize=9)
    save(fig, 'factorial_2x2')


def tradeoff():
    tail = read('15/tail.csv')
    assert len(tail) == 540 and (tail.psnr-tail.archived).abs().max() < .002
    rows = []
    for name, percent in zip(['Soft16','Reset1','Reset2','LF4','LF8','LF12'], np.array([0,1,2,4,8,12])*100/96):
        number = 11 if name.startswith('Reset') else 10
        source = f'{number}/metrics_{name}.csv'
        data = read(source)
        p5 = tail[tail.method == name].groupby('sequence').p5.mean().mean()
        rows.append(dict(method=name, percent=percent, source=source, p5=p5,
                         clean=data.query("case == 'clean'").psnr.mean(),
                         first=data.query("case == 'probe8'").abs1.mean()))
    table = pd.DataFrame(rows)
    table['tax'] = table.clean.iloc[0]-table.clean
    table.to_csv(REPORT/'tradeoff.csv',index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11,3.25), gridspec_kw={'width_ratios':[1,1.15,1.1]})
    for axis, metrics in zip(axes[:2], [['tax'], ['first', 'p5']]):
        for metric in metrics:
            color, marker, label = {'tax':(RED,'o','Clean cost'), 'first':(BLUE,'s','Probe8 +1'),
                                    'p5':(GREEN,'^','GE20/8 bottom 5%')}[metric]
            values = table[metric]-table[metric].iloc[0]
            for ids, style in [([0,1,2],'-'), ([0,3,4,5],'--')]:
                axis.plot(table.percent.iloc[ids], values.iloc[ids], marker+style,
                          color=color, label=label if style=='-' else None)
        axis.grid(axis='y', alpha=.2)
        axis.set(xlabel='Anchor budget (%)', xticks=table.percent,
                 xticklabels=['0','1.04','2.08','4.17','8.33','12.5'])
        axis.tick_params(axis='x', labelrotation=55, labelsize=8)
    axes[0].set_ylabel('Clean cost (dB)')
    axes[1].set_ylabel('Gain vs. Soft16 (dB)')
    tax = read('11/tax.csv').set_index('stage')['mean']
    parts = [tax.slot_total, tax.matched+tax.noiseless, tax.noise_total, tax.LF4]
    np.testing.assert_allclose(sum(parts), -table.tax.iloc[3], atol=1e-5)
    axes[2].barh(range(4), parts, color=[RED,BLUE,RED,BLUE])
    axes[2].set(yticks=range(4), yticklabels=['Slots','Base','Noise','Refit'], xlim=(-.51,.29), xlabel='LF4 step effect (dB)')
    axes[2].invert_yaxis()
    axes[2].axvline(0,color=GRAY,lw=.8)
    for idx, val in enumerate(parts):
        axes[2].text(val+np.sign(val)*.01, idx, f'{val:+.3f}', va='center',ha='left' if val>0 else 'right',fontsize=8)
    handles = [line for axis in axes[:2] for line in axis.get_legend_handles_labels()[0]]
    handles.extend(plt.Line2D([], [], color=GRAY, ls=style, label=label) for style,label in [('-', 'Reset (R11)'),('--','LF (R10)')])
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5,.89), ncol=5)
    fig.subplots_adjust(wspace=.45)
    save(fig, 'tradeoff_davis')


def cliff():
    data = read('15/channels.csv')
    fig, axes = plt.subplots(2, 3, figsize=(10.2,5.85), gridspec_kw={'width_ratios':[1,1,1.12]})
    styles = {RX:(GRAY,'o'), SOFT:(BLUE,'s'), FULL:(RED,'^'), 'x265-IDR':(GREEN,'D'), 'x265-Inter':(PURPLE,'X')}
    for row, dataset in enumerate(['DAVIS','UVG']):
        sub = data[data.dataset==dataset]
        for axis, case in zip(axes[row,:2], ['clean','ge20_len8']):
            for name, (color, marker) in styles.items():
                line = sub[(sub.method==name)&(sub.case==case)&(sub.kind=='awgn')].sort_values('snr')
                assert len(line)==3
                axis.plot(line.snr, line.psnr, marker, ls='--' if name.startswith('x265') else '-',
                          color=color, label=name, markersize=5, mfc='white' if name==SOFT else color)
            axis.set(xticks=[5,10,15], ylim=(9,34), xlim=(4,16))
            axis.grid(axis='y', alpha=.25)
            if row:
                axis.set_xlabel('AWGN SNR (dB)')
        axes[row,0].set_ylabel(f'{dataset}  /  PSNR (dB)')
        axis = axes[row,2]
        for index, name in enumerate([RX,SOFT,FULL]):
            color, marker = styles[name]
            for pos, case in enumerate(['clean','probe8','ge20_len8']):
                pair = sub[(sub.kind=='rayleigh')&(sub.method==name)&(sub.case==case)].set_index('stage')
                before, after = pair.loc['frozen','psnr'], pair.loc['adapted','psnr']
                offset = pos+.18*(index-1)
                axis.plot([offset]*2,[before,after],color=color, lw=1.2)
                axis.plot(offset,before,marker,color=color,mfc='white',ms=5)
                axis.plot(offset,after,marker,color=color,ms=5)
        axis.set(xticks=[0,1,2],xticklabels=['Clean','Probe8','GE20/8'],xlim=(-.45,2.45))
        axis.grid(axis='y', alpha=.25)
    for axis, label in zip(axes[0],['AWGN  /  Clean','AWGN  /  GE20/8','Rayleigh  /  10 dB']):
        axis.set_title(label,pad=10)
    axes[1,2].set_xlabel('Open: frozen    Filled: adapted')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5,.96),ncol=5)
    fig.subplots_adjust(wspace=.3,hspace=.25,top=.88)
    save(fig,'snr_cliff')


def visual():
    scores = read('15/visual.csv')
    fig, axes = plt.subplots(6,5,figsize=(10,8.6),gridspec_kw={'width_ratios':[1.62,1,1,1,1]})
    regions = []
    for block, sequence in enumerate(['shooting','bike-packing']):
        images = np.load(CACHE/f'{sequence}.npz')
        source = images['Source'].transpose(0,2,3,1)
        change = np.abs(source[2]-source[0]).mean(-1)
        length = 144
        _, top, left = max((change[row:row+length,col:col+length].mean(),row,col)
                           for row in range(0,change.shape[0]-length,16)
                           for col in range(0,change.shape[1]-length,16))
        regions.append(dict(sequence=sequence,top=top,left=left,side=length))
        for index, offset in enumerate([1,2,4]):
            axes_row = axes[3*block+index]
            axes_row[0].imshow(source[index].clip(0,1))
            axes_row[0].add_patch(Rectangle((left-.5,top-.5),length,length,fill=False,ec='#FF1818',lw=1.5))
            axes_row[0].set_ylabel(f'{sequence}   +{offset}',fontsize=8)
            for axis, name in zip(axes_row[1:], ['Source', RX, SOFT, FULL]):
                crop = images[name][index,:,top:top+length,left:left+length].transpose(1,2,0)
                axis.imshow(crop.clip(0,1))
                if name!='Source':
                    row = scores[(scores.sequence==sequence)&(scores.offset==offset)&(scores.method==name)]
                    axis.set_xlabel(f'{row.psnr.item():.2f} dB',labelpad=1,fontsize=9)
            for axis in axes_row:
                axis.set(xticks=[],yticks=[])
                axis.spines[:].set_visible(False)
    for axis, label in zip(axes[0],['Source / Probe8','Source crop',RX,SOFT,FULL]):
        axis.set_title(label,fontsize=10)
    pd.DataFrame(regions).to_csv(REPORT/'regions.csv',index=False)
    fig.subplots_adjust(hspace=.25,wspace=.02)
    save(fig,'visual_recovery')


if __name__ == '__main__':
    for action in sys.argv[1:] or ['factorial', 'duration','tradeoff','visual','cliff']:
        globals()[action]()
