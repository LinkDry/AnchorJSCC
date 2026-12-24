"""Audit matching, summarize by video, and index earlier locked tables."""
import hashlib

import numpy as np
import pandas as pd

from experiments.paper_round15 import REPORT, ROOT, RX, SOFT, FULL, read


def contrast(frame, pairs):
    rows = []
    for (dataset, case), group in frame.groupby(['dataset','case']):
        table = group.pivot(index='sequence', columns=['stage','method'], values='psnr')
        assert len(table) == (30 if dataset=='DAVIS' else 7) and not table.isna().any().any()
        for target, baseline in pairs:
            delta = (table[target]-table[baseline]).to_numpy()
            draws = np.random.default_rng(50).choice(delta, (10000,len(delta))).mean(1)
            low, high = np.quantile(draws, [.025,.975])
            rows.append(dict(dataset=dataset, case=case, target='/'.join(target), baseline='/'.join(baseline),
                             mean=delta.mean(), low=low, high=high, wins=sum(delta>0), videos=len(delta)))
    return pd.DataFrame(rows)


def rayleigh():
    data = pd.concat([read('15/frozen.csv'),read('15/adapted.csv')], ignore_index=True)
    assert len(data) == 37*3*8
    data.loc[data.oracle,'stage'] = 'ideal-control'
    old = read('14/matrix.csv').query("kind == 'rayleigh'")
    keys = ['dataset','sequence','case','method','seed']
    check = old.merge(data.query("stage == 'frozen'"), on=keys, validate='1:1')
    error = (check.psnr_x-check.psnr_y).abs().max()
    print('R14 replication max dB', error)
    assert len(check)==111 and error<.002
    pairs = [(('ideal-control',name),('frozen',name)) for name in (SOFT,FULL)]
    pairs += [(('adapted',name),('frozen',name)) for name in (RX,SOFT,FULL)]
    pairs += [((stage,FULL),(stage,base)) for stage in ('frozen','adapted') for base in (RX,SOFT)]
    contrast(data, pairs).to_csv(REPORT/'paired.csv',index=False)
    rows = []
    for stage in ['frozen','adapted']:
        rates = read(f'15/ber_{stage}.csv')
        assert len(rates) == 2*2671
        for (dataset,name), group in rates.groupby(['dataset','method']):
            for case, sample in [('clean',group), ('ge20_len8',group[~group.ge_lost])]:
                for label, part in [('all',sample), ('deep',sample[sample.power<.1]),
                                    ('other',sample[sample.power>=.1])]:
                    rows.append(dict(stage=stage,dataset=dataset,method=name,case=case,level=label,
                        frames=len(part), motion_ber=part.motion_errors.sum()/part.motion_bits.sum(),
                        scale_ber=part.scale_errors.sum()/part.scale_bits.sum(),
                        error_frames=(part.motion_errors+part.scale_errors>0).sum(),
                        errors=(part.motion_errors+part.scale_errors).sum()))
    pd.DataFrame(rows).to_csv(REPORT/'control.csv',index=False)
    log = read('15/training.csv')
    assert len(log)==3000 and log.groupby('step').paired.nunique().eq(1).all()
    assert all(len(group)==1000 and group.step.nunique()==1000 for _,group in log.groupby('method'))
    return data.assign(kind='rayleigh',snr=10)


def digital():
    data, audit = read('15/separation.csv'), read('15/packets.csv')
    assert len(data)==444 and len(audit)==2671*6
    assert ((audit.energy-audit.uses).abs()/audit.uses < 2e-5).all()
    assert ((audit.au_bytes+6)*8 <= audit.info_bits).all()
    assert (audit.blocks==audit.uses//486).all() and (audit.info_bits==audit.blocks*972).all()
    assert (audit.groupby(['sequence','method','frame']).au_bytes.nunique()==1).all()
    stats = audit.groupby(['dataset','method','snr']).agg(frames=('frame','size'),
        blocks=('blocks','sum'), bad=('bad_blocks','sum'), crc_pass=('crc','sum'), idrs=('idr','sum'),
        empty=('au_bytes',lambda series:(series==0).sum()), restarts=('restart','sum'),
        au_bytes=('au_bytes','sum'), info_bits=('info_bits','sum'), uses=('uses','sum'))
    stats['bler'] = stats.bad/stats.blocks
    stats['fer'] = 1-stats.crc_pass/stats.frames
    stats['bits_per_use'] = stats.info_bits/stats.uses
    stats['source_per_use'] = stats.au_bytes*8/stats.uses
    stats.to_csv(REPORT/'phy.csv')
    data.groupby(['dataset','method','snr','case'])[['frames','ge','missing','blocked']].sum().to_csv(REPORT/'plc.csv')
    old = read('14/matrix.csv').query("kind=='awgn' and dataset!='HD' and seed%1000==605 and case!='probe8' and case in ['clean','ge20_len8'] and method=='OneShot-Reset'")
    paired = data.merge(old,on=['sequence','dataset','seed','snr','case'],validate='m:1')
    assert len(paired)==444 and (paired['ge']==paired.frames_y-paired.received_y).all()
    return data.assign(stage='LDPC',kind='awgn')


def main():
    sep = digital()
    ray = rayleigh()
    channels = pd.concat([sep,ray]).groupby(['dataset','stage','method','kind','snr','case'])[
        ['psnr','ms_ssim','first','recovery','p5','p10']].mean().reset_index()
    awgn = read('14/single_seed.csv').query("kind=='awgn' and method in ['Soft-Synth','Rx-Multiscale','OneShot-Reset'] and dataset!='HD'")
    assert len(awgn.query("case in ['clean','ge20_len8']"))==36
    summary = pd.concat([channels,awgn.assign(stage='frozen')], ignore_index=True)
    summary.to_csv(REPORT/'channels.csv',index=False)
    tables = []
    for number in range(11,16):
        source = f'{number}/'+('summary.csv' if number<15 else 'channels.csv')
        table = read(source)
        if number == 11:
            table['dataset'] = 'DAVIS'
        if number<14:
            table = table.assign(kind='awgn',snr=10)
        if number<15:
            table['stage'] = np.where(table.method=='x265-IDR','ideal-3K','archive')
        tables.append(table.assign(source=source))
    pd.concat(tables, ignore_index=True).to_csv(REPORT/'master.csv',index=False)
    files = [path for path in (ROOT/'checkpoints/round15').glob('*.pt')]
    files += [path for number in range(11,16) for path in (ROOT/f'reports/{number}').glob('*.csv')
              if path != REPORT/'sources.csv']
    hashes = []
    for path in sorted(files):
        content = path.read_bytes()
        if path.suffix == '.csv':
            content = content.replace(b'\r\n', b'\n')
        hashes.append(dict(file=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(content).hexdigest(),
                           format='LF' if path.suffix == '.csv' else 'binary'))
    pd.DataFrame(hashes).to_csv(REPORT/'sources.csv',index=False)


if __name__ == '__main__':
    main()
