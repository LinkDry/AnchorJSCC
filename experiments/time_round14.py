"""Frozen paired probes; intervention measured at identical pre-update state."""
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from anchorjscc.compensated import parse
from experiments.eval_round13 import (FULL, SOFT, MANIFEST, SEEDS, MP4Sequences, entries,
    read_clip, digest, verify_data, restore, budget, trace_for, transmit, prepare, psnr, metrics)

REPORT = Path(__file__).resolve().parents[1] / 'reports/14'
FPS = {'DAVIS': 24, 'UVG': 120, 'Stride4': 30, 'HD': 120}


def frozen(name):
    model, path = restore(name)
    expected = pd.read_csv(REPORT.parent / '13' / f'DAVIS_{name}.csv').checkpoint.unique()
    if list(expected) != [digest(path)]:
        raise ValueError('Round 13 weight mismatch')
    return model


def cases(video, seed, labels, start=11):
    for label in labels:
        if label.startswith('ge'):
            rate, length = label[2:].split('_len')
            mask = trace_for(video, seed, 10, int(rate)/100, int(length), 128).erased
        else:
            mask = torch.zeros(video.shape[:2], dtype=torch.bool, device=video.device)
            if label.startswith('probe'):
                count = int(label[5:])
                if start + count + 8 > video.size(1):
                    raise ValueError('Short probe')
                mask[:, start:start+count] = True
            elif label != 'clean':
                raise ValueError(label)
        yield label, mask


def replay(model, video, decoded, anchors, values, mask, fps):
    lost = mask[0].cpu().numpy()
    size = video.shape[-2:]
    previous = torch.full_like(video[:, 0], .5)
    scores, events = [], []
    run = 0
    for index, image in enumerate(decoded.unbind(1)):
        if lost[index]:
            run += 1
        else:
            header = parse(values[:, index], size, model.control_stride)
            if anchors is None:
                previous = model.update(image, previous, header)
            elif run:
                candidate = model.candidate(image, previous, header)
                maps = model.controls(*candidate, anchors[:, index], 1.)
                off = model.finish(*candidate, maps, False, False)
                previous = model.finish(*candidate, maps, True, True)
                events.append(dict(index=index, length=run, ms=1000*run/fps, gate=maps[1].mean(),
                                   off=psnr(off, video[:, index]).mean()))
            else:
                previous = model.reconstruct(image, previous, header, anchors[:, index])
            run = 0
        scores.append(psnr(previous, video[:, index]).mean())
    scores = torch.stack(scores).cpu().numpy()
    for event in events:
        event.update(gate=float(event['gate']), off=float(event['off']), full=scores[event['index']])
    values = metrics(scores, scores, lost)
    for key in ('ms_ssim', 'recovery_ms'):
        del values[key]
    return values, events


@torch.inference_mode()
def run(root):
    torch.set_num_threads(4)
    REPORT.mkdir(exist_ok=True)
    verify_data()
    models = {name: frozen(name) for name in (FULL, SOFT)}
    rows, gates = [], []
    started = time.time()
    for dataset, videos in [('UVG', ((read_clip(root, files)[0], name) for name, files in entries(root))),
                            ('DAVIS', MP4Sequences(MANIFEST, 'val'))]:
        for index, (frames, sequence) in enumerate(videos):
            for group in (['UVG', 'Stride4'] if dataset == 'UVG' else ['DAVIS']):
                short = group == 'Stride4'
                video = frames[None, ::4 if short else 1].cuda()
                size = video.shape[-2:]
                labels = ['ge20_len4', 'ge20_len8']
                if group != 'DAVIS':
                    labels += ['probe4', 'probe8']
                if group == 'UVG':
                    labels += ['probe16', 'probe24', 'probe32', 'probe40']
                for name, model in models.items():
                    with torch.autocast('cuda', torch.bfloat16):
                        packet = model.emit(video)
                    budget(model, name, packet, size)
                    for base in SEEDS:
                        seed = base + 1000 * index
                        trace = trace_for(video, seed, 10, 0, 1, 128)
                        values = transmit(packet, size, trace, 128)
                        with torch.autocast('cuda', torch.bfloat16):
                            decoded, anchors = prepare(model, name, values, trace, size)
                            for case, mask in cases(video, seed, labels, 6 if short else 11):
                                key = dict(dataset=group, sequence=sequence, seed=seed, case=case)
                                result, events = replay(model, video, decoded, anchors, values, mask, FPS[group])
                                rows.append(dict(**key, method=name, **result))
                                gates.extend(dict(**key, **event) for event in events)
                        del decoded, anchors
            print(sequence, len(rows), round(time.time()-started), flush=True)
            pd.DataFrame(rows).to_csv(REPORT/'duration.csv', index=False)
            pd.DataFrame(gates).to_csv(REPORT/'gates.csv', index=False)


if __name__ == '__main__':
    run(Path(sys.argv[1]))
