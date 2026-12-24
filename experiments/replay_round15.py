"""Recover missing tail statistics and archive paired Probe8 examples locally."""
import sys

import numpy as np
import pandas as pd
import torch

from experiments.eval_round10 import restore10, trace_for, digest
from experiments.eval_round11 import restore11
from experiments.ray_round15 import (CACHE, REPORT, NAMES, SEEDS, budget, cases, chunk_apply,
    frozen, metrics, prepare, psnr, replay, transmit, verify_data, videos, RX)

HISTORY = ('Soft16', 'Reset1', 'Reset2', 'LF4', 'LF8', 'LF12')
EXAMPLES = ('shooting', 'bike-packing')
OFFSETS = [19, 20, 22]


def historical(name):
    number = 11 if name.startswith('Reset') else 10
    model, path = (restore11 if number == 11 else restore10)(name)
    archive = pd.read_csv(REPORT.parent/str(number)/f'metrics_{name}.csv')
    assert list(archive.checkpoint.unique()) == [digest(path)]
    return model, archive.query("case == 'ge20_len8'").set_index(['sequence', 'seed'])


@torch.inference_mode()
def run(visual):
    torch.set_num_threads(3)
    verify_data()
    models = {name: (frozen(name), None) if visual else historical(name)
              for name in (NAMES if visual else HISTORY)}
    rows = []
    label = 'probe8' if visual else 'ge20_len8'
    for index, (frames, sequence) in enumerate(videos(None, 'DAVIS')):
        if visual and sequence not in EXAMPLES:
            continue
        video = frames[None, :23 if visual else None].cuda()
        size = video.shape[-2:]
        images = {'Source': video[0, OFFSETS].cpu().numpy()}
        for name, (model, archive) in models.items():
            with torch.autocast('cuda', torch.bfloat16):
                packet = chunk_apply(model.emit, video, 4) if name == RX else model.emit(video)
            budget(model, name, packet, size)
            for base in SEEDS[:1] if visual else SEEDS:
                seed = base + 1000*index
                if visual:
                    full = frames[None].cuda()
                    trace = trace_for(full, seed, 10, 0, 1, 128)
                    trace = type(trace)(trace.erased[:, :23], trace.fading[:, :23], trace.noise[:, :23])
                    mask = next(cases(full, seed, [label]))[1][:, :23]
                    del full
                else:
                    trace = trace_for(video, seed, 10, 0, 1, 128)
                    mask = next(cases(video, seed, [label]))[1]
                received = transmit(packet, size, trace, 128)
                with torch.autocast('cuda', torch.bfloat16):
                    decoded, anchors = prepare(model, name, received, trace, size)
                    output = replay(model, name, decoded, anchors, received, mask, size)
                values = psnr(output, video)[0].cpu().numpy()
                row = dict(method=name, sequence=sequence, seed=seed)
                if visual:
                    images[name] = output[0, OFFSETS].float().cpu().numpy()
                    rows.extend(dict(**row, offset=pos-18, psnr=values[pos]) for pos in OFFSETS)
                else:
                    reference = archive.loc[sequence, seed]
                    lost = mask[0].cpu().numpy()
                    assert reference['mask'] == 'm'+np.packbits(lost).tobytes().hex()
                    scores = metrics(values, values, lost)
                    rows.append(dict(**row, psnr=scores['psnr'], archived=reference.psnr, p5=scores['p5']))
                del output, decoded, anchors
        if visual:
            np.savez(CACHE/f'{sequence}.npz', **images)
        print(sequence, len(rows), flush=True)
        pd.DataFrame(rows).to_csv(REPORT/('visual.csv' if visual else 'tail.csv'), index=False)


if __name__ == '__main__':
    run('visual' in sys.argv)
