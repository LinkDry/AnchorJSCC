"""Common trace evaluation with receiver-side factorial replay and per-frame archive."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as ms_ssim

from anchorjscc.channel import transmit
from anchorjscc.methods import trace_for
from anchorjscc.video import MP4Sequences
from experiments.eval_round10 import FRAME, RX, SEEDS, budget, chunk_apply, masks, prepare, replay, restore10
from experiments.eval_round12 import read_clip
from experiments.gate_round5 import digest
from experiments.train_round13 import FULL, OUT, REPORT, SOFT, build
from experiments.train_round5 import MANIFEST, psnr, verify_data
from experiments.uvg_round12 import entries

CELLS = ('Off', 'Struct-Only', 'Decay-Only', FULL)
MAIN = (FRAME, RX, SOFT, FULL)
BLANK = 'Blank'


def restore(name):
    if name in (FRAME, RX):
        return restore10(name)
    key = FULL if name == BLANK else name
    path = OUT / f'{key}.pt'
    model, metadata = build(key)
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if any(saved[field] != value for field, value in metadata.items()):
        raise ValueError(name)
    model.load_state_dict(saved['state'])
    if name == BLANK:
        model.use_context = False
    return model.eval(), path


def metrics(values, similarity, lost):
    received = np.sort(values[~lost])
    starts = np.flatnonzero(lost[:-1] & ~lost[1:]) + 1
    window = np.zeros_like(lost)
    for start in starts:
        for index in range(start, min(start + 4, len(lost))):
            if lost[index]:
                break
            window[index] = True

    def average(data):
        return float(data.mean()) if len(data) else np.nan

    return dict(psnr=average(values), ms_ssim=average(similarity), received=len(received),
                events=len(starts), eligible=int(window.sum()), first=average(values[starts]),
                recovery=average(values[window]), recovery_ms=average(similarity[window]),
                p5=average(received[:(len(received)+19)//20]), p10=average(received[:(len(received)+9)//10]))


def outputs(model, name, decoded, anchors, values, mask, size):
    if name != FULL:
        return [(name, replay(model, name, decoded, anchors, values, mask, size))]
    missing = mask[..., None, None, None]
    cells = model.factorial(decoded.masked_fill(missing, 0), anchors.masked_fill(missing, 0),
                            values.masked_fill(mask[..., None, None], 0), mask, size)
    return zip(CELLS, cells, strict=True)


def evaluate(model, name, video, sequence, index, archive):
    size = video.shape[-2:]
    with torch.autocast('cuda', torch.bfloat16):
        packet = chunk_apply(model.emit, video) if name in (FRAME, RX) else model.emit(video)
    usage = budget(model, name, packet, size)
    for base in SEEDS:
        seed = base + 1000 * index
        trace = trace_for(video, seed, 10, 0, 1, 128)
        values = transmit(packet, size, trace, 128)
        with torch.autocast('cuda', torch.bfloat16):
            decoded, anchors = prepare(model, name, values, trace, size)
        reference = {}
        for case, mask in masks(video, seed, trace):
            lost = mask[0].cpu().numpy()
            with torch.autocast('cuda', torch.bfloat16):
                results = outputs(model, name, decoded, anchors, values, mask, size)
            for label, result in results:
                scores = psnr(result, video)[0].cpu().numpy()
                similarity = torch.cat([ms_ssim(pred, target, data_range=1., reduction='none').reshape(-1)
                                        for pred, target in zip(result[0].split(4), video[0].split(4), strict=True)]).cpu().numpy()
                key = f'{sequence}_{seed}_{case}_{label}'
                archive[key] = np.stack((scores, similarity, lost))
                row = dict(sequence=sequence, method=label, seed=seed, case=case, frames=len(scores),
                           width=size[1], height=size[0], mask='m' + np.packbits(lost).tobytes().hex(),
                           **usage, **metrics(scores, similarity, lost))
                if case == 'clean':
                    reference[label] = scores
                elif case.startswith('probe'):
                    np.testing.assert_allclose(scores[:11], reference[label][:11], atol=1e-4)
                    for offset in range(1, 9):
                        frame = 10 + int(case[-1]) + offset
                        row[f'abs{offset}'] = scores[frame]
                        row[f'drop{offset}'] = reference[label][frame] - scores[frame]
                    row['sum4'] = sum(float(row[f'abs{offset}']) for offset in range(1, 5))
                yield row
                del result
            del results
            if name == BLANK:
                break
        del decoded, anchors, values


@torch.inference_mode()
def run(root, names):
    torch.set_num_threads(4)
    verify_data()
    for name in names:
        model, path = restore(name)
        for dataset in ('DAVIS', 'UVG'):
            rows, archive = [], {}
            if dataset == 'DAVIS':
                videos = MP4Sequences(MANIFEST, 'val')
                manifest = digest(MANIFEST)
            else:
                videos = ((read_clip(root, files)[0], sequence) for sequence, files in entries(root))
                manifest = digest(root / 'checksums.sha256')
            for index, (frames, sequence) in enumerate(videos):
                rows.extend(evaluate(model, name, frames[None].cuda(), sequence, index, archive))
                if index % 10 == 9:
                    print(dataset, name, index+1, len(rows), flush=True)
            table = pd.DataFrame(rows).assign(checkpoint=digest(path), manifest=manifest)
            stem = REPORT / f'{dataset}_{name}'
            table.to_csv(stem.with_suffix('.csv'), index=False)
            np.savez_compressed(stem.with_suffix('.npz'), **archive)
            print(dataset, name, len(rows), table.groupby('method').psnr.mean().round(4).to_dict(), flush=True)
        del model


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:] or (*MAIN, BLANK))
