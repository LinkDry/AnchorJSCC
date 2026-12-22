"""Full-resolution spatial acceptance. No temporal fitting or selection on val."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

from anchorjscc.channel import uses
from anchorjscc.methods import freeze_received, trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.video import MP4Sequences
from experiments.train_round5 import MANIFEST, OUT, ROOT, psnr, verify_data

REPORT = ROOT / 'reports/05'
SEEDS = (505, 506, 507, 508, 509)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pool():
    checkpoint = torch.load(OUT / 'pool.pt', map_location='cpu', weights_only=True)
    if checkpoint['step'] != checkpoint['steps'] or not checkpoint['stable']:
        raise RuntimeError('Not a completed stabilized model')
    model = SwinJSCC('small', 48, stable=True)
    model.load_state_dict(checkpoint['backbone'])
    return model.cuda().eval()


def chunk_apply(fn, values, chunk=4):
    return torch.cat([fn(part) for part in values.split(chunk, dim=1)], dim=1)


def paired_ci(gains):
    rng = np.random.default_rng(50)
    draws = rng.choice(gains, (10000, len(gains))).mean(1)
    return np.quantile(draws, [.025, .975]).tolist()


@torch.inference_mode()
def main():
    verify_data()
    model = load_pool()
    REPORT.mkdir(exist_ok=True, parents=True)
    videos = MP4Sequences(MANIFEST, 'val')
    rows = []
    for index, (frames, name) in enumerate(videos):
        if len(frames) != videos.records[index]['frames']:
            raise RuntimeError(name)
        target = frames[None].cuda()
        size = target.shape[-2:]
        seed = SEEDS[0] + index*1000
        clean = trace_for(target, seed, 10, 0, 1, 48)
        with torch.autocast('cuda', torch.bfloat16):
            symbols = chunk_apply(model.encode, target)
            from anchorjscc.channel import transmit
            received = transmit(symbols, size, clean, 48)
            latent = model.equalize_to_latent(received, size, clean.fading, clean.erased, 10)
            decoded = chunk_apply(lambda latent: model.decode_latent(latent, size), latent).float()
        scores = psnr(decoded, target)
        row = dict(sequence=name, frames=len(frames), seed=seed, width=size[1], height=size[0],
                   uses=uses(size,48), energy_error=(symbols.square().sum((-2,-1))-uses(size,48)).abs().max().item(),
                   clean=scores.mean().item())
        for length in (4, 8):
            mask = trace_for(target, seed, 10, .2, length, 48).erased
            frozen = freeze_received(decoded, mask)
            row[f'erased{length}'] = mask.sum().item()
            row[f'ge20_len{length}'] = psnr(frozen,target).mean().item()
        rows.append(row)
        if index < 3:
            save_image(torch.stack([target[0,0],decoded[0,0]]), REPORT / f'val{index}.png', nrow=2)
        print(name, round(row['clean'], 3), flush=True)
    with (REPORT/'gate.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    scores = np.array([row['clean'] for row in rows])
    summary = dict(clean=scores.mean(), videos=len(rows), frames=sum(row['frames'] for row in rows),
                   sha256=digest(OUT/'pool.pt'), manifest=digest(MANIFEST))
    for length in (4, 8):
        key = f'ge20_len{length}'
        burst = np.array([row[key] for row in rows])
        summary[key] = burst.mean()
        summary[key+'_drop_ci'] = paired_ci(scores-burst)
    summary['passed'] = bool(len(rows)==30 and scores.mean()>=24 and
                             all(summary[f'ge20_len{length}_drop_ci'][0]>0 for length in (4,8)))
    (REPORT/'gate.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main()
