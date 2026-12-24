"""Matched frame-block Rayleigh transfer, control intervention and adaptation."""
import hashlib
import math
import sys
from pathlib import Path

import pandas as pd
import torch

from experiments.matrix_round14 import (RX, SOFT, FULL, CROSS, SEEDS, budget, cases,
    chunk_apply, draw_trace, frozen, metrics, ms_ssim, prepare, psnr, replay, transmit,
    videos, verify_data, allocation, _equalize)
from experiments.train_round5 import Pool, ROOT

REPORT = ROOT / 'reports/15'
OUT = ROOT / 'checkpoints/round15'
CACHE = ROOT / 'outputs/round15'
NAMES = (RX, SOFT, FULL)
STEPS = 1000


def channel(video, seed, rate=0.):
    return draw_trace(*video.shape[:2], video.shape[-2:], seed=seed, rate=rate, length=8,
                      snr_db=10, kind='rayleigh', cbr_divisor=128, device=video.device)


def link(packet, size, trace):
    noisy = transmit(packet, size, trace, 128)
    return _equalize(noisy, trace.fading, trace.erased, 10)


def adapt():
    pool = Pool(8, 1500)
    logs = []
    for name in NAMES:
        torch.manual_seed(1500)
        pool.rng.seed(1500)
        model = frozen(name).train()
        path = OUT / f'{name}.pt'
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01)
        rows = []
        for step in range(1, STEPS+1):
            video = pool.sample(1)
            trace = channel(video, 150000+step, .2 if step % 2 else 0.)
            fingerprint = hashlib.sha256()
            for tensor in (video, trace.fading, trace.noise, trace.erased):
                fingerprint.update(tensor.cpu().numpy().tobytes())
            lr = 2e-5*min(step/40, 1)*(.55+.45*math.cos(math.pi*step/STEPS))
            optimizer.param_groups[0]['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16):
                packet = model.emit(video)
                values = link(packet, video.shape[-2:], trace)
                result = model.receive(values, trace.erased, video.shape[-2:])
            loss = (result.float()-video).square().mean()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            rows.append(dict(method=name, step=step, lr=lr, mse=loss.item(), norm=norm.item(),
                             erased=int(trace.erased.sum()), paired=fingerprint.hexdigest()))
            if step % 100 == 0:
                print(name, step, loss.item(), flush=True)
                pd.DataFrame(rows).to_csv(CACHE/f'train_{name}.csv', index=False)
        logs.extend(rows)
        torch.save(model.state_dict(), path)
    logs = pd.DataFrame(logs)
    assert logs.groupby('step').paired.nunique().eq(1).all()
    logs.to_csv(REPORT/'training.csv', index=False)


def intervene(packet, values, side):
    errors = ((packet[:, :, :side] > 0) != (values[:, :, :side] > 0)).flatten(2)
    ideal = values.clone()
    ideal[:, :, :side] = packet[:, :, :side]
    return ideal, errors[..., :-6], errors[..., -6:]


def measure(video, result, mask):
    scores = psnr(result, video)[0].cpu().numpy()
    sim = torch.cat([ms_ssim(output, target, data_range=1., reduction='none').reshape(-1)
                     for output, target in zip(result[0].float().split(4), video[0].split(4))])
    return metrics(scores, sim.cpu().numpy(), mask[0].cpu().numpy())


@torch.inference_mode()
def evaluate(root, adapted):
    stage = 'adapted' if adapted else 'frozen'
    models = {name: frozen(name) for name in NAMES}
    if adapted:
        for name, model in models.items():
            model.load_state_dict(torch.load(OUT/f'{name}.pt', weights_only=True, map_location='cpu'))
    results, rates = [], []
    for dataset in ('DAVIS', 'UVG'):
        for index, (frames, sequence) in enumerate(videos(root, dataset)):
            video = frames[None].cuda()
            seed = SEEDS[0]+1000*index
            trace = channel(video, seed)
            size = video.shape[-2:]
            masks = dict(cases(video, seed, CROSS))
            for name, model in models.items():
                key = dict(dataset=dataset, sequence=sequence, seed=seed, method=name, stage=stage)
                with torch.autocast('cuda', torch.bfloat16):
                    packet = chunk_apply(model.emit, video, 4) if name == RX else model.emit(video)
                budget(model, name, packet, size)
                values = link(packet, size, trace)
                if name != RX:
                    ideal, flow, scale = intervene(packet, values, allocation(size, 2)[2])
                    rates.append(pd.DataFrame(dict(**key, frame=range(len(frames)),
                        power=trace.fading.abs().square().flatten().cpu().numpy(),
                        ge_lost=masks['ge20_len8'][0].cpu().numpy(), motion_bits=flow.size(-1),
                        motion_errors=flow[0].sum(-1).cpu().numpy(), scale_bits=6,
                        scale_errors=scale[0].sum(-1).cpu().numpy())))
                with torch.autocast('cuda', torch.bfloat16):
                    decoded, anchors = prepare(model, name, values, trace, size)
                for case, mask in masks.items():
                    for oracle in ([False, True] if not adapted and name != RX else [False]):
                        with torch.autocast('cuda', torch.bfloat16):
                            result = replay(model, name, decoded, anchors, ideal if oracle else values, mask, size)
                        results.append(dict(**key, case=case, oracle=oracle, **measure(video, result, mask)))
                del decoded, anchors, result
            print(stage, sequence, len(results), flush=True)
            pd.DataFrame(results).to_csv(REPORT/f'{stage}.csv', index=False)
            pd.concat(rates).to_csv(REPORT/f'ber_{stage}.csv', index=False)


if __name__ == '__main__':
    torch.set_num_threads(4)
    verify_data()
    for directory in (REPORT, CACHE, OUT):
        directory.mkdir(exist_ok=True, parents=True)
    for action in sys.argv[2:] or ['frozen', 'train', 'adapted']:
        if action == 'train':
            adapt()
        elif action in ('frozen', 'adapted'):
            evaluate(Path(sys.argv[1]), action == 'adapted')
        else:
            raise ValueError(action)
