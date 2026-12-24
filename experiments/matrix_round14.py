"""Matched packet evaluation. Only the ACK comparator can commit by past success."""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from anchorjscc.channel import draw_trace, transmit, uses
from anchorjscc.compensated import allocation, control, estimate, parse
from anchorjscc.methods import _equalize, freeze_received
from experiments.eval_round13 import FRAME, RX, chunk_apply, ms_ssim, prepare, replay
from experiments.time_round14 import (REPORT, FULL, SOFT, SEEDS, frozen, budget, cases,
    metrics, psnr, verify_data)
from experiments.x265_round14 import CACHE, capacity, videos

ACK, REFRESH, DIGITAL = 'Oracle-ACK', 'Periodic16', 'x265-IDR'
MAIN = (FRAME, RX, SOFT, FULL, REFRESH, ACK, DIGITAL)
PRIMARY = ('clean','probe4','probe8','ge10_len4','ge10_len8','ge20_len4','ge20_len8')
CROSS = ('clean','probe8','ge20_len8')


def predictive_step(model, frame, previous, intra=False):
    size = frame.shape[-2:]
    rows, cols, side, _ = allocation(size, 2)
    flow = frame.new_zeros(len(frame), rows, cols, 2) if intra else estimate(frame, previous, 2)
    residual = frame-.5 - .68*(model.reference(previous, flow)-.5)
    rms = residual.square().mean((1,2,3)).sqrt().clamp_min(.01)
    scale = (32*torch.log2(.19/rms)).round().clamp(0,63)
    header = control(flow, scale, model.control_amplitude)
    gain = 2**(scale[:,None,None,None]/32)
    payload = model.payload(.5+residual*gain, side)
    packet = torch.cat((header, payload), 1)
    local = model.update(model.spatial(packet, size), previous, parse(header, size, 2))
    return packet, local


def ack_emit(model, video, lost):
    previous = torch.full_like(video[:,0], .5)
    packets = []
    for index, frame in enumerate(video.unbind(1)):
        packet, local = predictive_step(model, frame, previous, index == 0)
        packets.append(packet)
        previous = torch.where(lost[:,index,None,None,None], previous, local)
    return torch.stack(packets, 1)


def periodic_receive(model, decoded, values, mask, size):
    previous = torch.full_like(decoded[:,0], .5)
    output = []
    for index, image in enumerate(decoded.unbind(1)):
        history = previous if index % 16 else torch.full_like(previous, .5)
        update = model.update(image, history, parse(values[:,index], size, 2))
        previous = torch.where(mask[:,index,None,None,None], previous, update)
        output.append(previous)
    return torch.stack(output, 1)


def score(video, result, mask, perceptual, case):
    lost = mask[0].cpu().numpy()
    scores = psnr(result, video)[0].cpu().numpy()
    chunk = 2 if video.size(-2) > 600 else 4
    similarity, distances = [], []
    for pred, target in zip(result[0].split(chunk), video[0].split(chunk), strict=True):
        similarity.append(ms_ssim(pred, target, data_range=1., reduction='none').reshape(-1))
        distances.append(perceptual(pred, target, normalize=True).flatten())
    similarity = torch.cat(similarity).cpu().numpy()
    distances = torch.cat(distances).cpu().numpy()
    row = metrics(scores, similarity, lost)
    row.update(lpips=distances.mean(), mask='m'+np.packbits(lost).tobytes().hex(),
               missed_keys=int(lost[::16].sum()), frames=len(lost))
    starts = np.flatnonzero(lost[:-1] & ~lost[1:])+1
    for offset in (1,2,4,8):
        valid = [start+offset-1 for start in starts if start+offset<=len(lost) and not lost[start:start+offset].any()]
        if valid:
            row[f'abs{offset}'] = scores[valid].mean()
            row[f'lp{offset}'] = distances[valid].mean()
    if case.startswith('probe'):
        row['sum4'] = scores[starts[0]:starts[0]+4].sum()
    if not np.isfinite([row['psnr'],row['ms_ssim'],row['lpips']]).all():
        raise ValueError('Invalid scores')
    return row


def digital(dataset, sequence, video, snr):
    size = video.shape[-2:]
    with np.load(CACHE / f'{dataset}_{sequence}.npz') as data:
        pixels = torch.from_numpy(data['pixels']).permute(0,3,1,2)[None].cuda().float()/255
        failed = ~torch.from_numpy(data['sent'])[None].cuda()
    if 3*uses(size,128) > capacity(size,snr):
        failed.fill_(True)
    return pixels, failed


def decode(model, name, values, trace, size, snr):
    if name == FRAME:
        states = model.receive(_equalize(values, trace.fading, trace.erased, snr), size, trace.erased)
        return chunk_apply(lambda part: model.decode(part, size), states, 2).float(), None
    if size[0] <= 600:
        return prepare(model, name, values, trace, size)
    parts = values[0].split(2)
    if name == FULL:
        groups = [model.unpack(part, size) for part in parts]
        return tuple(torch.cat(group)[None] for group in zip(*groups))
    return torch.cat([model.spatial(part, size) for part in parts])[None], None


def matrix(dataset, name):
    yield 'awgn', 10, PRIMARY, SEEDS if dataset != 'HD' else SEEDS[:1]
    if dataset == 'HD' or name in (REFRESH,ACK):
        return
    for snr in (5,15):
        yield 'awgn', snr, CROSS, SEEDS[:1]
    if name in (RX, SOFT, FULL):
        yield 'rayleigh', 10, ('ge20_len8',), SEEDS[:1]


def evaluate(model, name, video, dataset, sequence, index, perceptual):
    size = video.shape[-2:]
    with torch.autocast('cuda', torch.bfloat16):
        if name in (FRAME,RX):
            packet = chunk_apply(model.emit, video, 2 if dataset=='HD' else 4)
        elif name == REFRESH:
            packet = chunk_apply(model.emit, video, 16)
        elif name not in (ACK, DIGITAL):
            packet = model.emit(video)
    if name not in (ACK, DIGITAL):
        budget(model, name, packet, size)
    for kind, snr, labels, bases in matrix(dataset, name):
        for base in bases:
            seed = base+1000*index
            trace = draw_trace(1, video.size(1), size, seed=seed, snr_db=snr, kind=kind,
                               cbr_divisor=128, device=video.device)
            if name == DIGITAL:
                frames, failed = digital(dataset, sequence, video, snr)
            for case, mask in cases(video, seed, labels):
                with torch.autocast('cuda', torch.bfloat16):
                    if name == DIGITAL:
                        result = freeze_received(frames, mask | failed)
                    else:
                        if name == ACK:
                            packet = ack_emit(model, video, mask)
                            budget(model, name, packet, size)
                        if case == labels[0] or name == ACK:
                            values = transmit(packet, size, trace, 128)
                            if kind == 'rayleigh':
                                values = _equalize(values, trace.fading, trace.erased, snr)
                            decoded, anchors = decode(model, name, values, trace, size, snr)
                        if name == REFRESH:
                            result = periodic_receive(model, decoded, values, mask, size)
                        else:
                            result = replay(model, name, decoded, anchors, values, mask, size)
                row = score(video, result, mask, perceptual, case)
                yield dict(dataset=dataset, method=name, sequence=sequence, seed=seed, kind=kind,
                           snr=snr, case=case, uses=uses(size,128), **row)
                del result
                if name == ACK:
                    del decoded, values
            if name == DIGITAL:
                del frames
            elif name != ACK:
                del decoded, anchors, values


@torch.inference_mode()
def run(root, groups):
    import lpips
    torch.set_num_threads(4)
    verify_data()
    models = {key: frozen(key) for key in (FRAME, RX, SOFT, FULL)}
    perceptual = lpips.LPIPS(net='alex').cuda().eval()
    started = perf_counter()
    for dataset in groups:
        for index, (frames, sequence) in enumerate(videos(root, dataset)):
            video = frames[None].cuda()
            for name in MAIN:
                dest = CACHE / f'matrix_{dataset}_{sequence}_{name}.csv'
                if dest.exists():
                    continue
                model = models.get(name, models[SOFT])
                rows = list(evaluate(model,name,video,dataset,sequence,index,perceptual))
                pd.DataFrame(rows).to_csv(dest,index=False)
                print(dataset, sequence, name, len(rows), round(perf_counter()-started), flush=True)
            del video
    pd.concat(pd.read_csv(path) for path in sorted(CACHE.glob('matrix_*.csv'))).to_csv(
        REPORT/'matrix.csv',index=False,float_format='%.8f')


if __name__ == '__main__':
    run(Path(sys.argv[1]), sys.argv[2:] or ('DAVIS','UVG','HD'))
