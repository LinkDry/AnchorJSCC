"""One clean AWGN draw per video/seed; all erasures replay the same received symbols."""
import sys

import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as ms_ssim
from torchvision.utils import save_image

from anchorjscc.channel import transmit
from anchorjscc.compensated import RX, allocation, parse
from anchorjscc.lowband import LowBand, grid
from anchorjscc.methods import _equalize, freeze_received, trace_for
from anchorjscc.video import MP4Sequences
from experiments.eval_round6 import SEEDS, load, probes
from experiments.eval_round7 import restore
from experiments.eval_round9 import restore9
from experiments.gate_round5 import chunk_apply, digest
from experiments.train_round10 import MANIFEST, OUT, PARENT, RATES, REPORT, ROOT, STEPS, build
from experiments.train_round5 import psnr, verify_data

FRAME = 'Framewise-Freeze'
FIXED = 'LF4-Fixed'
METHODS = (FRAME, RX, 'SoftTrust', 'GateTrust', *RATES, FIXED)
GE = {f'ge{rate}_len{length}': (rate / 100, length) for rate in (10, 20) for length in (4, 8)}
CASES = ('clean', 'probe4', 'probe8', *GE)


def restore10(name):
    if name == FRAME:
        return load(0), ROOT / 'checkpoints/round6/model0.pt'
    if name == RX:
        return restore(RX), ROOT / 'checkpoints/round7/Rx-Multiscale.pt'
    if name in ('SoftTrust', 'GateTrust'):
        return restore9(name), ROOT / f'checkpoints/round9/{name}.pt'
    key = 'LF4' if name == FIXED else name
    path = OUT / f'{key}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(name=key, parent=digest(PARENT), fraction=RATES[key], step=STEPS, manifest=digest(MANIFEST))
    if any(saved[field] != value for field, value in expected.items()):
        raise ValueError(name)
    model = build(key)
    model.load_state_dict(saved['state'])
    if name == FIXED:
        model.adaptive = False
    return model.cuda().eval(), path


def masks(video, seed, clean):
    for case, trace in probes(clean):
        yield case, trace.erased
    for case, (rate, length) in GE.items():
        trace = trace_for(video, seed, 10, rate, length, 128)
        if not torch.equal(trace.noise, clean.noise):
            raise ValueError('Unpaired noise')
        yield case, trace.erased


def prepare(model, name, received, trace, size):
    if name == FRAME:
        states = model.receive(_equalize(received, trace.fading, trace.erased, 10), size, trace.erased)
        return chunk_apply(lambda part: model.decode(part, size), states).float(), None
    chunks = received.flatten(0, 1).split(8)
    if isinstance(model, LowBand):
        parts = [model.unpack(part, size) for part in chunks]
        return tuple(torch.cat(group).unflatten(0, trace.erased.shape) for group in zip(*parts))
    decoded = torch.cat([model.spatial(part, size) for part in chunks])
    return decoded.unflatten(0, trace.erased.shape), None


def replay(model, name, decoded, anchors, received, mask, size):
    missing = mask[..., None, None, None]
    decoded = decoded.masked_fill(missing, 0)
    if name == FRAME:
        return freeze_received(decoded, mask)
    values = received.masked_fill(mask[..., None, None], 0)
    if anchors is not None:
        return model.rollout(decoded, anchors.masked_fill(missing, 0), values, mask, size)
    previous = torch.full_like(decoded[:, 0], .5)
    outputs = []
    for index, image in enumerate(decoded.unbind(1)):
        header = None if name == RX else parse(values[:, index], size, model.control_stride)
        candidate = model.update(image, previous, header)
        previous = torch.where(missing[:, index], previous, candidate)
        outputs.append(previous)
    return torch.stack(outputs, 1)


def budget(model, name, symbols, size):
    total = symbols.shape[2]
    side = 0 if name in (FRAME, RX) else allocation(size, 2)[2]
    anchors = model.stream_layout(size)[-1] if isinstance(model, LowBand) else 0
    payload = total - side - anchors
    power = (total - 2 * side) / (total - side)
    lengths = dict(control=side, innovation=payload, anchor=anchors)
    row = dict(uses=total, **lengths, pilots_iq=2 * anchors - np.prod(grid(size, anchors)) if anchors else 0)
    for key, part in zip(lengths, symbols.split(list(lengths.values()), 2), strict=True):
        energy = part.square().sum((-2, -1))
        expected = lengths[key] * (2 if key == 'control' else power)
        torch.testing.assert_close(energy, torch.full_like(energy, expected), rtol=2e-5, atol=0)
        row[key + '_energy'] = energy.mean().item()
    energy = symbols.square().sum((-2, -1))
    return dict(row, min_energy=energy.min().item(), max_energy=energy.max().item())


def evaluate(model, name, video, sequence, index, report=REPORT):
    size = video.shape[-2:]
    with torch.autocast('cuda', torch.bfloat16):
        symbols = chunk_apply(model.emit, video) if name in (FRAME, RX) else model.emit(video)
    usage = budget(model, name, symbols, size)
    for base in SEEDS:
        seed = base + 1000 * index
        trace = trace_for(video, seed, 10, 0, 1, 128)
        received = transmit(symbols, size, trace, 128)
        with torch.autocast('cuda', torch.bfloat16):
            decoded, anchors = prepare(model, name, received, trace, size)
        for case, mask in masks(video, seed, trace):
            with torch.autocast('cuda', torch.bfloat16):
                output = replay(model, name, decoded, anchors, received, mask, size)
            values = psnr(output, video)[0].cpu().numpy()
            similarity = torch.cat([ms_ssim(pred, target, data_range=1., reduction='none').reshape(-1)
                                    for pred, target in zip(output[0].split(4), video[0].split(4), strict=True)])
            lost = mask[0].cpu().numpy()
            row = dict(sequence=sequence, seed=seed, method=name, case=case, frames=len(values),
                       width=size[1], height=size[0], **usage, psnr=values.mean(), ms_ssim=similarity.mean().item(),
                       erased_frames=int(lost.sum()), mask='m' + np.packbits(lost).tobytes().hex())
            if case == 'clean':
                reference = values
            elif case.startswith('probe'):
                np.testing.assert_allclose(values[:11], reference[:11], atol=1e-4)
                for offset in range(1, 9):
                    frame = 10 + int(case[-1]) + offset
                    row[f'abs{offset}'] = values[frame]
                    row[f'drop{offset}'] = reference[frame] - values[frame]
            if lost.any():
                row['lost_psnr'] = values[lost].mean()
            if sequence == 'motocross-jump' and base == SEEDS[0] and case == 'probe8':
                top, left = [(extent - 224) // 2 for extent in size]
                for label, content in ((name, output), ('source', video)):
                    crop = content[0, [18, 19, 20, 22, 26], :, top:top+224, left:left+224]
                    save_image(crop, report / f'{label}.png', nrow=5, padding=0)
            yield row


@torch.inference_mode()
def main(names, *, methods=METHODS, restore_model=restore10, report=REPORT):
    verify_data()
    report.mkdir(exist_ok=True, parents=True)
    videos = MP4Sequences(MANIFEST, 'val')
    for name in names:
        if name not in methods:
            raise ValueError(name)
        model, path = restore_model(name)
        rows = []
        for index, (frames, sequence) in enumerate(videos):
            if len(frames) != videos.records[index]['frames']:
                raise ValueError(sequence)
            rows.extend(evaluate(model, name, frames[None].cuda(), sequence, index, report))
            if index % 10 == 9:
                print(name, index + 1, len(rows), flush=True)
        result = pd.DataFrame(rows)
        result['checkpoint'] = digest(path)
        result['manifest'] = digest(MANIFEST)
        result.to_csv(report / f'metrics_{name}.csv', index=False)
        print(name, result.groupby('case').psnr.mean().round(4).to_dict(), flush=True)
        del model


if __name__ == '__main__':
    main(sys.argv[1:] or METHODS)
