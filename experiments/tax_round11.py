"""Offline counterfactuals. Never feed diagnostic references into ranked codecs."""
import pandas as pd
import torch

from anchorjscc.channel import transmit
from anchorjscc.compensated import parse
from anchorjscc.lowband import LowBand, recover
from anchorjscc.methods import trace_for
from anchorjscc.temporal import slots
from anchorjscc.video import MP4Sequences
from experiments.eval_round10 import SEEDS, budget, prepare, restore10
from experiments.train_round5 import MANIFEST, ROOT, psnr, verify_data

REPORT = ROOT / 'reports/11'


def nested(model, count, capacity, device, size):
    total, side, _, _ = model.stream_layout(size)
    parent = slots(total - side, capacity, device)
    return parent[slots(count, len(parent), device)]


class Intervention(LowBand):
    mode = 'nested'

    def payload_slots(self, count, capacity, device, size):
        if self.mode == 'nested':
            return nested(self, count, capacity, device, size)
        return super().payload_slots(count, capacity, device, size)

    def base(self, aligned, anchor):
        prediction = .5 + .68 * (aligned - .5)
        if self.mode != 'base':
            return prediction
        result = super().base(aligned, anchor)
        if self.recording:
            self.deltas.append(result - prediction)
        return result


def counterfactual(model, video, values, decoded, clean, noisy):
    size = video.shape[-2:]
    matched = previous = torch.full_like(video[:, 0], .5)
    scores = []
    if len(model.deltas) != 2 * video.shape[1]:
        raise ValueError('Expected one encoding and one local update per frame')
    for index, image in enumerate(decoded.unbind(1)):
        header = parse(values[:, index], size, 2)
        flow, gain = header
        aligned = model.reference(matched, flow)
        base = .5 + .68 * (aligned - .5) + model.deltas[2 * index]
        current = base + (image - .5) / gain
        matched = (current + model.detail(current, aligned)).clamp(0, 1)
        direct = model.reconstruct(image, previous, header, noisy[:, index])
        previous = model.reconstruct(image, previous, header, clean[:, index])
        scores.append(psnr(torch.stack((matched, previous, direct)), video[:, index]))
    return torch.stack(scores).mean(0).flatten().tolist()


def measure(model, video, name, index):
    size = video.shape[-2:]
    anchors = model.stream_layout(size)[-1]
    rows = {}
    for mode in ('nested', 'layout', 'base'):
        model.mode = mode
        model.deltas = []
        model.recording = mode == 'base'
        packet = model.emit(video)
        model.recording = False
        budget(model, mode, packet, size)
        for base in SEEDS:
            seed = base + 1000 * index
            row = rows.setdefault(seed, dict(sequence=name, seed=seed, frames=video.shape[1]))
            trace = trace_for(video, seed, 10, 0, 1, 128)
            values = transmit(packet, size, trace, 128)
            decoded, noisy = prepare(model, mode, values, trace, size)
            output = model.rollout(decoded, noisy, values, trace.erased, size)
            row[mode] = psnr(output, video).mean().item()
            if mode == 'base':
                clean = recover(packet[0, :, -anchors:], size)[None]
                row['matched'], row['noiseless'], row['direct'] = counterfactual(
                    model, video, values, decoded, clean, noisy)
            del output, decoded
    return list(rows.values())


@torch.inference_mode()
def main():
    verify_data()
    source, _ = restore10('Soft16')
    model = Intervention(source.backbone, 1/24)
    model.load_state_dict(source.state_dict())
    model.cuda().eval()
    rows = []
    for index, (video, name) in enumerate(MP4Sequences(MANIFEST, 'val')):
        with torch.autocast('cuda', torch.bfloat16):
            rows.extend(measure(model, video[None].cuda(), name, index))
        if index % 5 == 4:
            print(index + 1, pd.DataFrame(rows).mean(numeric_only=True).round(5).to_dict(), flush=True)
    pd.DataFrame(rows).to_csv(REPORT / 'tax_raw.csv', index=False)


if __name__ == '__main__':
    main()
