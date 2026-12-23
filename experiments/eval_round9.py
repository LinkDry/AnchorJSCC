"""Full paired DAVIS evaluation for Round-9 sparse-control variants."""
import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as ms_ssim
from torchvision.utils import save_image

from anchorjscc.channel import transmit
from anchorjscc.compensated import Compensated, PRED, allocation
from anchorjscc.video import MP4Sequences
from experiments.eval_round6 import SEEDS, probes
from experiments.eval_round8 import restore8
from experiments.gate_round5 import paired_ci
from experiments.train_round5 import MANIFEST, ROOT, psnr, verify_data
from experiments.train_round9 import OUT, STEPS

REPORT = ROOT / 'reports/09'
NAMES = ('SparseGate', 'SoftTrust', 'GateTrust')


def restore9(name):
    parent = restore8('SparseControl')
    kwargs = dict(control_stride=2, energy_gate=name in ('SparseGate', 'GateTrust'),
                  soft_trust=name in ('SoftTrust', 'GateTrust'), control_energy=2.)
    model = Compensated(parent.backbone, PRED, **kwargs)
    saved = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=True)
    if (saved['name'], saved['step']) != (name, STEPS if name == 'GateTrust' else 3000):
        raise ValueError('Checkpoint mismatch')
    model.load_state_dict(saved['state'])
    model.label = name
    return model.cuda().eval()


def run(model, video, index, sequence):
    size = video.shape[-2:]
    side = allocation(size, 2)[2]
    with torch.autocast('cuda', torch.bfloat16):
        symbols = model.emit(video)
    energy = symbols.square().sum((-2, -1))
    for base in SEEDS:
        clean = __import__('anchorjscc.methods', fromlist=['trace_for']).trace_for(
            video, base + 1000 * index, 10, 0, 1, 128)
        for case, trace in probes(clean):
            received = transmit(symbols, size, trace, 128)
            with torch.autocast('cuda', torch.bfloat16):
                output = model.receive(received, trace.erased, size)
            values = psnr(output, video)[0].cpu().numpy()
            similarity = torch.cat([ms_ssim(pred, target, data_range=1., reduction='none').reshape(-1)
                                    for pred, target in zip(output[0].split(4), video[0].split(4), strict=True)]).cpu().numpy()
            changed = ((received[:, :, :side] > 0) != (symbols[:, :, :side] > 0))
            valid = ~trace.erased
            row = dict(sequence=sequence, seed=base + 1000 * index, method=model.label, case=case,
                       frames=len(values), width=size[1], height=size[0], uses=symbols.shape[2],
                       min_energy=energy.min().item(), max_energy=energy.max().item(), psnr=values.mean(),
                       ms_ssim=similarity.mean(), control_bits=int(valid.sum().item() * side * 2),
                       control_errors=int(changed[valid].sum().item()))
            if case == 'clean':
                reference = values
            else:
                end = 11 + int(case[-1])
                row['lost_psnr'] = values[11:end].mean()
                for offset in range(1, 9):
                    frame = end + offset - 1
                    row[f'abs{offset}'] = values[frame]
                    row[f'drop{offset}'] = reference[frame] - values[frame]
            if sequence == 'motocross-jump' and base == SEEDS[0] and case in ('clean', 'probe8'):
                top, left = [(extent - 224) // 2 for extent in size]
                crop = output[0, [18, 19, 20, 22, 26], :, top:top + 224, left:left + 224]
                save_image(crop, REPORT / f'{model.label}_{case}.png', nrow=5, padding=0)
                if model.label == 'GateTrust' and case == 'clean':
                    save_image(video[0, [18, 19, 20, 22, 26], :, top:top + 224, left:left + 224],
                               REPORT / 'source.png', nrow=5, padding=0)
            yield row


@torch.inference_mode()
def main():
    verify_data()
    REPORT.mkdir(exist_ok=True, parents=True)
    models = [restore9(name) for name in NAMES]
    results = []
    for index, (frames, sequence) in enumerate(MP4Sequences(MANIFEST, 'val')):
        video = frames[None].cuda()
        for model in models:
            results.extend(run(model, video, index, sequence))
        pd.DataFrame(results).to_csv(REPORT / 'metrics.csv', index=False)
        print(index, sequence, len(results), flush=True)


if __name__ == '__main__':
    main()