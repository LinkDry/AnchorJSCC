"""Replay matched DAVIS videos with clean, probe4 and probe8 noise pairing."""
import json

import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as ms_ssim
from torchvision.utils import save_image

from anchorjscc.channel import transmit
from anchorjscc.compensated import Compensated, PRED, RX, allocation
from anchorjscc.methods import trace_for
from anchorjscc.video import MP4Sequences
from experiments.diagnose_round7 import REPORT, verify_parent
from experiments.eval_round6 import SEEDS, load, probes
from experiments.gate_round5 import chunk_apply, digest
from experiments.train_round5 import MANIFEST, psnr
from experiments.train_round6 import REPORT as PRIOR
from experiments.train_round7 import OLD, OUT, STEPS


def restore(name):
    model = Compensated(load(0).backbone, name)
    saved = torch.load(OUT / f'{name}.pt', map_location='cpu', weights_only=True)
    if (saved['step'], saved['parent'], saved['name']) != (STEPS, digest(OLD / 'model0.pt'), name):
        raise ValueError('Checkpoint mismatch')
    model.load_state_dict(saved['state'])
    return model.cuda().eval()


def run(model, video, index, sequence):
    size = video.shape[-2:]
    side = allocation(size)[2] if model.name == PRED else 0
    with torch.autocast('cuda', torch.bfloat16):
        symbols = model.emit(video) if side else chunk_apply(model.emit, video)
    energy = symbols.square().sum((-2, -1))
    for base in SEEDS:
        seed = base + 1000*index
        clean = trace_for(video, seed, 10, 0, 1, 128)
        for case, trace in probes(clean):
            received = transmit(symbols, size, trace, 128)
            with torch.autocast('cuda', torch.bfloat16):
                output = model.receive(received, trace.erased, size)
            quality = psnr(output, video)[0].cpu().numpy()
            similarity = torch.cat([ms_ssim(pred, target, data_range=1., reduction='none').reshape(-1)
                for pred, target in zip(output[0].split(4), video[0].split(4), strict=True)]).cpu().numpy()
            if quality.shape != similarity.shape or not np.isfinite(quality+similarity).all():
                raise ValueError(sequence)
            changed = (received[:, :, :side] > 0) != (symbols[:, :, :side] > 0)
            row = dict(sequence=sequence, seed=seed, method=model.name, case=case, frames=len(quality),
                       width=size[1], height=size[0], uses=symbols.shape[2], min_energy=energy.min().item(),
                       max_energy=energy.max().item(), psnr=quality.mean(), ms_ssim=similarity.mean(),
                       side=side, bit_errors=changed[~trace.erased].sum().item())
            if case == 'clean':
                reference = quality
            else:
                end = 11+int(case[-1])
                np.testing.assert_allclose(quality[:11], reference[:11], atol=1e-4)
                row['lost_psnr'] = quality[11:end].mean()
                for offset in range(1, 9):
                    frame = end + offset-1
                    row[f'abs{offset}'] = quality[frame]
                    row[f'drop{offset}'] = reference[frame]-quality[frame]
            if sequence == 'motocross-jump' and base == SEEDS[0] and case in ('clean', 'probe8'):
                top, left = [(extent-224)//2 for extent in size]
                for label, content in [(model.name+'_'+case, output), ('source', video)]:
                    crop = content[0, [18,19,20,22,26], :, top:top+224, left:left+224]
                    save_image(crop, REPORT / f'{label}.png', nrow=5, padding=0)
            yield row


@torch.inference_mode()
def main():
    verify_parent()
    models = [restore(name) for name in (PRED, RX)]
    files = [MANIFEST, PRIOR/'metrics.csv', OLD/'model0.pt', *(OUT/f'{model.name}.pt' for model in models)]
    fingerprints = {path.name:digest(path) for path in files}
    (REPORT / 'weights.json').write_text(json.dumps(fingerprints, indent=2)+'\n')
    videos = MP4Sequences(MANIFEST, 'val')
    results = []
    for index, (frames, sequence) in enumerate(videos):
        if len(frames) != videos.records[index]['frames']:
            raise ValueError(sequence)
        video = frames[None].cuda()
        for model in models:
            results.extend(run(model, video, index, sequence))
        pd.DataFrame(results).to_csv(REPORT/'metrics.csv', index=False)
        print(index, sequence, len(results), flush=True)


if __name__ == '__main__':
    main()
