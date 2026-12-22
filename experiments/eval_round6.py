"""Full-length paired clean and controlled burst rollouts, no state reset."""
import json

import numpy as np
import pandas as pd
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure as ms_ssim
from torchvision.utils import save_image

from anchorjscc.channel import Trace, transmit
from anchorjscc.lowrate import LowRate
from anchorjscc.methods import _equalize, freeze_received, trace_for
from anchorjscc.temporal import NAMES
from anchorjscc.video import MP4Sequences
from experiments.gate_round5 import chunk_apply, digest
from experiments.train_round5 import MANIFEST, psnr, verify_data
from experiments.train_round6 import OUT, REPORT, STEPS, build

SEEDS = (605, 606, 607)


def probes(clean):
    if clean.erased.any() or clean.erased.shape[1] < 27:
        raise ValueError('Expected at least 27 clean frames')
    yield 'clean', clean
    for length in (4, 8):
        mask = torch.zeros_like(clean.erased)
        mask[:, 11:11+length] = True
        yield f'probe{length}', Trace(mask, clean.fading, clean.noise)


def load(index):
    model, parent = build(index)
    saved = torch.load(OUT / f'model{index}.pt', map_location='cpu', weights_only=True)
    if (saved['step'], saved['parent'], saved['manifest'], saved['name']) != (
            STEPS[index], parent, digest(MANIFEST), NAMES[index]):
        raise RuntimeError('Mismatched checkpoint')
    model.load_state_dict(saved['state'])
    if not index:
        model = LowRate(model, NAMES[0])
    return model.cuda().eval()


def render(model, symbols, trace, size):
    received = transmit(symbols, size, trace, 128)
    values = _equalize(received, trace.fading, trace.erased, 10)
    with torch.autocast('cuda', torch.bfloat16):
        states = model.receive(values, size, trace.erased)
        decoded = chunk_apply(lambda group: model.decode(group, size), states).float()
    if model.name == NAMES[0]:
        return freeze_received(decoded, trace.erased)
    return decoded


def snapshot(video, name):
    top, left = ((extent-224)//2 for extent in video.shape[-2:])
    selected = video[0, [18, 19, 20, 22, 26], :, top:top+224, left:left+224]
    save_image(selected, REPORT / f'example_{name}.png', nrow=5, padding=0)


def evaluate(model, video, sequence, index):
    size = video.shape[-2:]
    with torch.autocast('cuda', torch.bfloat16):
        latent = chunk_apply(model.backbone.encode_latent, video)
        symbols = model.encode_features(latent, size)
        if model.predictive:
            masked = model.encode_features(latent, size, mask_history=True)
            if not torch.equal(symbols[:, 0], masked[:, 0]):
                raise ValueError('Changed first frame')
    energy = symbols.square().sum((-2, -1))
    for base in SEEDS:
        seed = base + 1000*index
        clean = trace_for(video, seed, 10, 0, 1, 128)
        for case, trace in probes(clean):
            output = render(model, symbols, trace, size)
            scores = psnr(output, video)[0].cpu().numpy()
            similarity = torch.cat([ms_ssim(prediction, target, data_range=1., reduction='none').reshape(-1)
                                    for prediction, target in zip(output[0].split(4), video[0].split(4),
                                                                  strict=True)]).cpu().numpy()
            if scores.shape != similarity.shape or not np.isfinite(scores + similarity).all():
                raise ValueError(sequence)
            row = dict(sequence=sequence, seed=seed, method=model.name, case=case, frames=len(scores),
                       width=size[1], height=size[0], uses=symbols.shape[2], min_energy=energy.min().item(),
                       max_energy=energy.max().item(), psnr=scores.mean(), ms_ssim=similarity.mean())
            if case == 'clean':
                reference = scores
                if model.predictive:
                    zero = psnr(render(model, masked, trace, size), video)[0].cpu().numpy()
                    row['history_loss'] = (scores-zero)[1:].mean()
            else:
                end = 11 + int(case[-1])
                np.testing.assert_allclose(scores[:11], reference[:11], atol=1e-4)
                row['lost_psnr'] = scores[11:end].mean()
                for offset in range(1, 9):
                    frame = end + offset - 1
                    row[f'abs{offset}'] = scores[frame]
                    row[f'drop{offset}'] = reference[frame] - scores[frame]
                if case == 'probe8' and sequence == 'motocross-jump' and base == SEEDS[0]:
                    snapshot(output, NAMES.index(model.name))
                    if model.name == NAMES[0]:
                        snapshot(video, 'source')
            yield row


@torch.inference_mode()
def main():
    verify_data()
    models = [load(index) for index in range(3)]
    weights = [MANIFEST] + [OUT / f'model{index}.pt' for index in range(3)]
    (REPORT / 'weights.json').write_text(json.dumps({path.name: digest(path) for path in weights}, indent=2)+'\n')
    videos = MP4Sequences(MANIFEST, 'val')
    results = []
    for index, (frames, sequence) in enumerate(videos):
        if len(frames) != videos.records[index]['frames']:
            raise ValueError(sequence)
        video = frames[None].cuda()
        for model in models:
            results.extend(evaluate(model, video, sequence, index))
        pd.DataFrame(results).to_csv(REPORT / 'metrics.csv', index=False)
        print(index, sequence, len(results), flush=True)


if __name__ == '__main__':
    main()
