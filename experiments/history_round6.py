"""Paired sender-only counterfactual on the locked round-5 checkpoint."""
import json

import pandas as pd
import torch

from anchorjscc.methods import trace_for
from anchorjscc.video import MP4Sequences
from experiments.eval_round5 import models, reconstruct
from experiments.gate_round5 import REPORT, chunk_apply, digest, paired_ci
from experiments.train_round5 import MANIFEST, OUT, ROOT, psnr, verify_data


@torch.inference_mode()
def main():
    verify_data()
    fingerprints = json.loads((REPORT / 'weights.json').read_text())
    for path in (MANIFEST, OUT / 'fit2.pt', OUT / 'pool.pt'):
        if digest(path) != fingerprints[path.name]:
            raise ValueError(path)
    model = next(item for item in models() if item.name == 'Pure-Predictive')
    rows = []
    for index, (frames, sequence) in enumerate(MP4Sequences(MANIFEST, 'val')):
        video = frames[None].cuda()
        size = video.shape[-2:]
        seed = 505 + 1000 * index
        trace = trace_for(video, seed, 10, 0, 1, 48)
        with torch.autocast('cuda', torch.bfloat16):
            latent = chunk_apply(model.backbone.encode_latent, video)
            normal = model.encode_features(latent, size)
            masked = model.encode_features(latent, size, mask_history=True)
        if not torch.equal(normal[:, 0], masked[:, 0]):
            raise RuntimeError(sequence)
        scores = [psnr(reconstruct(model, stream, trace, size)[0], video)[0]
                  for stream in (normal, masked)]
        change = (normal[:, 1:] - masked[:, 1:]).square().sum(-1).mean().item()
        full, zero = [score[1:].mean().item() for score in scores]
        rows.append(dict(sequence=sequence, seed=seed, frames=len(frames), clean=scores[0].mean().item(),
                         normal=full, zero=zero, loss=full-zero, tx_nmse=change))
        print(sequence, full, zero, change, flush=True)
    result = pd.DataFrame(rows)
    folder = ROOT / 'reports/06'
    folder.mkdir(parents=True, exist_ok=True)
    result.to_csv(folder / 'history.csv', index=False)
    print(result.mean(numeric_only=True), paired_ci(result.loss.to_numpy()), (result.loss > 0).sum())


if __name__ == '__main__':
    main()
