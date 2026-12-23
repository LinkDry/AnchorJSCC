"""Frozen and post-fit switch tests on training clips only."""
import pandas as pd
import torch

from anchorjscc.compensated import Compensated, PRED, RX
from anchorjscc.methods import trace_for
from anchorjscc.video import MP4Sequences
from experiments.diagnose_round7 import REPORT, verify_parent
from experiments.eval_round6 import load
from experiments.train_round5 import MANIFEST, psnr


def monitor():
    clips = []
    for index, (video, name) in enumerate(MP4Sequences(MANIFEST, 'train', max_frames=16)):
        if index % 5 == 0:
            top, left = ((dim-256)//2 for dim in video.shape[-2:])
            clips.append((name, video[None, :, :, top:top+256, left:left+256].contiguous().cuda()))
    return clips


@torch.inference_mode()
def screen(model, name):
    rows = []
    variants = {'full':{}, 'no_motion':{'motion':False}, 'source_ref':{'local':False},
                'unit_gain':{'scale':False}, 'no_detail':{'detail':None}}
    if name == 'frozen':
        variants.pop('no_detail')
    for index, (sequence, video) in enumerate(monitor()):
        trace = trace_for(video, 74000+index, 10, 0, 1, 128)
        for label, changes in variants.items():
            original = {field:getattr(model,field) for field in changes}
            for field, value in changes.items():
                setattr(model, field, value)
            with torch.autocast('cuda', torch.bfloat16):
                decoded, _ = model(video, trace)
            rows.append(dict(sequence=sequence, seed=74000+index, variant=label,
                             psnr=psnr(decoded, video).mean().item()))
            for field, value in original.items():
                setattr(model, field, value)
    results = pd.DataFrame(rows)
    results.to_csv(REPORT / f'{name}.csv', index=False)
    print(results.groupby('variant').psnr.mean(), flush=True)


if __name__ == '__main__':
    verify_parent()
    screen(Compensated(load(0).backbone, detail=False).cuda().eval(), 'frozen')
