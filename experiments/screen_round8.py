"""Frozen round-7 checkpoint screening for round-8 budget variants."""
import pandas as pd
import torch

from anchorjscc.compensated import Compensated, ImplicitPredictive, PRED
from anchorjscc.methods import trace_for
from anchorjscc.video import MP4Sequences
from experiments.eval_round7 import restore
from experiments.train_round5 import MANIFEST, ROOT, psnr, verify_data

REPORT = ROOT / 'reports/08'


def clips():
    result = []
    for index, (video, name) in enumerate(MP4Sequences(MANIFEST, 'train', max_frames=8)):
        if index % 5 == 0:
            top, left = ((extent-256)//2 for extent in video.shape[-2:])
            result.append((name, video[None, :, :, top:top+256, left:left+256].cuda()))
    return result


@torch.inference_mode()
def main():
    verify_data()
    REPORT.mkdir(exist_ok=True, parents=True)
    source = restore(PRED)
    variants = {
        'SparseControl': Compensated(source.backbone, PRED, control_stride=2),
        'SparseControlNoScale': Compensated(source.backbone, PRED, control_stride=2, scale=False),
        'ImplicitPredictive': ImplicitPredictive(source.backbone),
        'ImplicitNoDetail': ImplicitPredictive(source.backbone, detail=False),
    }
    for model in variants.values():
        model.load_state_dict(source.state_dict(), strict=False)
        model.cuda().eval()
    rows = []
    for index, (name, video) in enumerate(clips()):
        trace = trace_for(video, 88000+index, 10, 0, 1, 128)
        for label, model in variants.items():
            with torch.autocast('cuda', torch.bfloat16):
                output, symbols = model(video, trace)
            rows.append(dict(sequence=name, variant=label, psnr=psnr(output, video).mean().item(),
                             uses=symbols.shape[2], energy=symbols.square().sum((-2, -1)).mean().item()))
    result = pd.DataFrame(rows)
    result.to_csv(REPORT/'screen.csv', index=False)
    print(result.groupby('variant')[['psnr','uses','energy']].mean())


if __name__ == '__main__':
    main()
