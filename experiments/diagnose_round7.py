"""Replay round 6; motion is measured offline, never provided to a codec."""
import json

import cv2
import numpy as np
import pandas as pd
import torch

from anchorjscc.channel import normalize, uses
from anchorjscc.methods import _map_conv
from anchorjscc.temporal import NAMES, slots
from anchorjscc.video import MP4Sequences
from experiments.eval_round6 import load
from experiments.gate_round5 import chunk_apply, digest
from experiments.train_round5 import MANIFEST, ROOT, verify_data
from experiments.train_round6 import OUT, REPORT as OLD

REPORT = ROOT / 'reports/07'


def verify_parent():
    verify_data()
    hashes = json.loads((OLD / 'weights.json').read_text())
    for path in [MANIFEST, *(OUT / f'model{index}.pt' for index in range(3))]:
        if digest(path) != hashes[path.name]:
            raise ValueError(path)


def motion(frames):
    previous = None
    for frame in frames:
        image = frame.permute(1, 2, 0).mul(255).round().byte().numpy()
        gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None, fx=.5, fy=.5,
                          interpolation=cv2.INTER_AREA)
        if previous is not None:
            flow = cv2.calcOpticalFlowFarneback(previous, gray, None, .5, 4, 19, 3, 5, 1.2, 0)
            yield 2*np.linalg.norm(flow, axis=-1).mean(), cv2.absdiff(previous, gray).mean()/255
        previous = gray


@torch.inference_mode()
def main():
    verify_parent()
    REPORT.mkdir(exist_ok=True, parents=True)
    model = load(2)
    raw = pd.read_csv(OLD / 'metrics.csv')
    clean = raw[raw['case']=='clean'].groupby(['sequence','method']).psnr.mean().unstack()
    gains = clean[NAMES[2]]-clean[NAMES[0]]
    rows = []
    for frames, name in MP4Sequences(MANIFEST, 'val'):
        with torch.autocast('cuda', torch.bfloat16):
            latent = chunk_apply(model.backbone.encode_latent, frames.cuda()[None])
            compact = latent[..., :12].float()
            current = normalize(compact.reshape(1, len(frames), -1, 2)).reshape_as(compact)
            previous = torch.cat((torch.zeros_like(current[:, :1]), current[:, :-1]), 1)
            residual = current - .72 * previous
            gain = _map_conv(torch.cat((residual, previous), -1), model.modulator).float()
            stream = (residual * (1 + .75*gain.tanh())).reshape(1, len(frames), -1, 2)
            count = uses(frames.shape[-2:], 128)
            selected = stream.index_select(2, slots(count, stream.shape[2], stream.device))
            torch.testing.assert_close(normalize(selected), model.encode_features(latent, frames.shape[-2:]))
        norms = residual.flatten(2).norm(dim=2)[0].tolist()
        scales = selected.flatten(2).norm(dim=2)[0].div(count**.5).tolist()
        for index, (flow, mad) in enumerate(motion(frames), 1):
            rows.append(dict(sequence=name, frame=index+1, flow=flow, mad=mad,
                             norm=norms[index], scale=scales[index]))
    detail = pd.DataFrame(rows)
    detail.to_csv(REPORT / 'transitions.csv', index=False)
    table = detail.groupby('sequence').agg(flow=('flow','mean'), mad=('mad','mean'),
        norm_min=('norm','min'), norm_max=('norm','max'), scale_min=('scale','min'),
        scale_max=('scale','max'), norm_cv=('norm',lambda values: values.std()/values.mean()),
        scale_cv=('scale',lambda values: values.std()/values.mean()))
    table['gain'] = gains
    table['group'] = 'other'
    table.loc[gains[gains>0].index,'group'] = 'win'
    table.loc[gains.nsmallest(6).index,'group'] = 'bottom'
    table.sort_values('gain').to_csv(REPORT / 'diagnosis.csv')
    print(table.groupby('group').mean().T, table.groupby('group').size())
    print(table.drop(columns='group').rank().corr().gain)


if __name__ == '__main__':
    main()
