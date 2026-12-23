"""Round-9 diagnostics for sparse-control alignment and power normalization."""
import math

import pandas as pd
import torch

from anchorjscc.channel import transmit, uses
from anchorjscc.compensated import allocation, control, estimate, warp
from anchorjscc.temporal import slots
from anchorjscc.video import MP4Sequences
from experiments.eval_round8 import restore8
from experiments.eval_round6 import SEEDS
from experiments.train_round5 import MANIFEST, ROOT, verify_data

REPORT = ROOT / 'reports/09'


def inspect_video(model, frames, sequence):
    video = frames[None].cuda()
    size = frames.shape[-2:]
    count = uses(size, 128)
    rows, cols, side, _ = allocation(size, 2)
    previous = torch.full_like(video[:, 0], .5)
    rows_out = []
    symbols = []
    for index, frame in enumerate(video.unbind(1)):
        flow = frame.new_zeros(len(frame), rows, cols, 2)
        if index:
            flow = estimate(frame, previous, 2)
        aligned = warp(previous, flow)
        residual = frame - .5 - .68 * (aligned - .5)
        rms = residual.square().mean((1, 2, 3)).sqrt().clamp_min(.01)
        scale = (32 * torch.log2(.19 / rms)).round().clamp(0, 63)
        gain = 2 ** (scale[:, None, None, None] / 32)
        image = .5 + residual * gain
        raw = model.backbone.encode_latent(image[:, None])[..., :12].reshape(len(frame), -1, 2)
        kept = slots(count - side, raw.shape[1], frame.device)
        selected = raw.index_select(1, kept)
        payload = model.payload(image, side)
        token_raw = selected.square().sum(-1).mean(-1)
        token_post = payload.square().sum(-1).mean(-1)
        flow_mag = flow.square().sum(-1).sqrt().mean()
        align_error = (frame - aligned).abs().mean()
        residual_rms = residual.square().mean().sqrt()
        rows_out.append(dict(sequence=sequence, frame=index, flow=flow_mag.item(),
                             align_mae=align_error.item(), residual_rms=residual_rms.item(),
                             raw_token_energy=token_raw.item(), post_token_energy=token_post.item(),
                             raw_cv=(selected.square().sum(-1).mean(0).std() /
                                     selected.square().sum(-1).mean(0).mean().clamp_min(1e-8)).item()))
        symbols.append(torch.cat((control(flow, scale), payload), 1))
        with torch.no_grad():
            previous = model.update(model.spatial(symbols[-1], size), previous,
                                    (flow, gain))
    return pd.DataFrame(rows_out), torch.stack(symbols, 1), size, side


@torch.inference_mode()
def main():
    verify_data()
    REPORT.mkdir(exist_ok=True, parents=True)
    model = restore8('SparseControl')
    diagnostics = []
    control_rows = []
    for index, (frames, sequence) in enumerate(MP4Sequences(MANIFEST, 'val')):
        table, symbols, size, side = inspect_video(model, frames, sequence)
        diagnostics.append(table)
        for base in SEEDS:
            trace = __import__('anchorjscc.methods', fromlist=['trace_for']).trace_for(
                frames[None].cuda(), base + 1000 * index, 10, 0, 1, 128)
            received = transmit(symbols, size, trace, 128)
            changed = ((received[:, :, :side] > 0) != (symbols[:, :, :side] > 0))
            control_rows.append(dict(sequence=sequence, seed=base + 1000 * index,
                                     bits=int(changed.numel()), errors=int(changed.sum().item()),
                                     ber=float(changed.float().mean().item()), side=side,
                                     uses=symbols.shape[2]))
        print(index, sequence, flush=True)
    diagnosis = pd.concat(diagnostics, ignore_index=True)
    control = pd.DataFrame(control_rows)
    diagnosis.to_csv(REPORT / 'diagnosis.csv', index=False)
    control.to_csv(REPORT / 'control.csv', index=False)
    by_video = diagnosis.groupby('sequence')[['flow', 'align_mae', 'residual_rms',
                                               'raw_token_energy', 'post_token_energy', 'raw_cv']].mean()
    old = pd.read_csv(ROOT / 'reports/07/clean.csv', index_col=0)['Rx-Multiscale']
    clean = pd.read_csv(ROOT / 'reports/08/clean.csv', index_col=0)['SparseControl']
    by_video['gain_vs_rx'] = clean - old
    by_video.sort_values('gain_vs_rx').to_csv(REPORT / 'video_diagnosis.csv')
    print(by_video.sort_values('gain_vs_rx').head(8).to_string())
    print('control BER', control.errors.sum() / control.bits.sum())
    print('raw/post energy means', diagnosis.raw_token_energy.mean(), diagnosis.post_token_energy.mean())


if __name__ == '__main__':
    main()