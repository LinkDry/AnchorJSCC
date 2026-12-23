"""Spatial payload-energy diagnostics for Round-9 variants."""
import pandas as pd
import torch
import torch.nn.functional as F

from anchorjscc.compensated import allocation, estimate
from anchorjscc.temporal import slots
from anchorjscc.video import MP4Sequences
from experiments.eval_round9 import NAMES, restore9
from experiments.train_round5 import MANIFEST, ROOT, verify_data

REPORT = ROOT / 'reports/09'


@torch.inference_mode()
def inspect(model, frames, sequence):
    previous = torch.full_like(frames[0:1].cuda(), .5)
    rows = []
    for frame_index, frame in enumerate(frames.cuda()):
        frame = frame[None]
        flow = estimate(frame, previous, 2)
        magnitude = flow.square().sum(-1).sqrt()
        symbols = model.emit(torch.cat((previous[:, None], frame[:, None]), 1))[:, -1]
        side = allocation(frames.shape[-2:], 2)[2]
        payload = symbols[:, side:].float()
        rows_count, cols_count = model.backbone.latent_shape(frames.shape[-2:])
        capacity = rows_count * cols_count * 6
        selected = slots(symbols.shape[1] - side, capacity, symbols.device)
        token_index = torch.div(selected, 6, rounding_mode='floor')
        slot_energy = payload.square().sum(-1)
        token_energy = slot_energy.new_zeros(1, capacity)
        token_count = slot_energy.new_zeros(1, capacity)
        token_energy.scatter_add_(1, token_index[None], slot_energy)
        token_count.scatter_add_(1, token_index[None], torch.ones_like(slot_energy))
        keep_tokens = token_count > 0
        token_energy = (token_energy / token_count.clamp_min(1)).masked_select(keep_tokens).reshape(1, -1)
        token_index = token_index.unique(sorted=True)
        motion_token = F.interpolate(magnitude[:, None], size=(rows_count, cols_count), mode='area').flatten(1)
        motion_token = motion_token.index_select(1, token_index)
        high = motion_token >= motion_token.quantile(.75, dim=1, keepdim=True)
        low = ~high
        rows.append(dict(sequence=sequence, frame=frame_index, variant=model.label,
                         high_energy=token_energy[high].mean().item(), low_energy=token_energy[low].mean().item(),
                         ratio=(token_energy[high].mean() / token_energy[low].mean()).item(),
                         high_motion=motion_token[high].mean().item(), low_motion=motion_token[low].mean().item()))
        previous = frame
    return pd.DataFrame(rows)


@torch.inference_mode()
def main():
    verify_data()
    REPORT.mkdir(exist_ok=True, parents=True)
    tables = []
    for name in NAMES:
        model = restore9(name)
        for frames, sequence in MP4Sequences(MANIFEST, 'val'):
            tables.append(inspect(model, frames, sequence))
        print(name, flush=True)
    data = pd.concat(tables, ignore_index=True)
    data.to_csv(REPORT / 'power.csv', index=False)
    print(data.groupby('variant')[['high_energy', 'low_energy', 'ratio', 'high_motion', 'low_motion']].mean())


if __name__ == '__main__':
    main()