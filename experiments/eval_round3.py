"""Paired evaluation of the short round-3 real-frame probe."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure

from anchorjscc.methods import make_method, trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.video import FrameClips

METHODS = ('Framewise-Freeze', 'Framewise+Rx-Temporal', 'Pure-Predictive', 'AnchorJSCC-Proto')
CASES = ((0., 1.), (.1, 4.), (.2, 8.))


def psnr(output, target):
    mse = (output - target).square().mean(dim=(2, 3)).clamp_min(1e-12)
    return 10 * torch.log10(1 / mse)


def main(root, checkpoint_root, report_root):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    base = FrameClips(root, ['bear'], frames=4, crop=256)[0].unsqueeze(0).to(device)
    video = base.repeat(1, 8, 1, 1, 1)
    report_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for cbr in (24, 48):
        for method_name in METHODS:
            model = make_method(method_name, SwinJSCC('small', cbr_divisor=cbr)).to(device)
            path = checkpoint_root / f'{method_name.replace("+", "_")}_1_{cbr}.pt'
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True)); model.eval()
            for rate, length in CASES:
                aggregate_psnr = []
                aggregate_ms = []
                events = []
                with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    for seed in range(20, 28):
                        trace = trace_for(video, seed, 10, rate, length, cbr)
                        output = model(video, trace, 10).float().clamp(0, 1)
                        frame_psnr = psnr(output, video)
                        frame_ms = torch.stack([multiscale_structural_similarity_index_measure(
                            output[:, index], video[:, index], data_range=1.) for index in range(video.shape[1])])
                        aggregate_psnr.append(frame_psnr[0].cpu().numpy())
                        aggregate_ms.append(frame_ms.cpu().numpy())
                        erased = trace.erased[0].cpu().numpy()
                        starts = np.flatnonzero(np.r_[False, erased[:-1]] & ~erased)
                        events.extend((frame_psnr[0].cpu().numpy()[start:start + 4] for start in starts if start + 3 < len(erased)))
                p = np.array(aggregate_psnr).mean(0)
                m = np.array(aggregate_ms).mean(0)
                event_mean = np.stack([np.asarray(event).reshape(-1)[:4] for event in events]).mean(0) if events else np.full(4, np.nan)
                rows.append(dict(cbr=f'1/{cbr}', method=method_name, rate=rate, length=length,
                                 psnr=float(p.mean()), ms_ssim=float(m.mean()),
                                 first_psnr=float(event_mean[0]), fourth_psnr=float(event_mean[-1]), events=len(events)))
            if cbr == 24 and method_name in ('Framewise-Freeze', 'Pure-Predictive', 'AnchorJSCC-Proto'):
                trace = trace_for(video, 23, 10, .2, 8, cbr)
                with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                    preview = model(video, trace, 10).float()[0]
                fig, axes = plt.subplots(1, 4, figsize=(12, 3))
                for axis, index in zip(axes, (4, 5, 6, 7)):
                    axis.imshow(preview[index].permute(1, 2, 0).clamp(0, 1).cpu()); axis.set_title(f'frame {index}'); axis.axis('off')
                fig.tight_layout(); fig.savefig(report_root / f'{method_name.replace("+", "_")}_burst.png', dpi=140); plt.close(fig)
    with (report_root / 'metrics.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    print(*rows, sep='\n')


if __name__ == '__main__':
    main(Path(__file__).resolve().parents[1] / 'datasets/DAVIS/JPEGImages/480p', Path('checkpoints/round3'), Path('reports/03'))
