"""Round-4 video-level evaluation with paired traces and burst recovery curves."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics.functional.image import multiscale_structural_similarity_index_measure

from anchorjscc.methods import make_method, trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.video import MP4Sequences

METHODS = ("Framewise-Freeze", "Framewise+Rx-Temporal", "Pure-Predictive", "AnchorJSCC-Fixed", "AnchorJSCC-AgeGate")
CASES = (("clean", 0.0, 1.0), ("burst10_len4", 0.1, 4.0), ("burst10_len8", 0.1, 8.0),
         ("burst20_len4", 0.2, 4.0), ("burst20_len8", 0.2, 8.0))


def slug(name):
    return name.replace("+", "_plus_").replace("-", "_")


def psnr_per_frame(output, target):
    mse = (output - target).square().mean(dim=(2, 3, 4)).clamp_min(1e-12)
    return 10 * torch.log10(1 / mse)


def load_models(checkpoint_root, device):
    models = {}
    for name in METHODS:
        model = make_method(name, SwinJSCC("small", cbr_divisor=48)).to(device)
        checkpoint = torch.load(checkpoint_root / f"{slug(name)}.pt", map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["method"] if "method" in checkpoint else checkpoint, strict=True)
        model.eval()
        models[name] = model
    return models


def recovery_values(frame_psnr, erased, offsets=8):
    starts = np.flatnonzero(np.r_[False, erased[:-1]] & ~erased)
    values, valid = [], []
    for start in starts:
        if start + offsets > len(erased):
            continue
        mask = ~erased[start:start + offsets]
        row = np.full(offsets, np.nan, dtype=np.float64)
        row[mask] = frame_psnr[start:start + offsets][mask]
        values.append(row)
        valid.append(mask.astype(np.int64))
    if not values:
        return np.full(offsets, np.nan), np.zeros(offsets, dtype=np.int64), 0
    values = np.stack(values)
    valid = np.stack(valid)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(values, axis=0)
    return mean, valid.sum(axis=0), len(values)


def save_preview(output, target, erased, path, title):
    starts = np.flatnonzero(np.r_[False, erased[:-1]] & ~erased)
    start = max(0, int(starts[0]) - 2) if len(starts) else 0
    indices = list(range(start, min(start + 6, target.shape[0])))
    figure, axes = plt.subplots(2, len(indices), figsize=(3 * len(indices), 6))
    if len(indices) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for column, index in enumerate(indices):
        axes[0, column].imshow(target[index].permute(1, 2, 0).cpu().clamp(0, 1)); axes[0, column].axis("off")
        axes[0, column].set_title(f"GT {index}")
        axes[1, column].imshow(output[index].permute(1, 2, 0).cpu().clamp(0, 1)); axes[1, column].axis("off")
        axes[1, column].set_title(f"{title} {index}")
    figure.tight_layout(); figure.savefig(path, dpi=140); plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("datasets/DAVIS-HF/manifest.json"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/round4"))
    parser.add_argument("--report-root", type=Path, default=Path("reports/04"))
    parser.add_argument("--max-val", type=int, default=30)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--seed", type=int, default=2024)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.report_root.mkdir(parents=True, exist_ok=True)
    sequences = MP4Sequences(args.manifest, "val", max_frames=args.max_frames)
    models = load_models(args.checkpoint_root, device)
    rows, recoveries, kappas = [], [], []
    for sequence_index in range(min(len(sequences), args.max_val)):
        target_cpu, sequence = sequences[sequence_index]
        target = target_cpu.unsqueeze(0).to(device)
        for case_index, (case, rate, length) in enumerate(CASES):
            trace = trace_for(target, args.seed + sequence_index * 17 + case_index, 10., rate, length, 48)
            for method_name, model in models.items():
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    reconstruction = model(target, trace, 10.).float().clamp(0, 1)[0]
                frame_psnr = psnr_per_frame(reconstruction.unsqueeze(0), target).squeeze(0).cpu().numpy()
                ms_ssim = float(multiscale_structural_similarity_index_measure(
                    reconstruction, target[0], data_range=1.).cpu())
                erased = trace.erased[0].cpu().numpy()
                curve, valid, events = recovery_values(frame_psnr, erased)
                rows.append({"sequence": sequence, "case": case, "method": method_name,
                             "frames": int(target.shape[1]), "psnr": float(frame_psnr.mean()),
                             "ms_ssim": ms_ssim, "erasure_rate": rate, "burst_length": length,
                             "recovery_events": events, "recovery_valid_1": int(valid[0]),
                             "recovery_valid_2": int(valid[1]), "recovery_valid_4": int(valid[3]),
                             "recovery_valid_8": int(valid[7])})
                if case != "clean":
                    for offset, value in enumerate(curve, 1):
                        recoveries.append({"sequence": sequence, "case": case, "method": method_name,
                                           "offset": offset, "psnr": float(value),
                                           "valid_events": int(valid[offset - 1])})
                if method_name == "AnchorJSCC-AgeGate" and getattr(model, "last_kappa", None) is not None:
                    for frame, value in enumerate(model.last_kappa[0].detach().cpu().tolist()):
                        kappas.append({"sequence": sequence, "case": case, "frame": frame,
                                       "kappa": float(value), "erased": int(trace.erased[0, frame].item())})
                if sequence_index == 0 and case == "burst20_len8" and method_name in (
                        "Framewise-Freeze", "Pure-Predictive", "AnchorJSCC-AgeGate"):
                    save_preview(reconstruction, target[0], erased,
                                 args.report_root / f"{slug(method_name)}_burst.png", method_name)
            del trace
        del target
        if device.type == "cuda": torch.cuda.empty_cache()
        print(f"evaluated {sequence_index + 1}/{min(len(sequences), args.max_val)} {sequence}", flush=True)
    with (args.report_root / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    with (args.report_root / "recovery.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=recoveries[0].keys()); writer.writeheader(); writer.writerows(recoveries)
    with (args.report_root / "kappa.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=kappas[0].keys()); writer.writeheader(); writer.writerows(kappas)
    print(json.dumps({"sequences": min(len(sequences), args.max_val), "rows": len(rows),
                      "recoveries": len(recoveries), "device": str(device)}, indent=2))


if __name__ == "__main__": main()