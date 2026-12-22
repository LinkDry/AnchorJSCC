"""Round-4 DAVIS training entry point at CBR=1/48."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from anchorjscc.methods import make_method, trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.video import MP4Clips

METHODS = ("Framewise-Freeze", "Framewise+Rx-Temporal", "Pure-Predictive", "AnchorJSCC-Fixed", "AnchorJSCC-AgeGate")


def slug(name):
    return name.replace("+", "_plus_").replace("-", "_")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_backbone(method, path, device):
    if path is None:
        return
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    method.backbone.load_state_dict(checkpoint["backbone"] if "backbone" in checkpoint else checkpoint, strict=True)


def train_one(method_name, manifest, output, init_backbone=None, steps=300, batch_size=1,
              seed=103, snr_db=10., erase_rate=0.05, burst_length=4, workers=0):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = MP4Clips(manifest, "train", frames=8, stride=4, crop=256)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers,
                        pin_memory=device.type == "cuda", drop_last=True)
    iterator = iter(loader)
    method = make_method(method_name, SwinJSCC("small", cbr_divisor=48)).to(device)
    load_backbone(method, init_backbone, device)
    method.train()
    optimizer = torch.optim.AdamW(method.parameters(), lr=2e-4, betas=(0.9, 0.99), weight_decay=1e-4)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for step in range(1, steps + 1):
        try:
            video = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            video = next(iterator)
        video = video.to(device, non_blocking=True)
        trace = trace_for(video, seed + step, snr_db, erase_rate, burst_length, 48)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            reconstruction = method(video, trace, snr_db)
            loss = (reconstruction - video).square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(method.parameters(), 1.0)
        optimizer.step()
        row = {"step": step, "mse": float(loss.detach().cpu())}
        rows.append(row)
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"{method_name} step={step:04d}/{steps} mse={row['mse']:.6f}", flush=True)
    checkpoint = output / f"{slug(method_name)}.pt"
    torch.save({"method": method.state_dict(), "backbone": method.backbone.state_dict(),
                "method_name": method_name, "cbr_divisor": 48, "snr_db": snr_db,
                "erase_rate": erase_rate, "burst_length": burst_length, "steps": steps,
                "seed": seed}, checkpoint)
    with (output / f"{slug(method_name)}_training.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("step", "mse")); writer.writeheader(); writer.writerows(rows)
    return checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("datasets/DAVIS-HF/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/round4"))
    parser.add_argument("--method", choices=METHODS + ("all",), default="all")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=103)
    parser.add_argument("--snr-db", type=float, default=10.)
    parser.add_argument("--erase-rate", type=float, default=0.05)
    parser.add_argument("--burst-length", type=float, default=4.)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    methods = METHODS if args.method == "all" else (args.method,)
    framewise_path = None
    if args.method == "all":
        framewise_path = train_one("Framewise-Freeze", args.manifest, args.output, None, args.steps,
                                   args.batch_size, args.seed, args.snr_db, args.erase_rate, args.burst_length, args.workers)
        methods = METHODS[1:]
    elif args.method != "Framewise-Freeze":
        candidate = args.output / f"{slug('Framewise-Freeze')}.pt"
        if candidate.exists(): framewise_path = candidate
    for method_name in methods:
        if method_name == "Framewise-Freeze" and framewise_path is not None:
            continue
        train_one(method_name, args.manifest, args.output, framewise_path, args.steps,
                  args.batch_size, args.seed + 1, args.snr_db, args.erase_rate, args.burst_length, args.workers)
    (args.output / "training_config.json").write_text(json.dumps(vars(args), default=str, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()