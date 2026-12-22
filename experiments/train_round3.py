"""Short real-video overfit probe for the four causal methods."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from anchorjscc.methods import make_method, trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.video import FrameClips

METHODS = ('Framewise-Freeze', 'Framewise+Rx-Temporal', 'Pure-Predictive', 'AnchorJSCC-Proto')


def load_clip(root, crop=256):
    return FrameClips(root, ['bear'], frames=4, crop=crop)[0].unsqueeze(0)


def train(method_name, cbr, steps, seed, root):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    video = load_clip(root).to(device)
    model = make_method(method_name, SwinJSCC('small', cbr_divisor=cbr).to(device)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    history = []
    model.train()
    for step in range(steps):
        trace = trace_for(video, seed + 1000 + step, 10, 0, 1, cbr)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            loss = F.mse_loss(model(video, trace, 10).float(), video)
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); optimizer.step()
        history.append(float(loss.detach()))
    return model.eval(), video, history


def main(root, output, steps):
    output.mkdir(parents=True, exist_ok=True); rows = []
    for cbr in (24, 48):
        for name in METHODS:
            model, _, history = train(name, cbr, steps, 103, root)
            path = output / f'{name.replace("+", "_")}_1_{cbr}.pt'; torch.save(model.state_dict(), path)
            rows.append(dict(method=name, cbr=f'1/{cbr}', steps=steps, initial=history[0], final=history[-1], final10=sum(history[-10:]) / min(10, len(history))))
            print(rows[-1], flush=True)
    with (output / 'training.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    (output / 'training_config.json').write_text(json.dumps({'root': str(root), 'steps': steps, 'seed': 103}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1] / 'datasets/DAVIS/JPEGImages/480p')
    parser.add_argument('--output', type=Path, default=Path('checkpoints/round3')); parser.add_argument('--steps', type=int, default=30)
    args = parser.parse_args(); main(args.root, args.output, args.steps)
