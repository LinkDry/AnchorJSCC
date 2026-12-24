"""DAVIS and zero-shot UVG with the same charged physical interface."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from experiments.eval_round10 import FRAME, RX, evaluate, main, restore10
from experiments.eval_round11 import restore11
from experiments.gate_round5 import digest
from experiments.train_round12 import NAMES, OUT, REPORT, build
from experiments.uvg_round12 import REV, entries

OFF = 'Shared-Off'
BLANK = 'Shared-Blank'
FIRST = 'Shared-First'
NEW = (*NAMES, OFF, BLANK, 'Sensor-Off', FIRST)
UVG = (FRAME, RX, 'Soft16', 'Soft20', 'Shared', FIRST)


def restore(name):
    if name in (FRAME, RX, 'Soft16'):
        return restore10(name)
    if name == 'Soft20':
        return restore11(name)
    key = name.split('-')[0]
    model, metadata = build(key)
    path = OUT / f'{key}.pt'
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if any(saved[field] != value for field, value in metadata.items()):
        raise ValueError(name)
    model.load_state_dict(saved['state'])
    model.adaptive = not name.endswith('-Off')
    model.use_context = name != BLANK
    model.first_only = name == FIRST
    return model.cuda().eval(), path


def read_clip(root, files):
    frames = []
    for relative, checksum in sorted(files.items()):
        path = root / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(relative)
        with Image.open(path) as frame:
            if frame.mode != 'RGB' or frame.size != (1920, 1080):
                raise ValueError(relative)
            rgb = torch.from_numpy(np.array(frame)).permute(2, 0, 1).float()
            frames.append(torch.nn.functional.avg_pool2d(rgb, 2).div_(255.))
    return torch.stack(frames)[None]


@torch.inference_mode()
def uvg(root, methods=UVG):
    torch.set_num_threads(4)
    clips = entries(root)
    manifest = digest(root / 'checksums.sha256')
    for name in methods:
        if name not in UVG:
            raise ValueError(name)
        model, path = restore(name)
        rows = []
        for index, (sequence, files) in enumerate(clips):
            video = read_clip(root, files).cuda()
            rows.extend(evaluate(model, name, video, sequence, index, REPORT))
            del video
        table = pd.DataFrame(rows).assign(checkpoint=digest(path), manifest=manifest, revision=REV)
        table.to_csv(REPORT / f'uvg_{name}.csv', index=False)
        print('UVG', name, len(rows), table.groupby('case').psnr.mean().round(4).to_dict(), flush=True)
        del model


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--uvg', type=Path)
    parser.add_argument('names', nargs='*')
    options = parser.parse_args()
    if options.uvg:
        uvg(options.uvg, options.names or UVG)
    else:
        main(options.names or NEW, methods=NEW, restore_model=restore, report=REPORT)
