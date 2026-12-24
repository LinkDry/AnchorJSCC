"""Matched continuation, including both original architectures."""
import sys

import torch

from anchorjscc.lowband import SensorReset
from experiments.eval_round10 import restore10
from experiments.gate_round5 import digest
from experiments.screen_round8 import clips
from experiments.train_round10 import fit, training_trace
from experiments.train_round5 import MANIFEST, ROOT, Pool, verify_data

REPORT = ROOT / 'reports/11'
OUT = ROOT / 'checkpoints/round11'
STEPS = 400
RATES = {'Soft20': 0., 'LF4plus': 1/24, 'Reset1': 1/96, 'Reset2': 1/48}


def continuation(video, step):
    return training_trace(video, step + 1600)


def build(name):
    source, path = restore10('LF4' if name == 'LF4plus' else 'Soft16')
    if name.startswith('Reset'):
        model = SensorReset(source.backbone, RATES[name])
        model.load_state_dict(source.state_dict())
    else:
        model = source
    metadata = dict(name=name, step=STEPS, parent=digest(path), fraction=RATES[name], manifest=digest(MANIFEST))
    return model, metadata


def main(names):
    verify_data()
    OUT.mkdir(exist_ok=True, parents=True)
    source, samples = Pool(16, 1130), clips()
    for name in names:
        torch.manual_seed(1130)
        source.rng.seed(1130)
        model, metadata = build(name)
        fit(model, name, source, samples, REPORT, STEPS, continuation, 1e-5, 25, 100)
        torch.save(dict(**metadata, state=model.state_dict()), OUT / f'{name}.pt')
        del model


if __name__ == '__main__':
    main(sys.argv[1:] or RATES)
