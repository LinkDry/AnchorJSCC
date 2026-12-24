"""Same initial state, crops and noise as Soft20. New projections train faster."""
import sys

import torch

from anchorjscc.shared import DriftSensor
from experiments.eval_round10 import restore10
from experiments.gate_round5 import digest
from experiments.screen_round8 import clips
from experiments.train_round10 import fit
from experiments.train_round11 import STEPS, continuation
from experiments.train_round5 import MANIFEST, ROOT, Pool, verify_data

REPORT = ROOT / 'reports/12'
OUT = ROOT / 'checkpoints/round12'
NAMES = ('Shared', 'Sensor')


def build(name):
    if name not in NAMES:
        raise ValueError(name)
    source, path = restore10('Soft16')
    model = DriftSensor(source.backbone, shared=name == 'Shared')
    missing, unexpected = model.load_state_dict(source.state_dict(), strict=False)
    if unexpected or any(not key.startswith('projection.') for key in missing):
        raise ValueError('Incompatible parent')
    return model.cuda(), dict(name=name, step=STEPS, parent=digest(path), manifest=digest(MANIFEST), fraction=1/96)


def train(names):
    verify_data()
    OUT.mkdir(exist_ok=True, parents=True)
    pool, samples = Pool(16, 1130), clips()
    for name in names:
        torch.manual_seed(1130)
        pool.rng.seed(1130)
        model, metadata = build(name)
        groups = [dict(params=[param for key, param in model.named_parameters() if not key.startswith('projection.')])]
        if model.projection is not None:
            groups.append(dict(params=list(model.projection.parameters()), multiplier=100.))
        fit(model, name, pool, samples, REPORT, STEPS, continuation, 1e-5, 25, 100, groups=groups)
        torch.save(dict(**metadata, state=model.state_dict()), OUT / f'{name}.pt')
        del model, groups


if __name__ == '__main__':
    train(sys.argv[1:] or NAMES)
