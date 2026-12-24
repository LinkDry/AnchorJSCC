"""Matched terminal training runs from Soft16."""
import torch

from anchorjscc.oneshot import OneShot, SoftSynth
from experiments.eval_round10 import restore10
from experiments.gate_round5 import digest
from experiments.screen_round8 import clips
from experiments.train_round10 import fit
from experiments.train_round11 import STEPS, continuation
from experiments.train_round5 import MANIFEST, ROOT, Pool, verify_data

REPORT = ROOT / 'reports/13'
OUT = ROOT / 'checkpoints/round13'
SOFT, FULL = 'Soft-Synth', 'OneShot-Reset'
MODELS = {SOFT: SoftSynth, FULL: OneShot}
NEW = ('projection.', 'calibration.')


def build(name):
    source, path = restore10('Soft16')
    model = MODELS[name](source.backbone)
    missing, extra = model.load_state_dict(source.state_dict(), strict=False)
    if extra or any(not key.startswith(NEW) for key in missing):
        raise ValueError('Incompatible parent')
    metadata = dict(name=name, step=STEPS, parent=digest(path), manifest=digest(MANIFEST),
                    parameters=sum(param.numel() for param in model.parameters()))
    return model.cuda(), metadata


def train():
    verify_data()
    OUT.mkdir(exist_ok=True, parents=True)
    pool, samples = Pool(16, 1130), clips()
    for name in MODELS:
        torch.manual_seed(1130)
        pool.rng.seed(1130)
        model, metadata = build(name)
        print(metadata, flush=True)
        groups = [dict(params=[param for key, param in model.named_parameters() if key.startswith(NEW) == fresh],
                       multiplier=100. if fresh else 1.) for fresh in (False, True)]
        fit(model, name, pool, samples, REPORT, STEPS, continuation, 1e-5, 25, 100, groups=groups)
        torch.save(dict(**metadata, state=model.state_dict()), OUT / f'{name}.pt')
        del model, groups


if __name__ == '__main__':
    train()
