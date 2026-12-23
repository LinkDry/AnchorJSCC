"""Train Round-9 sparse-control ablations from the converged Round-8 checkpoint."""
import csv
import random

import torch

from anchorjscc.compensated import Compensated, PRED
from anchorjscc.methods import trace_for
from experiments.eval_round8 import restore8
from experiments.gate_round5 import digest
from experiments.train_round5 import MANIFEST, ROOT, Pool, psnr, schedule, verify_data

REPORT = ROOT / 'reports/09'
OUT = ROOT / 'checkpoints/round9'
STEPS = 6000
ABLATION_STEPS = 3000
NAMES = ('SparseGate', 'SoftTrust', 'GateTrust')


def make_model(name):
    parent = restore8('SparseControl')
    kwargs = dict(control_stride=2, energy_gate=name in ('SparseGate', 'GateTrust'),
                  soft_trust=name in ('SoftTrust', 'GateTrust'), control_energy=2.)
    model = Compensated(parent.backbone, PRED, **kwargs)
    model.load_state_dict(parent.state_dict(), strict=False)
    return model, digest(ROOT / 'checkpoints/round8/SparseControl.pt')


def forward(model, video, seed):
    trace = trace_for(video, seed, 10, 0, 1, 128)
    with torch.autocast('cuda', torch.bfloat16, cache_enabled=False):
        return model(video, trace)[0]


def train(name, pool, clips):
    torch.manual_seed(931)
    pool.rng = random.Random(931)
    model, parent = make_model(name)
    model.cuda().train()
    steps = STEPS if name == 'GateTrust' else ABLATION_STEPS
    optimizer = torch.optim.AdamW(model.parameters(), betas=(.9, .99), weight_decay=1e-4)
    recent = []
    print(name, parent, sum(value.numel() for value in model.parameters()), flush=True)
    with (REPORT / f'{name}.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['step','frames','lr','train_psnr','monitor_psnr'])
        for step in range(1, steps + 1):
            length = 4 if step <= min(3000, steps) else 8
            video = pool.sample(16 // length)[:, :length]
            factor = schedule(step, steps, 200)
            optimizer.param_groups[0]['lr'] = 3e-5 * factor
            optimizer.zero_grad(set_to_none=True)
            output = forward(model, video, 98000 + step)
            loss = (output - video).square().mean()
            if model.energy_gate is not None:
                gate = model.energy_gate
                loss = loss + 2e-4 * sum(parameter.square().mean() for parameter in gate.parameters())
            loss.backward()
            if step == 1 and not any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                     for parameter in model.parameters()):
                raise RuntimeError('Missing gradients')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            recent.append(psnr(output.detach(), video).mean())
            if step == 1 or step % 500 == 0 or step == steps:
                model.eval()
                with torch.no_grad():
                    scores = [psnr(forward(model, clip, 99000 + index), clip).mean()
                              for index, (_, clip) in enumerate(clips)]
                model.train()
                row = [step, length, optimizer.param_groups[0]['lr'], torch.stack(recent).mean().item(),
                       torch.stack(scores).mean().item()]
                print(name, *row, flush=True)
                writer.writerow(row)
                handle.flush()
                recent.clear()
                torch.save(dict(name=name, step=step, parent=parent, state=model.state_dict()),
                           OUT / f'{name}.pt')


if __name__ == '__main__':
    verify_data()
    OUT.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    pool = Pool(8, 931)
    from experiments.screen_round8 import clips as monitor_clips
    clips = monitor_clips()
    import sys
    names = tuple(sys.argv[1:]) or NAMES
    for method in names:
        if method not in NAMES:
            raise ValueError(method)
        train(method, pool, clips)