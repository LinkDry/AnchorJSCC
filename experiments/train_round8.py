"""Matched clean training for sparse-control and implicit full-budget predictors."""
import csv
import random

import torch

from anchorjscc.compensated import Compensated, ImplicitPredictive, PRED
from anchorjscc.methods import trace_for
from experiments.eval_round7 import restore
from experiments.gate_round5 import digest
from experiments.train_round5 import MANIFEST, ROOT, Pool, psnr, schedule, verify_data

REPORT = ROOT / 'reports/08'
OUT = ROOT / 'checkpoints/round8'
STEPS = 6000


def make_model(name):
    parent = restore(PRED)
    if name == 'SparseControl':
        model = Compensated(parent.backbone, PRED, control_stride=2)
    elif name == 'ImplicitPredictive':
        model = ImplicitPredictive(parent.backbone)
    else:
        raise ValueError(name)
    model.load_state_dict(parent.state_dict(), strict=False)
    return model, digest(ROOT / 'checkpoints/round7/Predictive-JSCC.pt')


def forward(model, video, seed):
    trace = trace_for(video, seed, 10, 0, 1, 128)
    with torch.autocast('cuda', torch.bfloat16, cache_enabled=False):
        return model(video, trace)[0]


def train(name, pool, clips):
    torch.manual_seed(831)
    pool.rng = random.Random(831)
    model, parent = make_model(name)
    model.cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), betas=(.9, .99), weight_decay=1e-4)
    recent = []
    print(name, parent, sum(value.numel() for value in model.parameters()), flush=True)
    with (REPORT / f'{name}.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['step','frames','lr','train_psnr','monitor_psnr'])
        for step in range(1, STEPS+1):
            length = 4 if step <= 3000 else 8
            video = pool.sample(16//length)[:, :length]
            factor = schedule(step, STEPS, 200)
            optimizer.param_groups[0]['lr'] = 4e-5*factor
            optimizer.zero_grad(set_to_none=True)
            output = forward(model, video, 80000+step)
            (output-video).square().mean().backward()
            if step == 1 and not any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                                     for parameter in model.parameters()):
                raise RuntimeError('Missing gradients')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            recent.append(psnr(output.detach(), video).mean())
            if step == 1 or step % 500 == 0:
                model.eval()
                with torch.no_grad():
                    scores = [psnr(forward(model, clip, 89000+index), clip).mean()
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
    pool = Pool(8, 831)
    clips = []
    from experiments.screen_round8 import clips as monitor_clips
    clips.extend(monitor_clips())
    for method in ('SparseControl', 'ImplicitPredictive'):
        train(method, pool, clips)
