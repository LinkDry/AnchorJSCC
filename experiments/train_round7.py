"""Matched clean fine-tuning from the same locked round-6 spatial checkpoint."""
import csv
import random

import torch

from anchorjscc.compensated import Compensated, PRED, RX
from anchorjscc.methods import trace_for
from experiments.diagnose_round7 import REPORT, verify_parent
from experiments.eval_round6 import load
from experiments.gate_round5 import digest
from experiments.screen_round7 import monitor, screen
from experiments.train_round5 import ROOT, Pool, psnr, schedule
from experiments.train_round6 import OUT as OLD

OUT = ROOT / 'checkpoints/round7'
STEPS = 6000


def forward(model, video, seed):
    trace = trace_for(video, seed, 10, 0, 1, 128)
    with torch.autocast('cuda', torch.bfloat16, cache_enabled=False):
        return model(video, trace)[0]


def train(name, pool, clips):
    torch.manual_seed(731)
    pool.rng = random.Random(731)
    model = Compensated(load(0).backbone, name).cuda().train()
    optimizer = torch.optim.AdamW([{'params':model.backbone.parameters()}, {'params':model.detail.parameters()}],
                                  betas=(.9, .99), weight_decay=1e-4)
    parent = digest(OLD / 'model0.pt')
    recent = []
    print(name, parent, sum(value.numel() for value in model.parameters()), flush=True)
    with (REPORT / f'{name}.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['step','frames','lr','train_psnr','monitor_psnr'])
        for step in range(1, STEPS+1):
            length = 4 if step <= 3000 else 8
            video = pool.sample(16//length)[:, :length]
            scale = schedule(step, STEPS, 200)
            optimizer.param_groups[0]['lr'] = 4e-5*scale
            optimizer.param_groups[1]['lr'] = 3e-4*scale
            optimizer.zero_grad(set_to_none=True)
            output = forward(model, video, 70000+step)
            (output-video).square().mean().backward()
            if step == 1:
                for module in (model.backbone.patch, model.backbone.decoder, model.detail):
                    if not any(param.grad is not None and param.grad.abs().sum()>0 for param in module.parameters()):
                        raise RuntimeError('Missing gradients')
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            recent.append(psnr(output.detach(), video).mean())
            if step == 1 or step % 500 == 0:
                model.eval()
                with torch.no_grad():
                    scores = [psnr(forward(model, clip, 74000+index), clip).mean()
                              for index, (_, clip) in enumerate(clips)]
                model.train()
                row = [step, length, 4e-5*scale, torch.stack(recent).mean().item(), torch.stack(scores).mean().item()]
                print(name, *row, flush=True)
                writer.writerow(row)
                handle.flush()
                recent.clear()
                torch.save(dict(name=name, step=step, parent=parent, state=model.state_dict()), OUT / f'{name}.pt')
    if name == PRED:
        screen(model.eval(), 'switches')


if __name__ == '__main__':
    verify_parent()
    OUT.mkdir(exist_ok=True, parents=True)
    source = Pool(8, 731)
    fixed = monitor()
    for method in (PRED, RX):
        train(method, source, fixed)
