"""Paired 16-frame training from a locked SoftTrust checkpoint."""
import csv
import sys

import torch

from anchorjscc.channel import Trace
from anchorjscc.compensated import Compensated
from anchorjscc.lowband import LowBand
from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC
from experiments.gate_round5 import digest
from experiments.screen_round8 import clips
from experiments.train_round5 import MANIFEST, ROOT, Pool, psnr, schedule, verify_data

REPORT = ROOT / 'reports/10'
OUT = ROOT / 'checkpoints/round10'
PARENT = ROOT / 'checkpoints/round9/SoftTrust.pt'
RATES = {'LF4': 1/24, 'LF8': 1/12, 'LF12': 1/8, 'Soft16': 0.}
STEPS = 1600


def build(name):
    backbone = SwinJSCC('small', 128, stable=True)
    if RATES[name]:
        return LowBand(backbone, RATES[name])
    return Compensated(backbone, control_stride=2, soft_trust=True)


def training_trace(video, step):
    trace = trace_for(video, 102000 + step, 10, 0, 1, 128)
    length = (0, 4, 0, 8)[step % 4] if step > 200 else 0
    mask = torch.zeros_like(trace.erased)
    start = 2 + (step // 4) % 3
    mask[:, start:start+length] = True
    return Trace(mask, trace.fading, trace.noise), length


@torch.no_grad()
def monitor(model, samples):
    scores = []
    with torch.autocast('cuda', torch.bfloat16, cache_enabled=False):
        for index, (_, clip) in enumerate(samples):
            trace = trace_for(clip, 103000 + index, 10, 0, 1, 128)
            scores.append(psnr(model(clip, trace)[0], clip).mean())
    return torch.stack(scores).mean().item()


def train(name, pool, samples):
    torch.manual_seed(1030)
    pool.rng.seed(1030)
    model = build(name)
    parent = torch.load(PARENT, map_location='cpu', weights_only=True)
    if (parent['name'], parent['step']) != ('SoftTrust', 3000):
        raise ValueError('Unexpected parent')
    model.load_state_dict(parent['state'])
    fit(model, name, pool, samples, REPORT, STEPS, training_trace, 2e-5, 100, 400)
    torch.save(dict(name=name, step=STEPS, parent=digest(PARENT), manifest=digest(MANIFEST),
                    fraction=RATES[name], state=model.state_dict()), OUT / f'{name}.pt')


def fit(model, name, pool, samples, report, steps, traces, peak, warmup, interval, *, groups=None):
    model.cuda().train()
    optimizer = torch.optim.AdamW(groups or model.parameters(), betas=(.9, .99), weight_decay=1e-4)
    recent, events = [], {4: 0, 8: 0}
    with (report / f'{name}.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['step', 'lr', 'train_received_psnr', 'monitor_clean', 'events4', 'events8'])
        for step in range(1, steps + 1):
            video = pool.sample(1)
            trace, length = traces(video, step)
            if length:
                events[length] += 1
            lr = peak * schedule(step, steps, warmup)
            for group in optimizer.param_groups:
                group['lr'] = lr * group.get('multiplier', 1.)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', torch.bfloat16, cache_enabled=False):
                output, _ = model(video, trace)
            mse = (output.float() - video).square().mean((-3, -2, -1))
            valid = ~trace.erased
            loss = (mse + 1e-4).log()[valid].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            recent.append(psnr(output.detach(), video)[valid].mean())
            if step == 1 or step % interval == 0:
                model.eval()
                row = [step, lr, torch.stack(recent).mean().item(), monitor(model, samples), *events.values()]
                model.train()
                print(name, *row, flush=True)
                writer.writerow(row)
                handle.flush()
                recent.clear()


if __name__ == '__main__':
    verify_data()
    OUT.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    source, samples = Pool(16, 1030), clips()
    for method in sys.argv[1:] or RATES:
        train(method, source, samples)
