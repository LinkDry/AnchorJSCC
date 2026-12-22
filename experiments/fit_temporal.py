"""Round 5B: same crops, traces, starting weights and update schedule."""
import csv
import json

import torch

from anchorjscc.methods import trace_for
from anchorjscc.temporal import Temporal, NAMES
from experiments.gate_round5 import REPORT, digest, load_pool
from experiments.train_round5 import MANIFEST, OUT, Pool, psnr, schedule, verify_data

STEPS = 4000


def require_gate():
    gate = json.loads((REPORT/'gate.json').read_text())
    if not gate['passed'] or gate['sha256'] != digest(OUT/'pool.pt') or gate['manifest'] != digest(MANIFEST):
        raise RuntimeError('Missing spatial acceptance for this training run')
    return gate['sha256']


def train(index, pool, parent):
    torch.manual_seed(537)
    pool.rng.seed(537)
    model = Temporal(load_pool(), NAMES[index]).cuda().train()
    head = [param for name,param in model.named_parameters() if not name.startswith('backbone.')]
    optimizer = torch.optim.AdamW([dict(params=model.backbone.parameters()), dict(params=head)],
                                  betas=(.9,.99), weight_decay=1e-4)
    stats = torch.zeros(8, device='cuda')
    with (OUT/f'fit{index}.csv').open('w', newline='') as handle:
        writer = csv.writer(handle, lineterminator='\n')
        writer.writerow(['step','all','received','steady_k','after_k','steady_n','after_n'])
        for step in range(1,STEPS+1):
            video = pool.sample(2)
            rate, length = [(0,1),(.10,4),(.10,8),(.20,4),(.20,8)][0 if step<=400 else step%5]
            trace = trace_for(video, 30000+step, 10, rate, length, 48)
            optimizer.zero_grad(set_to_none=True)
            scale = schedule(step, STEPS, 200)
            optimizer.param_groups[0]['lr'] = 2e-5 * scale if step>200 else 0.
            optimizer.param_groups[1]['lr'] = 3e-4 * scale
            with torch.autocast('cuda', torch.bfloat16):
                output, gate = model(video, trace)
            loss = (output-video).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                score = psnr(output, video)
                ok = ~trace.erased
                stats[0] += score.sum()
                stats[1] += score.numel()
                stats[2] += (score*ok).sum()
                stats[3] += ok.sum()
                if gate is not None:
                    for pos,prev in [(4,ok[:,:-1]),(6,trace.erased[:,:-1])]:
                        mask = ok[:,1:] & prev
                        stats[pos] += (gate[:,1:]*mask).sum()
                        stats[pos+1] += mask.sum()
            if step % 200 == 0:
                data = stats.tolist()
                row = [step]+[data[pos]/data[pos+1] if data[pos+1] else None for pos in (0,2,4,6)]
                writer.writerow(row + [int(data[5]),int(data[7])])
                handle.flush()
                stats.zero_()
                if step%1000 == 0:
                    print(model.name, step, row[1:], flush=True)
        torch.save(dict(model=model.state_dict(), name=model.name, parent=parent, steps=STEPS),
                   OUT/f'fit{index}.pt')


if __name__ == '__main__':
    torch.set_num_threads(4)
    verify_data()
    parent = require_gate()
    pool = Pool(8,537)
    for index in range(1,5):
        train(index, pool, parent)
