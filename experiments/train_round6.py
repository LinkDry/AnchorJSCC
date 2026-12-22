"""Fixed-budget clean training. Run spatial first, then temporal."""
import argparse
import csv

import torch

from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.temporal import NAMES
from anchorjscc.video import MP4Sequences
from experiments.gate_round5 import digest
from experiments.train_round5 import MANIFEST, ROOT, Pool, psnr, schedule, verify_data

OUT = ROOT / 'checkpoints/round6'
REPORT = ROOT / 'reports/06'
STEPS = (8000, 6000, 6000)


def build(index):
    backbone = SwinJSCC('small', 128, stable=True)
    if not index:
        return backbone, None
    from anchorjscc.lowrate import LowRate
    parent = OUT / 'model0.pt'
    saved = torch.load(parent, map_location='cpu', weights_only=True)
    if saved['step'] != STEPS[0] or saved['manifest'] != digest(MANIFEST):
        raise RuntimeError('Invalid spatial initialization')
    backbone.load_state_dict(saved['state'])
    return LowRate(backbone, NAMES[index]), digest(parent)


def predict(model, video, seed):
    trace = trace_for(video, seed, 10, 0, 1, 128)
    with torch.autocast('cuda', torch.bfloat16):
        return model(video, trace, 10)[0].float()


def monitors():
    result = []
    for index, (video, _) in enumerate(MP4Sequences(MANIFEST, 'val', max_frames=16)):
        if index % 5 == 0:
            top, left = ((dim - 256) // 2 for dim in video.shape[-2:])
            result.append(video[None, :, :, top:top+256, left:left+256].contiguous().cuda())
    return result


def train(index, source, monitor):
    torch.manual_seed(631)
    model, parent = build(index)
    model.cuda()
    groups = [{'params': (model.backbone if index else model).parameters()}]
    if index:
        groups.append({'params': [value for key, value in model.named_parameters() if not key.startswith('backbone.')]})
    optimizer = torch.optim.AdamW(groups, betas=(.9, .99), weight_decay=1e-4)
    total = STEPS[index]
    recent = []
    fingerprint = digest(MANIFEST)
    print(NAMES[index], sum(value.numel() for value in model.parameters()), parent, flush=True)
    with (REPORT / f'train{index}.csv').open('w', newline='') as handle:
        log = csv.writer(handle, lineterminator='\n')
        log.writerow(['step','lr','train_psnr','monitor_psnr'])
        for step in range(1, total+1):
            video = source.sample(1 if index else 16)
            scale = schedule(step, total, 200)
            optimizer.param_groups[0]['lr'] = (8e-5 if index else 3e-4) * scale
            if index:
                optimizer.param_groups[1]['lr'] = 5e-4 * scale
            optimizer.zero_grad(set_to_none=True)
            output = predict(model, video, (20000 if index else 10000) + step)
            (output-video).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            recent.append(psnr(output.detach(), video).mean())
            if step == 1 or step % 250 == 0:
                model.eval()
                with torch.no_grad():
                    scores = [psnr(predict(model, clip, 82000+offset), clip).mean()
                              for offset, clip in enumerate(monitor)]
                model.train()
                row = [step, optimizer.param_groups[0]['lr'], torch.stack(recent).mean().item(),
                       torch.stack(scores).mean().item()]
                print(index, *row, flush=True)
                log.writerow(row)
                handle.flush()
                recent.clear()
            if step % 1000 == 0:
                torch.save(dict(step=step, state=model.state_dict(), parent=parent, manifest=fingerprint,
                                name=NAMES[index]), OUT / f'model{index}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['spatial', 'temporal'])
    temporal = parser.parse_args().stage == 'temporal'
    verify_data()
    OUT.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    monitors_fixed = monitors()
    pool = Pool(16 if temporal else 1, 631)
    for method in ([1, 2] if temporal else [0]):
        pool.rng.seed(631)
        train(method, pool, monitors_fixed)
