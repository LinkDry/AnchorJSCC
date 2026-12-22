"""Spatial gate. Fresh channel draws; held-out validation never drives training."""
import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from torchvision.utils import save_image

from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.video import MP4Clips, MP4Sequences

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'datasets/DAVIS-HF/manifest.json'
OUT = ROOT / 'checkpoints/round5'


def verify_data():
    records = json.loads(MANIFEST.read_text(encoding='utf8'))['records']
    if len(records) != 90 or len({row['sequence'] for row in records}) != 90:
        raise ValueError('Duplicate or missing video')
    for split, count in [('train', 60), ('val', 30)]:
        names = set(MANIFEST.with_name(split + '.txt').read_text().split())
        if len(names) != count or names != {row['sequence'] for row in records if row['split'] == split}:
            raise ValueError(split)
    hashes = set()
    for row in records:
        digest = hashlib.sha256((MANIFEST.parent / row['file']).read_bytes()).hexdigest()
        if digest != row['sha256'] or digest in hashes:
            raise ValueError(row['sequence'])
        hashes.add(digest)


class Pool:
    def __init__(self, length, seed):
        self.rng = random.Random(seed)
        self.length = length
        self.starts = []
        for video, _ in MP4Sequences(MANIFEST, 'train'):
            frames = video.mul_(255).round_().byte()
            self.starts.extend((frames, start) for start in range(len(frames) - length + 1))
        print('training windows', len(self.starts), flush=True)

    def sample(self, batch):
        clips = []
        for frames, start in self.rng.sample(self.starts, batch):
            top, left = (self.rng.randrange(dim - 255) for dim in frames.shape[-2:])
            clip = frames[start:start+self.length, :, top:top+256, left:left+256]
            clips.append(clip.flip(-1) if self.rng.random() < .5 else clip)
        return torch.stack(clips).cuda().float().div_(255)


def monitor_frames():
    images = []
    for video, _ in MP4Sequences(MANIFEST, 'val', max_frames=1):
        top, left = ((dim - 256) // 2 for dim in video.shape[-2:])
        images.append(video[:, :, top:top+256, left:left+256])
    return torch.stack(images).cuda()


def psnr(output, target):
    return -10 * (output.float() - target).square().mean((-3, -2, -1)).clamp_min(1e-12).log10()


def forward(model, video, seed, bf16=True):
    trace = trace_for(video, seed, 10, 0, 1, 48)
    with torch.autocast('cuda', torch.bfloat16, enabled=bf16):
        return model(video, trace, 10)[0].float()


def schedule(step, total, warmup):
    if step <= warmup:
        return step / warmup
    return .05 + .475 * (1 + math.cos(math.pi * (step-warmup) / (total-warmup)))


def train(mode, steps, batch, seed=2025):
    pool = mode == 'pool'
    stable = mode != 'original'
    torch.manual_seed(seed)
    if pool:
        source = Pool(1, seed)
        monitor = monitor_frames()
    else:
        video = MP4Clips(MANIFEST, 'train', frames=1)[0][None].cuda()
        monitor = video.expand(8, -1, -1, -1, -1).contiguous()
    model = SwinJSCC('small', 48, stable=stable).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), betas=(.9, .99), weight_decay=1e-4)
    recent = []
    with (OUT / f'{mode}.csv').open('w', newline='') as handle:
        log = csv.writer(handle, lineterminator='\n')
        log.writerow(['step','lr','train_psnr','monitor_psnr','patch_grad','spatial_std','saturation','change_rms'])
        for step in range(1, steps+1):
            if pool:
                video = source.sample(batch)
            lr = 3e-4 * (schedule(step, steps, 200) if pool else 1.)
            optimizer.param_groups[0]['lr'] = lr
            optimizer.zero_grad(set_to_none=True)
            output = forward(model, video, seed+step, mode != 'fp32')
            loss = (output-video).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            recent.append(psnr(output.detach(), video).mean())
            if step in (1, 10, steps) or step % (250 if pool else 50) == 0:
                model.eval()
                with torch.no_grad():
                    recon = torch.cat([forward(model, group, 81000+index, mode != 'fp32')
                                       for index, group in enumerate(monitor.split(8))])
                    other = forward(model, monitor[:1], 91000, mode != 'fp32')
                    score = psnr(recon, monitor).mean().item()
                    log.writerow([step, lr, torch.stack(recent).mean().item(), score,
                                  model.patch.weight.grad.norm().item(), recon.std((-2,-1)).mean().item(),
                                  ((recon < .01) | (recon > .99)).float().mean().item(),
                                  (other-recon[:1]).square().mean().sqrt().item()])
                    handle.flush()
                    recent.clear()
                    print(mode, step, round(score, 4), flush=True)
                    save_image(torch.cat([monitor[0], recon[0]]), OUT / f'{mode}.png', nrow=2)
                    if pool:
                        torch.save(dict(backbone=model.state_dict(), stable=True, steps=steps, step=step,
                                        seed=seed, batch=batch, cbr_divisor=48, snr_db=10), OUT / 'pool.pt')
                model.train()
    return score


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['original','stable','fp32','pool','all'])
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--batch', type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    verify_data()
    if args.mode in ('all','original','fp32'):
        train('original' if args.mode == 'all' else args.mode, 600, 1)
    if args.mode in ('all','stable','pool') and train('stable', 600, 1) < 30:
        raise RuntimeError('Single-image gate failed')
    if args.mode in ('all','pool'):
        train('pool', args.steps, args.batch)
