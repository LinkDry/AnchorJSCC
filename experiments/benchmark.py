"""Round 2 spatial contracts and synchronized CUDA smoke benchmark."""

import argparse
import csv
import hashlib
import statistics
import time
import unittest
from pathlib import Path

import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from anchorjscc.channel import check_budget, draw_trace, transmit, uses
from anchorjscc.spatial import SwinJSCC
from anchorjscc.video import FrameClips


OUTPUT = Path('reports/02')
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / 'datasets/DAVIS/JPEGImages/480p'
SNR = 10


def verify_isolation(model, video):
    size = video.shape[-2:]
    traces = [draw_trace(*video.shape[:2], size, seed=seed, rate=.4, length=2,
                         snr_db=SNR, device=video.device) for seed in (11, 29)]
    if torch.equal(traces[0].erased, traces[1].erased):
        raise AssertionError('Erasure traces must differ')
    with torch.no_grad(), torch.autocast(video.device.type, dtype=torch.bfloat16):
        for training in (True, False):
            model.train(training)
            first, first_tx = model(video, traces[0], SNR)
            second, second_tx = model(video, traces[1], SNR)
            if not torch.equal(first_tx, second_tx) or torch.equal(first, second):
                raise AssertionError('Expected identical TX and distinct RX')
            altered = video.clone()
            altered[:, -1] = 1 - video[:, -1]
            if not torch.equal(first_tx[:, :-1], model.encode(altered)[:, :-1]):
                raise AssertionError('Future frame leakage')
    return [trace.erased.int().tolist() for trace in traces]


def verify_channel():
    size = (16, 16)
    symbols = torch.zeros(2, 10000, uses(size), 2)
    symbols[..., 0] = 1
    for invalid in (symbols[:, :, :-1], symbols.clone()):
        if invalid.shape == symbols.shape:
            invalid[0, 0] = 0
            invalid[0, 1] *= 2**.5
        try:
            check_budget(invalid, size)
        except ValueError:
            continue
        raise AssertionError('Invalid budget accepted')
    for kind in ('awgn', 'rayleigh'):
        trace = draw_trace(2, 10000, size, seed=30, rate=.2, length=4, snr_db=SNR, kind=kind)
        received = transmit(symbols, size, trace)
        if received[trace.erased].count_nonzero():
            raise AssertionError('Erased waveform leaked')
        starts = trace.erased[:, 1:] & ~trace.erased[:, :-1]
        if abs(trace.erased.float().mean() - .2) > .025 or abs(trace.erased.sum() / starts.sum() - 4) > .45:
            raise AssertionError('Unexpected GE statistics')
        if abs(trace.noise.square().sum(-1).mean() - .1) > .003 or abs(trace.fading.abs().square().mean() - 1) > .04:
            raise AssertionError('Unexpected channel power')


class SpatialContracts(unittest.TestCase):
    def test_no_feedback(self):
        torch.manual_seed(111)
        model = SwinJSCC()
        video = torch.rand(1, 4, 3, 65, 81)
        verify_isolation(model, video)

    def test_channel_and_per_frame_budget(self):
        verify_channel()

    def test_odd_resolution_and_erasure(self):
        size = (67, 85)
        trace = draw_trace(1, 4, size, seed=29, rate=.4, length=2, snr_db=SNR, kind='rayleigh')
        video = torch.rand(1, 4, 3, *size)
        with torch.no_grad():
            output, symbols = SwinJSCC().eval()(video, trace, SNR)
        self.assertEqual(output.shape, video.shape)
        self.assertEqual(symbols.shape, (1, 4, 712, 2))
        self.assertTrue(trace.erased.any())
        self.assertEqual(output[trace.erased].count_nonzero().item(), 0)


def profile(model, preset, frame, training, kind):
    size = tuple(frame.shape[-2:])
    model.train(training)
    trace = draw_trace(1, 1, size, seed=42, snr_db=SNR, device='cuda', kind=kind)

    def run():
        model.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast('cuda', dtype=torch.bfloat16):
            output, symbols = model(frame, trace, SNR)
            if output.shape != frame.shape or output.dtype != torch.bfloat16:
                raise AssertionError('Size or precision mismatch')
            loss = functional.mse_loss(output.float(), frame)
        if training:
            loss.backward()
        return loss.detach()

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(10):
        start = time.perf_counter()
        loss = run()
        torch.cuda.synchronize()
        timings.append((time.perf_counter() - start) * 1000)
    peak = torch.cuda.max_memory_allocated() / 2**20
    if not torch.isfinite(loss):
        raise AssertionError('Nonfinite loss')
    if training:
        for parameter in model.parameters():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all():
                raise AssertionError('Missing or nonfinite gradient')
        if model.patch.weight.grad.norm() == 0:
            raise AssertionError('No signal at TX')
    model.zero_grad(set_to_none=True)
    return dict(preset=preset, params=sum(parameter.numel() for parameter in model.parameters()),
                mode='forward_backward' if training else 'forward', channel=kind,
                height=size[0], width=size[1], uses=uses(size), peak_mib=round(peak, 2),
                median_ms=round(statistics.median(timings), 3), loss=loss.item(),
                samples_ms=';'.join(f'{elapsed:.3f}' for elapsed in timings))


def main(root):
    torch.manual_seed(111)
    verify_channel()
    clips = FrameClips(root, ['bear'], frames=4)
    video = next(iter(DataLoader(clips, batch_size=1))).cuda()
    crop = next(iter(DataLoader(FrameClips(root, ['bear'], crop=256), batch_size=1))).cuda()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    for path in clips.clips[0]:
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    rows = []
    for preset in ('small', 'base'):
        model = SwinJSCC(preset).cuda()
        print(preset, 'TX isolation passed:', verify_isolation(model, crop), flush=True)
        for size in [(256, 256), (480, 854), (1080, 1920)]:
            frame = crop[:, :1] if size == (256, 256) else video[:, :1]
            if size == (1080, 1920):
                frame = functional.interpolate(frame[:, 0], size=size, mode='bilinear', align_corners=False)[:, None]
            for training, kind in [(False, 'awgn'), (True, 'awgn'), (True, 'rayleigh')]:
                if training and size != (256, 256):
                    continue
                row = profile(model, preset, frame, training, kind)
                print(row, flush=True)
                rows.append(row)
        del model
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / 'gpu.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    main(parser.parse_args().root)
