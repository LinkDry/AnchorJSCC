"""Frame contracts and paired channel realizations. All complex symbols use FP32 I/Q."""

import math
from dataclasses import dataclass

import torch


def uses(size, cbr_divisor=24):
    height, width = size
    if height <= 0 or width <= 0 or cbr_divisor <= 0:
        raise ValueError('Invalid image size')
    return (3 * height * width + cbr_divisor - 1) // cbr_divisor


def normalize(symbols):
    values = symbols.float()
    power = values.square().sum(-1).mean(-1, keepdim=True).unsqueeze(-1)
    fallback = values.new_tensor([1., 0.])
    return torch.where(power == 0, fallback, values / power.clamp_min(1e-30).sqrt())


def check_budget(symbols, size, cbr_divisor=24):
    count = uses(size, cbr_divisor)
    if symbols.ndim != 4 or symbols.shape[-2:] != (count, 2) or symbols.dtype != torch.float32:
        raise ValueError('Expected FP32 [batch, time, channel uses, I/Q] at the contracted rate')
    energy = symbols.square().sum((-2, -1))
    if not torch.allclose(energy, torch.full_like(energy, count), rtol=2e-5, atol=0):
        raise ValueError('Invalid per-frame energy')


@dataclass(frozen=True)
class Trace:
    erased: torch.Tensor
    fading: torch.Tensor
    noise: torch.Tensor


def draw_trace(batch, frames, size, *, seed, snr_db, rate=0., length=1., kind='awgn', cbr_divisor=24, device='cpu'):
    if not (0 <= rate < 1 and length >= 1 and math.isfinite(length) and math.isfinite(snr_db)):
        raise ValueError('Invalid channel prior')
    enter = rate / ((1 - rate) * length)
    if enter > 1 or kind not in ('awgn', 'rayleigh'):
        raise ValueError('Invalid GE transition or propagation model')
    generator = torch.Generator(device=device).manual_seed(seed)
    coins = torch.rand(batch, frames, device=device, generator=generator)
    erased = [coins[:, 0] < rate]
    for step in range(1, frames):
        erased.append(coins[:, step] < torch.where(erased[-1], 1 - 1 / length, enter))
    noise = torch.randn(batch, frames, uses(size, cbr_divisor), 2, generator=generator, device=device)
    noise *= 10 ** (-snr_db / 20) / math.sqrt(2)
    fading = torch.ones(batch, frames, 1, device=device, dtype=torch.complex64)
    if kind == 'rayleigh':
        fading = torch.randn(fading.shape, generator=generator, device=device, dtype=torch.complex64)
    return Trace(torch.stack(erased, dim=1), fading, noise)


def transmit(symbols, size, trace, cbr_divisor=24):
    check_budget(symbols, size, cbr_divisor)
    if (trace.noise.shape != symbols.shape or trace.erased.shape != symbols.shape[:2]
            or trace.fading.shape != symbols.shape[:2] + (1,) or trace.erased.dtype != torch.bool):
        raise ValueError('Trace shape or erasure dtype mismatch')
    with torch.autocast(device_type=symbols.device.type, enabled=False):
        field = torch.view_as_complex(symbols.contiguous()) * trace.fading
        received = field + torch.view_as_complex(trace.noise.contiguous())
        return torch.view_as_real(received.masked_fill(trace.erased[..., None], 0))
