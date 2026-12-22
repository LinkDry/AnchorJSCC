"""Causal framewise, predictive, and symbol-slot AnchorJSCC methods."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .channel import Trace, draw_trace, transmit, uses


def _nchw(features):
    return features.flatten(0, 1).permute(0, 3, 1, 2)


def _btchw(features, batch, frames):
    channels, height, width = features.shape[1:]
    return features.reshape(batch, frames, channels, height, width).permute(0, 1, 3, 4, 2)


def _map_conv(features, module):
    batch, frames = features.shape[:2]
    return _btchw(module(_nchw(features)), batch, frames)


def _stream_symbols(features, count):
    if count <= 0:
        raise ValueError("A symbol stream must have a positive slot count")
    batch, frames, rows, columns, channels = features.shape
    if channels != 64:
        raise ValueError("Expected 64 real latent channels")
    raw = features.reshape(batch, frames, -1, 2)
    capacity = raw.shape[2]
    if count > capacity:
        raise ValueError(f"Stream needs {count} complex slots but has only {capacity}")
    keep = torch.arange(count, device=features.device) * capacity // count
    values = raw.index_select(2, keep)
    power = values.float().square().sum(-1).mean(-1, keepdim=True).unsqueeze(-1)
    return torch.where(power == 0, values.new_tensor([1.0, 0.0]), values / power.clamp_min(1e-30).sqrt())


def _equalize(received, fading, erased, snr_db):
    with torch.autocast(device_type=received.device.type, enabled=False):
        equalizer = fading.conj() / (fading.abs().square() + 10 ** (-snr_db / 10))
        values = torch.view_as_real(torch.view_as_complex(received.contiguous()) * equalizer)
        return values.masked_fill(erased[..., None, None], 0)


def _stream_latent(values, rows, columns, count):
    batch, frames = values.shape[:2]
    capacity = rows * columns * 32
    if count > capacity:
        raise ValueError(f"Stream needs {count} complex slots but has only {capacity}")
    keep = torch.arange(count, device=values.device) * capacity // count
    target = values.new_zeros(batch, frames, capacity, 2)
    target.index_copy_(2, keep, values)
    return target.reshape(batch, frames, rows, columns, 64)


def _split_trace(trace: Trace, split: int) -> tuple[Trace, Trace]:
    return (
        Trace(trace.erased, trace.fading, trace.noise[..., :split, :]),
        Trace(trace.erased, trace.fading, trace.noise[..., split:, :]),
    )


class LatentPredictor(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1),
        )

    def forward(self, latent):
        return _map_conv(latent, self.net)


class ConditionalInnovation(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(192, 96, 1), nn.GELU(), nn.Conv2d(96, 64, 1))
        self.decoder = nn.Sequential(nn.Conv2d(128, 96, 1), nn.GELU(), nn.Conv2d(96, 64, 1))

    def encode(self, current, prediction):
        return _map_conv(torch.cat((current, prediction, current - prediction), dim=-1), self.encoder)

    def decode(self, received, prediction):
        return _map_conv(torch.cat((received, prediction), dim=-1), self.decoder)


class RxTemporalFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.predictor = LatentPredictor()
        self.fuse = nn.Sequential(nn.Conv2d(128, 96, 1), nn.GELU(), nn.Conv2d(96, 64, 1))

    def step(self, observed, previous, erased):
        prediction = torch.zeros_like(observed) if previous is None else self.predictor(previous)
        candidate = _map_conv(torch.cat((observed, prediction), dim=-1), self.fuse)
        return torch.where(erased[:, None, None, None, None], prediction, candidate)


def freeze_received(decoded, erased):
    previous = torch.full_like(decoded[:, 0], 0.5)
    frames = []
    for current, missing in zip(decoded.unbind(1), erased.unbind(1), strict=True):
        previous = torch.where(missing[:, None, None, None], previous, current)
        frames.append(previous)
    return torch.stack(frames, dim=1)


class FramewiseFreeze(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, video, trace, snr_db):
        return freeze_received(self.backbone(video, trace, snr_db)[0], trace.erased)


class FramewiseTemporal(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.rx = RxTemporalFilter()

    def forward(self, video, trace, snr_db):
        size = video.shape[-2:]
        latent = self.backbone.equalize_to_latent(
            transmit(self.backbone.encode(video), size, trace, self.backbone.cbr_divisor),
            size, trace.fading, trace.erased, snr_db,
        )
        states = []
        previous = None
        for index in range(video.shape[1]):
            current = self.rx.step(latent[:, index:index + 1], previous, trace.erased[:, index])
            states.append(current)
            previous = current
        return self.backbone.decode_latent(torch.cat(states, dim=1), size)


class PurePredictive(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.predictor = LatentPredictor()
        self.codec = ConditionalInnovation()

    def emit_symbols(self, video):
        latent = self.backbone.encode_latent(video)
        predictions = [torch.zeros_like(latent[:, :1])]
        for index in range(1, video.shape[1]):
            predictions.append(self.predictor(latent[:, index - 1:index]))
        prediction = torch.cat(predictions, dim=1)
        features = self.codec.encode(latent, prediction)
        return _stream_symbols(features, uses(video.shape[-2:], self.backbone.cbr_divisor))

    def _rollout(self, video, trace, snr_db, delta_count, anchor_count=0, anchor_mode=None):
        size = video.shape[-2:]
        batch, frames = video.shape[:2]
        latent = self.backbone.encode_latent(video)
        predictions = [torch.zeros_like(latent[:, :1])]
        for index in range(1, frames):
            predictions.append(self.predictor(latent[:, index - 1:index]))
        prediction = torch.cat(predictions, dim=1)
        delta_features = self.codec.encode(latent, prediction)
        delta_symbols = _stream_symbols(delta_features, delta_count)
        if anchor_count:
            anchor_features = self.anchor_encode(latent)
            anchor_symbols = _stream_symbols(anchor_features, anchor_count)
            symbols = torch.cat((delta_symbols, anchor_symbols), dim=2)
        else:
            symbols = delta_symbols
        received = transmit(symbols, size, trace, self.backbone.cbr_divisor)
        if anchor_count:
            delta_rx, anchor_rx = _split_trace(trace, delta_count)
            delta_values = _equalize(received[..., :delta_count, :], delta_rx.fading, delta_rx.erased, snr_db)
            anchor_values = _equalize(received[..., delta_count:, :], anchor_rx.fading, anchor_rx.erased, snr_db)
            rows, columns = self.backbone.latent_shape(size)
            delta_obs = _stream_latent(delta_values, rows, columns, delta_count)
            anchor_rows, anchor_columns = (rows + 1) // 2, (columns + 1) // 2
            anchor_obs = _stream_latent(anchor_values, anchor_rows, anchor_columns, anchor_count)
            anchor_obs = self.anchor_decode(anchor_obs, rows, columns)
        else:
            delta_obs = self.backbone.equalize_to_latent(received, size, trace.fading, trace.erased, snr_db)
            anchor_obs = None
        states = []
        kappas = []
        previous = None
        age = torch.zeros(batch, device=video.device)
        for index in range(frames):
            current_prediction = torch.zeros_like(delta_obs[:, index:index + 1]) if previous is None else self.predictor(previous)
            innovation = self.codec.decode(delta_obs[:, index:index + 1], current_prediction)
            erased = trace.erased[:, index]
            if anchor_obs is None:
                state = torch.where(erased[:, None, None, None, None], current_prediction, innovation)
                kappa = torch.zeros(batch, device=video.device)
            else:
                anchor = anchor_obs[:, index:index + 1]
                if anchor_mode == "fixed":
                    kappa = torch.full((batch,), self.anchor_weight, device=video.device)
                else:
                    gap = (innovation - anchor).abs().mean(dim=(1, 2, 3, 4))
                    uncertainty = (current_prediction - innovation).abs().mean(dim=(1, 2, 3, 4))
                    features = torch.stack((age / 8.0, gap, uncertainty), dim=1)
                    kappa = torch.sigmoid(self.gate(features)).squeeze(1)
                mixed = (1 - kappa[:, None, None, None, None]) * innovation + kappa[:, None, None, None, None] * anchor
                state = torch.where(erased[:, None, None, None, None], current_prediction, mixed)
            states.append(state)
            kappas.append(kappa)
            age = torch.where(erased, age + 1, torch.zeros_like(age))
            previous = state
        self.last_kappa = torch.stack(kappas, dim=1)
        return self.backbone.decode_latent(torch.cat(states, dim=1), size)

    def forward(self, video, trace, snr_db):
        count = uses(video.shape[-2:], self.backbone.cbr_divisor)
        return self._rollout(video, trace, snr_db, count)


class AnchorJSCC(nn.Module):
    def __init__(self, backbone, anchor_fraction=0.25, mode="fixed"):
        super().__init__()
        if not 0 < anchor_fraction < 1:
            raise ValueError("anchor_fraction must be in (0, 1)")
        self.backbone = backbone
        self.anchor_fraction = anchor_fraction
        self.mode = mode
        self.predictor = LatentPredictor()
        self.codec = ConditionalInnovation()
        self.anchor_encoder = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 1))
        self.anchor_decoder = nn.Sequential(nn.Conv2d(64, 64, 1), nn.GELU(), nn.Conv2d(64, 64, 1))
        self.gate = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
        self.anchor_weight = 0.25
        self.last_kappa = None

    def emit_symbols(self, video):
        latent = self.backbone.encode_latent(video)
        predictions = [torch.zeros_like(latent[:, :1])]
        for index in range(1, video.shape[1]):
            predictions.append(self.predictor(latent[:, index - 1:index]))
        prediction = torch.cat(predictions, dim=1)
        total = uses(video.shape[-2:], self.backbone.cbr_divisor)
        anchor_count = max(1, round(total * self.anchor_fraction))
        delta_count = total - anchor_count
        delta = _stream_symbols(self.codec.encode(latent, prediction), delta_count)
        anchor = _stream_symbols(self.anchor_encode(latent), anchor_count)
        return torch.cat((delta, anchor), dim=2)


    def anchor_encode(self, latent):
        batch, frames = latent.shape[:2]
        coarse = F.avg_pool2d(_nchw(latent), 2, 2, ceil_mode=True)
        return _btchw(self.anchor_encoder(coarse), batch, frames)

    def anchor_decode(self, latent, rows, columns):
        batch, frames = latent.shape[:2]
        expanded = F.interpolate(_nchw(latent), size=(rows, columns), mode="bilinear", align_corners=False)
        return _btchw(self.anchor_decoder(expanded), batch, frames)

    def forward(self, video, trace, snr_db):
        total = uses(video.shape[-2:], self.backbone.cbr_divisor)
        anchor_count = max(1, round(total * self.anchor_fraction))
        delta_count = total - anchor_count
        if delta_count <= 0:
            raise ValueError("Anchor stream consumed the complete budget")
        rollout = PurePredictive._rollout
        return rollout(self, video, trace, snr_db, delta_count, anchor_count, self.mode)


def make_method(name, backbone):
    if name == "Framewise-Freeze":
        return FramewiseFreeze(backbone)
    if name == "Framewise+Rx-Temporal":
        return FramewiseTemporal(backbone)
    if name == "Pure-Predictive":
        return PurePredictive(backbone)
    if name == "AnchorJSCC-Fixed":
        return AnchorJSCC(backbone, mode="fixed")
    if name == "AnchorJSCC-AgeGate":
        return AnchorJSCC(backbone, mode="age")
    raise KeyError(name)


def trace_for(video, seed, snr_db, rate, length, cbr_divisor):
    return draw_trace(video.shape[0], video.shape[1], video.shape[-2:], seed=seed, snr_db=snr_db,
                      rate=rate, length=length, cbr_divisor=cbr_divisor, kind="awgn", device=video.device)
