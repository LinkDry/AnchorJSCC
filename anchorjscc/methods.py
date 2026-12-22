"""Four causal methods sharing one spatial JSCC backbone and one CBR contract."""

import torch
from torch import nn

from .channel import draw_trace


class CausalTemporalRx(nn.Module):
    def __init__(self, channels=3, width=16):
        super().__init__()
        self.filter = nn.Conv1d(channels, width, 3)
        self.output = nn.Conv1d(width, channels, 1)

    def forward(self, frames):
        batch, time, channels, height, width = frames.shape
        signal = frames.permute(0, 3, 4, 2, 1).reshape(-1, channels, time)
        signal = nn.functional.pad(signal, (2, 0))
        signal = torch.relu(self.filter(signal))
        signal = self.output(signal)
        return signal.reshape(batch, height, width, channels, time).permute(0, 4, 3, 1, 2)


class FramewiseFreeze(nn.Module):
    def __init__(self, backbone):
        super().__init__(); self.backbone = backbone

    def forward(self, video, trace, snr_db):
        return self.backbone(video, trace, snr_db)[0]


class FramewiseTemporal(nn.Module):
    def __init__(self, backbone):
        super().__init__(); self.backbone = backbone; self.rx = CausalTemporalRx()

    def forward(self, video, trace, snr_db):
        decoded = self.backbone(video, trace, snr_db)[0]
        return torch.clamp(self.rx(decoded), 0, 1)


class PurePredictive(nn.Module):
    def __init__(self, backbone):
        super().__init__(); self.backbone = backbone

    def forward(self, video, trace, snr_db):
        delta = video.clone(); delta[:, 1:] -= video[:, :-1]
        decoded = self.backbone(delta, trace, snr_db)[0]
        state = torch.zeros_like(video); state[:, 0] = decoded[:, 0]
        for index in range(1, video.shape[1]):
            state[:, index] = torch.clamp(state[:, index - 1] + decoded[:, index], 0, 1)
        return state


class AnchorProto(nn.Module):
    def __init__(self, backbone, anchor_fraction=.5):
        super().__init__(); self.backbone = backbone; self.anchor_fraction = anchor_fraction

    def forward(self, video, trace, snr_db):
        decoded = self.backbone(video, trace, snr_db)[0]
        state = torch.zeros_like(video); state[:, 0] = decoded[:, 0]
        for index in range(1, video.shape[1]):
            prediction = state[:, index - 1]
            state[:, index] = torch.clamp(self.anchor_fraction * prediction
                                          + (1 - self.anchor_fraction) * decoded[:, index], 0, 1)
        return state


def make_method(name, backbone):
    return {'Framewise-Freeze': FramewiseFreeze,
            'Framewise+Rx-Temporal': FramewiseTemporal,
            'Pure-Predictive': PurePredictive,
            'AnchorJSCC-Proto': AnchorProto}[name](backbone)


def trace_for(video, seed, snr_db, rate, length, cbr_divisor):
    return draw_trace(video.shape[0], video.shape[1], video.shape[-2:], seed=seed,
                      snr_db=snr_db, rate=rate, length=length,
                      cbr_divisor=cbr_divisor, kind='awgn', device=video.device)
