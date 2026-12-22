"""Residual adapters on the trained 16 complex slots/token, CBR 1/48."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .channel import normalize, transmit, uses
from .methods import _equalize, _map_conv, _nchw, _btchw, freeze_received

NAMES = ('Framewise-Freeze', 'Framewise+Rx-Temporal', 'Pure-Predictive',
         'AnchorJSCC-Fixed', 'AnchorJSCC-AgeGate')


def adapter(channels, output=32):
    net = nn.Sequential(nn.Conv2d(channels, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, output, 1))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    return net


def slots(count, capacity, device):
    if not 0 < count <= capacity:
        raise ValueError('Invalid stream allocation')
    return torch.arange(count, device=device) * capacity // count


def pack(features, count):
    raw = features.reshape(*features.shape[:2], -1, 2)
    return normalize(raw.index_select(2, slots(count, raw.shape[2], raw.device)))


def unpack(symbols, height, width, channels):
    capacity = height * width * channels // 2
    raw = symbols.new_zeros(*symbols.shape[:2], capacity, 2)
    raw.index_copy_(2, slots(symbols.shape[2], capacity, symbols.device), symbols)
    return raw.reshape(*symbols.shape[:2], height, width, channels)


class Temporal(nn.Module):
    def __init__(self, backbone, name):
        super().__init__()
        if not backbone.stable or backbone.cbr_divisor != 48 or name not in NAMES:
            raise ValueError('Expected a round-5 model')
        self.name = name
        self.backbone = backbone
        self.anchor = name in NAMES[3:]
        self.predictive = name in NAMES[2:]
        if name != NAMES[0]:
            self.predictor = adapter(32)
            self.combine = adapter(96)
        if self.predictive:
            self.condition = adapter(96)
        if self.anchor:
            self.coarse_tx = adapter(32)
            self.coarse_rx = adapter(32)
            self.gate = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
            self.slope = nn.Parameter(torch.tensor(0.))

    def predict(self, state):
        return state + _map_conv(state, self.predictor)

    def emit(self, video):
        return self.encode_features(self.backbone.encode_latent(video), video.shape[-2:])

    def encode_features(self, latent, size, *, mask_history=False):
        if not self.predictive:
            return self.backbone.latent_to_symbols(latent, size)
        current = latent.unflatten(-1, (32,2))[..., ::2, :].flatten(-2).float()
        current = normalize(current.reshape(*current.shape[:2], -1, 2)).reshape_as(current)
        history = torch.zeros_like(current[:, :1])
        if current.shape[1] > 1:
            history = torch.cat((history, self.predict(current[:, :-1])), 1)
        if mask_history:
            history = torch.zeros_like(history)
        features = torch.cat((current, history, current-history), -1)
        innovation = current + _map_conv(features, self.condition)
        count = uses(size, 48)
        if not self.anchor:
            return pack(innovation, count)
        coarse = _btchw(F.avg_pool2d(_nchw(current), 2, ceil_mode=True), *current.shape[:2])
        coarse = coarse + _map_conv(coarse, self.coarse_tx)
        anchors = count // 4
        return torch.cat((pack(innovation[..., :24], count-anchors), pack(coarse, anchors)), 2)

    def receive(self, values, size, erased, *, mask_age=False):
        rows, cols = self.backbone.latent_shape(size)
        batch, frames, count = values.shape[:3]
        if self.anchor:
            cut = count - count//4
            observed = F.pad(unpack(values[:,:,:cut], rows, cols, 24), (0,8))
            coarse = unpack(values[:,:,cut:], (rows+1)//2, (cols+1)//2, 32)
            coarse = coarse + _map_conv(coarse, self.coarse_rx)
            anchor = _btchw(F.interpolate(_nchw(coarse), size=(rows,cols), mode='bilinear',
                                         align_corners=False), batch, frames)
        else:
            observed = unpack(values, rows, cols, 32)
        if self.name == NAMES[0]:
            return observed, None
        age = values.new_zeros(batch)
        previous = torch.zeros_like(observed[:,:1])
        states, gates = [], []
        for index in range(frames):
            prediction = self.predict(previous) if index else previous
            obs = observed[:,index:index+1]
            features = torch.cat((obs, prediction, obs-prediction), -1)
            candidate = obs + _map_conv(features, self.combine)
            if self.anchor:
                blind = anchor[:,index:index+1]
                weight = torch.full_like(age, .25)
                if self.name == NAMES[4]:
                    gap = (candidate-blind).abs().flatten(1).mean(1)
                    uncertainty = (prediction-candidate).abs().flatten(1).mean(1)
                    signal = torch.zeros_like(age) if mask_age else torch.log1p(age)
                    correction = self.gate(torch.stack((signal,gap,uncertainty), 1)).float().flatten()
                    weight = torch.sigmoid(-math.log(3) + F.softplus(self.slope)*signal + correction)
                candidate = torch.lerp(candidate, blind, weight[:,None,None,None,None])
                gates.append(weight)
            lost = erased[:,index]
            previous = torch.where(lost[:,None,None,None,None], prediction, candidate)
            age = (age + 1) * lost
            states.append(previous)
        return torch.cat(states, 1), torch.stack(gates,1) if gates else None

    def decode(self, states, size):
        pairs = states.unflatten(-1, (16,2))
        latent = F.pad(pairs, (0,2)).flatten(-2)
        return self.backbone.decode_latent(latent, size).float()

    def forward(self, video, trace, snr_db=10):
        size = video.shape[-2:]
        symbols = self.emit(video)
        received = transmit(symbols, size, trace, 48)
        values = _equalize(received, trace.fading, trace.erased, snr_db)
        state, gate = self.receive(values, size, trace.erased)
        decoded = self.decode(state, size)
        if self.name == NAMES[0]:
            decoded = freeze_received(decoded, trace.erased)
        return decoded, gate
