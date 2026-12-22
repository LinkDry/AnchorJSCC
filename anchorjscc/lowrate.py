"""Six complex slots per token. No source history enters the receiver."""
import torch
from torch import nn
from torch.nn import functional as F

from .channel import normalize, transmit, uses
from .methods import _equalize, _map_conv, freeze_received
from .temporal import NAMES, pack, unpack


def residual_head(inputs):
    layers = nn.Sequential(nn.Conv2d(inputs, 64, 3, padding=1), nn.GELU(),
                           nn.Conv2d(64, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 12, 1))
    nn.init.zeros_(layers[-1].weight)
    nn.init.zeros_(layers[-1].bias)
    return layers


class LocalContext(nn.Module):
    """One query per token, nine spatial keys from the previous decoded state."""

    def __init__(self):
        super().__init__()
        self.query = nn.Conv2d(24, 12, 3, padding=1)
        self.key = nn.Conv2d(12, 12, 1)
        self.position = nn.Parameter(torch.tensor([0., 0., 0., 0., 2., 0., 0., 0., 0.]))

    def forward(self, observed, previous):
        query = self.query(torch.cat((observed, previous), 1)).float()
        pairs = torch.cat((self.key(previous).float(), previous), 1)
        patches = F.unfold(F.pad(pairs, (1, 1, 1, 1), mode='replicate'), 3)
        keys, values = patches.reshape(*pairs.shape[:2], 9, *pairs.shape[-2:]).chunk(2, 1)
        logits = (query.unsqueeze(2) * keys).sum(1) / 12**.5
        weights = (logits + self.position[None, :, None, None]).softmax(1)
        return (weights.unsqueeze(1) * values).sum(2)


class LowRate(nn.Module):
    def __init__(self, backbone, name):
        super().__init__()
        if not backbone.stable or backbone.cbr_divisor != 128 or name not in NAMES[:3]:
            raise ValueError('Expected a stable 1/128 model')
        self.backbone = backbone
        self.name = name
        self.predictive = name == NAMES[2]
        if self.predictive:
            self.modulator = residual_head(24)
        if name != NAMES[0]:
            self.context = LocalContext()
            self.fusion = residual_head(48)

    def encode_features(self, latent, size, *, mask_history=False):
        if not self.predictive:
            return self.backbone.latent_to_symbols(latent, size)
        compact = latent[..., :12].float()
        current = normalize(compact.reshape(*compact.shape[:2], -1, 2)).reshape_as(compact)
        previous = torch.cat((torch.zeros_like(current[:, :1]), current[:, :-1]), 1)
        if mask_history:
            previous = torch.zeros_like(previous)
        residual = current - .72 * previous
        gain = _map_conv(torch.cat((residual, previous), -1), self.modulator).float()
        innovation = residual * (1 + .75 * gain.tanh())
        return pack(innovation, uses(size, 128))

    def emit(self, video):
        return self.encode_features(self.backbone.encode_latent(video), video.shape[-2:])

    def receive(self, values, size, erased):
        rows, cols = self.backbone.latent_shape(size)
        observed = unpack(values, rows, cols, 12)
        if self.name == NAMES[0]:
            return observed
        states = []
        previous = torch.zeros_like(observed[:, 0]).permute(0, 3, 1, 2)
        for index, frame in enumerate(observed.unbind(1)):
            sample = frame.permute(0, 3, 1, 2)
            matched = self.context(sample, previous)
            base = .72 * previous + .55 * sample if self.predictive and index else sample
            correction = self.fusion(torch.cat((sample, previous, matched, base - matched), 1))
            updated = base + correction.float()
            previous = torch.where(erased[:, index, None, None, None], previous, updated)
            states.append(previous.permute(0, 2, 3, 1))
        return torch.stack(states, 1)

    def decode(self, states, size):
        return self.backbone.decode_latent(F.pad(states, (0, 52)), size)

    def forward(self, video, trace, snr_db=10):
        size = video.shape[-2:]
        symbols = self.emit(video)
        received = transmit(symbols, size, trace, 128)
        values = _equalize(received, trace.fading, trace.erased, snr_db)
        output = self.decode(self.receive(values, size, trace.erased), size)
        if self.name == NAMES[0]:
            output = freeze_received(output, trace.erased)
        return output, symbols
