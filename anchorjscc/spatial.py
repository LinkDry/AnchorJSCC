"""Fixed-budget SwinJSCC spatial backbone. No temporal state or channel inputs at TX."""

import torch
from torch import nn
from torch.nn import functional as functional
from torchvision.models.swin_transformer import PatchMerging, SwinTransformerBlock

from .channel import normalize, transmit, uses


PRESETS = {'small': (48, (2, 2, 2, 2)), 'base': (64, (2, 2, 6, 2))}


def stage(width, depth):
    return nn.Sequential(*(SwinTransformerBlock(width, width // 16, [8, 8],
                                                [4, 4] if index % 2 else [0, 0])
                           for index in range(depth)))


class Expand(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output * 4))

    def forward(self, features):
        channels = self.project(features).permute(0, 3, 1, 2)
        return functional.pixel_shuffle(channels, 2).permute(0, 2, 3, 1)


def layout(size, device, cbr_divisor=24):
    height, width = size
    rows, columns = (height + 15) // 16, (width + 15) // 16
    count = uses(size, cbr_divisor)
    capacity = rows * columns * 32
    keep = torch.arange(count, device=device) * capacity // count
    return rows, columns, keep


class SwinJSCC(nn.Module):
    def __init__(self, preset='small', cbr_divisor=24):
        super().__init__()
        width, depths = PRESETS[preset]
        self.cbr_divisor = cbr_divisor
        self.patch = nn.Conv2d(3, width, 2, 2)
        encoder = [nn.LayerNorm(width)]
        decoder = []
        for index, depth in enumerate(depths):
            channels = width * 2**index
            if index:
                encoder.append(PatchMerging(channels // 2))
            encoder.append(stage(channels, depth))
            decoder = [stage(channels, depth), Expand(channels, channels // 2 if index else 3)] + decoder
        self.encoder = nn.Sequential(*encoder, nn.LayerNorm(channels), nn.Linear(channels, 64))
        self.decoder = nn.Sequential(nn.Linear(64, channels), *decoder)

    def encode(self, video):
        batch, frames, channels, height, width = video.shape
        if channels != 3:
            raise ValueError('Expected RGB video')
        rows, columns, keep = layout((height, width), video.device, self.cbr_divisor)
        padded = functional.pad(video.flatten(0, 1), (0, columns * 16 - width, 0, rows * 16 - height),
                                mode='replicate')
        features = self.encoder(self.patch(padded).permute(0, 2, 3, 1))
        symbols = features.reshape(batch, frames, -1, 2).index_select(2, keep)
        return normalize(symbols)

    def decode(self, received, size, fading, erased, snr_db):
        batch, frames = received.shape[:2]
        height, width = size
        rows, columns, keep = layout(size, received.device, self.cbr_divisor)
        with torch.autocast(device_type=received.device.type, enabled=False):
            equalizer = fading.conj() / (fading.abs().square() + 10 ** (-snr_db / 10))
            iq = torch.view_as_real(torch.view_as_complex(received.contiguous()) * equalizer)
            restored = iq.new_zeros(batch, frames, rows * columns * 32, 2).index_copy(2, keep, iq)
        image = self.decoder(restored.reshape(batch * frames, rows, columns, 64)).sigmoid()
        image = image[:, :height, :width].permute(0, 3, 1, 2).reshape(batch, frames, 3, height, width)
        return image.masked_fill(erased[..., None, None, None], 0.)

    def forward(self, video, trace, snr_db):
        size = video.shape[-2:]
        symbols = self.encode(video)
        received = transmit(symbols, size, trace, self.cbr_divisor)
        return self.decode(received, size, trace.fading, trace.erased, snr_db), symbols
