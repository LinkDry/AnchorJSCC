"""Fixed-budget SwinJSCC spatial backbone with explicit latent/symbol APIs."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.swin_transformer import PatchMerging, SwinTransformerBlock

from .channel import normalize, transmit, uses

PRESETS = {"small": (48, (2, 2, 2, 2)), "base": (64, (2, 2, 6, 2))}


def stage(width, depth):
    return nn.Sequential(
        *(SwinTransformerBlock(width, width // 16, [8, 8], [4, 4] if index % 2 else [0, 0])
          for index in range(depth))
    )


class Expand(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, output * 4))

    def forward(self, features):
        channels = self.project(features).permute(0, 3, 1, 2)
        return F.pixel_shuffle(channels, 2).permute(0, 2, 3, 1)


def layout(size, device, cbr_divisor=24, *, aligned=False):
    height, width = size
    rows, columns = (height + 15) // 16, (width + 15) // 16
    count = uses(size, cbr_divisor)
    capacity = rows * columns * 32
    if aligned and cbr_divisor == 128:
        compact = torch.arange(count, device=device) * (rows * columns * 6) // count
        return rows, columns, compact // 6 * 32 + compact % 6
    if aligned and cbr_divisor == 48:
        keep = torch.arange(count, device=device) * (capacity // 2) // count
        return rows, columns, keep * 2
    keep = torch.arange(count, device=device) * capacity // count
    return rows, columns, keep


def coarse_layout(rows, columns, count, device):
    capacity = rows * columns * 32
    keep = torch.arange(count, device=device) * capacity // count
    return keep


class SwinJSCC(nn.Module):
    def __init__(self, preset="small", cbr_divisor=24, *, stable=False):
        super().__init__()
        width, depths = PRESETS[preset]
        self.preset = preset
        self.cbr_divisor = cbr_divisor
        self.latent_channels = 64
        self.stable = stable
        self.patch = nn.Conv2d(3, width, 2, 2)
        encoder = [nn.LayerNorm(width)]
        decoder = []
        for index, depth in enumerate(depths):
            channels = width * 2**index
            if index:
                encoder.append(PatchMerging(channels // 2))
            encoder.append(stage(channels, depth))
            decoder = [stage(channels, depth), Expand(channels, channels // 2 if index else 3)] + decoder
        self.encoder = nn.Sequential(*encoder, nn.LayerNorm(channels), nn.Linear(channels, self.latent_channels))
        self.decoder = nn.Sequential(nn.Linear(self.latent_channels, channels), *decoder)
        if stable:
            for block in self.modules():
                if isinstance(block, SwinTransformerBlock):
                    for layer in (block.attn.proj, block.mlp[3]):
                        nn.init.zeros_(layer.bias)
                        with torch.no_grad():
                            layer.weight.mul_(0.1)

    def latent_shape(self, size):
        height, width = size
        return (height + 15) // 16, (width + 15) // 16

    def encode_latent(self, video):
        batch, frames, channels, height, width = video.shape
        if channels != 3:
            raise ValueError("Expected RGB video")
        rows, columns = self.latent_shape((height, width))
        padded = F.pad(video.flatten(0, 1), (0, columns * 16 - width, 0, rows * 16 - height), mode="replicate")
        if self.stable:
            padded = (padded - 0.5) * 2
        features = self.encoder(self.patch(padded).permute(0, 2, 3, 1))
        return features.reshape(batch, frames, rows, columns, self.latent_channels)

    def latent_to_symbols(self, latent, size=None):
        if latent.ndim != 5 or latent.shape[-1] != self.latent_channels:
            raise ValueError("Expected [batch, time, latent height, latent width, 64]")
        if size is None:
            size = (latent.shape[2] * 16, latent.shape[3] * 16)
        _, _, keep = layout(size, latent.device, self.cbr_divisor, aligned=self.stable)
        raw = latent.reshape(latent.shape[0], latent.shape[1], -1, 2)
        if keep.numel() > raw.shape[2]:
            raise ValueError("Latent grid cannot satisfy the requested CBR")
        return normalize(raw.index_select(2, keep))

    def symbols_to_latent(self, symbols, size):
        if symbols.ndim != 4:
            raise ValueError("Expected [batch, time, complex slots, I/Q]")
        rows, columns, keep = layout(size, symbols.device, self.cbr_divisor, aligned=self.stable)
        expected = uses(size, self.cbr_divisor)
        if symbols.shape[2] != expected or symbols.shape[-1] != 2:
            raise ValueError("Unexpected symbol slot count")
        target = symbols.new_zeros(*symbols.shape[:2], rows * columns * 32, 2)
        target.index_copy_(2, keep, symbols)
        return target.reshape(*symbols.shape[:2], rows, columns, self.latent_channels)

    def equalize_to_latent(self, received, size, fading, erased, snr_db):
        with torch.autocast(device_type=received.device.type, enabled=False):
            equalizer = fading.conj() / (fading.abs().square() + 10 ** (-snr_db / 10))
            iq = torch.view_as_real(torch.view_as_complex(received.contiguous()) * equalizer)
            iq = iq.masked_fill(erased[..., None, None], 0)
        return self.symbols_to_latent(iq, size)

    def decode_latent(self, latent, size):
        batch, frames = latent.shape[:2]
        height, width = size
        image = self.decoder(latent.reshape(batch * frames, latent.shape[2], latent.shape[3], self.latent_channels)).sigmoid()
        image = image[:, :height, :width].permute(0, 3, 1, 2)
        return image.reshape(batch, frames, 3, height, width)

    def decode(self, received, size, fading, erased, snr_db):
        latent = self.equalize_to_latent(received, size, fading, erased, snr_db)
        return self.decode_latent(latent, size)

    def encode(self, video):
        return self.latent_to_symbols(self.encode_latent(video), video.shape[-2:])

    def forward(self, video, trace, snr_db):
        size = video.shape[-2:]
        symbols = self.encode(video)
        received = transmit(symbols, size, trace, self.cbr_divisor)
        return self.decode(received, size, trace.fading, trace.erased, snr_db), symbols
