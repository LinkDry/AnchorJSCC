"""History-free projection and receiver-only attenuation, without pixel anchoring."""
import torch
from torch import nn
from torch.nn import functional as F

from .channel import normalize
from .lowband import LowBand, coarse, expand, grid, recover


class Projection(nn.Module):
    def __init__(self):
        super().__init__()
        self.analysis = nn.Sequential(nn.Conv2d(3, 12, 3, padding=1), nn.GELU(), nn.Conv2d(12, 1, 1))
        self.synthesis = nn.Sequential(nn.Conv2d(19, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 12, 1))
        for branch in (self.analysis, self.synthesis):
            nn.init.normal_(branch[-1].weight, std=.005)
            nn.init.zeros_(branch[-1].bias)

    def encode(self, frame, count):
        rgb = F.adaptive_avg_pool2d(frame.float(), grid(frame.shape[-2:], count)) - .5
        feature = rgb.mean(1, keepdim=True) + .1 * self.analysis(rgb).float().tanh()
        raw = feature.flatten(1)
        return normalize(F.pad(raw, (0, 2*count - raw.shape[1]), value=.25).reshape(len(frame), count, 2))

    def forward(self, tokens, kept, anchor):
        batch, rows, cols, _ = tokens.shape
        mask = tokens.new_zeros(rows * cols * 6).index_fill_(0, kept, 1.)
        mask = mask.view(1, rows, cols, 6).permute(0, 3, 1, 2).expand(batch, -1, -1, -1)
        payload = tokens.permute(0, 3, 1, 2)
        context = expand(anchor - .5, (rows, cols))
        inputs = torch.cat((payload, mask, context), 1)
        adjustment = self.synthesis(inputs).float() * (1 - .9 * mask.repeat_interleave(2, 1))
        return tokens + adjustment.permute(0, 2, 3, 1)


class DriftSensor(LowBand):
    def __init__(self, backbone, *, shared):
        super().__init__(backbone, 1/96)
        self.projection = Projection() if shared else None
        self.use_context = True
        self.first_only = False

    def project(self, frame, anchors):
        if self.projection is None:
            return super().project(frame, anchors)
        return self.projection.encode(frame, anchors)

    def synthesize(self, tokens, kept, values, size):
        if self.projection is None:
            return tokens
        count = self.stream_layout(size)[-1]
        structure = recover(values[:, -count:], size)
        if not self.use_context:
            structure = torch.full_like(structure, .5)
        return self.projection(tokens, kept, structure)

    def base(self, aligned, anchor):
        return .5 + .68 * (aligned - .5)

    @staticmethod
    def attenuation(image, anchor, confidence):
        gap = anchor - coarse(image, anchor.shape[-2:])
        evidence = F.avg_pool2d(gap.square(), 3, 1, 1, count_include_pad=False)
        strength = confidence.square() * (1 - .006 / (evidence + 1e-8)).clamp(0, .95)
        return expand(strength, image.shape[-2:])

    def reconstruct(self, decoded, previous, header, anchor, confidence=None):
        flow, gain = header
        aligned = self.reference(previous, flow)
        image = self.base(aligned, anchor) + (decoded - .5) / gain
        if confidence is not None and self.adaptive:
            strength = self.attenuation(image, anchor, confidence)
            smooth = expand(F.adaptive_avg_pool2d(aligned, anchor.shape[-2:]), image.shape[-2:])
            if self.first_only:
                gap = anchor - coarse(image, anchor.shape[-2:])
                image = image + .35 * strength * (confidence == 1.) * expand(gap, image.shape[-2:])
            image = image - .52 * strength * (aligned - smooth)
            aligned = aligned + strength * (image - aligned)
        return (image + self.detail(image, aligned)).clamp(0, 1)
