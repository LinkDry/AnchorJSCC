"""Equal-size synthesis and one-shot receiver interventions."""
import torch
from torch import nn
from torch.nn import functional as F

from .compensated import Compensated, parse
from .lowband import coarse, expand, recover
from .shared import DriftSensor, Projection


def calibrator():
    head = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 2, 1))
    nn.init.normal_(head[-1].weight, std=.01)
    nn.init.zeros_(head[-1].bias)
    return head


class SoftSynth(Compensated):
    def __init__(self, backbone):
        super().__init__(backbone, control_stride=2, soft_trust=True)
        self.projection = Projection()
        self.calibration = calibrator()

    def synthesize(self, tokens, kept, values, size):
        batch, rows, cols, _ = tokens.shape
        local = tokens.reshape(batch, rows, cols, 3, 4).mean(-1).permute(0, 3, 1, 2)
        gain, bias = self.calibration(local).float().chunk(2, 1)
        context = self.projection.analysis(local).float()
        context = .5 + .5 * ((1 + gain.tanh()) * context + bias).tanh()
        return self.projection(tokens, kept, context)


class OneShot(DriftSensor):
    def __init__(self, backbone):
        super().__init__(backbone, shared=True)
        self.calibration = calibrator()

    def candidate(self, decoded, previous, header):
        flow, gain = header
        aligned = self.reference(previous, flow)
        return .5 + .68 * (aligned - .5) + (decoded - .5) / gain, aligned

    def controls(self, image, aligned, anchor, first):
        shape = anchor.shape[-2:]
        low = coarse(image, shape)
        gap = anchor - low
        evidence = F.avg_pool2d(gap.square(), 3, 1, 1, count_include_pad=False)
        features = torch.cat((gap.abs(), evidence.sqrt(), (low - coarse(aligned, shape)).abs()), 1)
        reliability, amplitude = self.calibration(8 * features).float().chunk(2, 1)
        floor = .002 + .008 * torch.sigmoid(reliability)
        weight = first * (1 - floor / (evidence + 1e-8)).clamp(0, .95)
        size = image.shape[-2:]
        correction = expand(weight * (.25 + .75 * amplitude.sigmoid()) * gap, size)
        strength = expand(weight, size)
        smooth = expand(F.adaptive_avg_pool2d(aligned, shape), size)
        texture = .52 * strength * (aligned - smooth)
        target = image - texture
        return correction, strength, texture, target

    def finish(self, image, aligned, controls, struct, decay):
        correction, strength, texture, target = controls
        if struct:
            image = image + correction
        if decay:
            image = image - texture
            aligned = aligned + strength * (target - aligned)
        return (image + self.detail(image, aligned)).clamp(0, 1)

    def reconstruct(self, decoded, previous, header, anchor, confidence=None):
        image, aligned = self.candidate(decoded, previous, header)
        if confidence is None:
            return (image + self.detail(image, aligned)).clamp(0, 1)
        maps = self.controls(image, aligned, anchor, (confidence == 1).float())
        return self.finish(image, aligned, maps, True, True)

    def factorial(self, decoded, anchors, values, erased, size):
        """Time-major replay; Full computes maps once before any switch is applied."""
        cells = ((False, False), (True, False), (False, True), (True, True))
        previous = [decoded.new_full((len(values), 3, *size), .5)] * 4
        results = [[] for _ in cells]
        prior_loss = torch.zeros_like(erased[:, 0])
        for index, payload in enumerate(decoded.unbind(1)):
            header = parse(values[:, index], size, self.control_stride)
            lost = erased[:, index]
            first = (prior_loss & ~lost)[:, None, None, None].float()
            candidates = [self.candidate(payload, state, header) for state in previous]
            maps = self.controls(*candidates[-1], anchors[:, index], first)
            for cell, switches in enumerate(cells):
                updated = self.finish(*candidates[cell], maps, *switches)
                previous[cell] = torch.where(lost[:, None, None, None], previous[cell], updated)
                results[cell].append(previous[cell])
            prior_loss = lost
        return [torch.stack(frames, 1) for frames in results]
