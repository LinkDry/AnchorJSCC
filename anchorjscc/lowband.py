"""Current-frame luminance anchors and a complementary SoftTrust innovation."""
import math

import torch
from torch.nn import functional as F

from .channel import normalize
from .compensated import Compensated, allocation, control, estimate, parse


def grid(size, anchors):
    samples = 2 * anchors - max(2, anchors // 8)
    if samples < 1:
        raise ValueError('Insufficient anchor budget')
    rows = max(1, min(samples, round(math.sqrt(samples * size[0] / size[1]))))
    return rows, samples // rows


def coarse(image, shape):
    return F.adaptive_avg_pool2d(image.float().mean(1, keepdim=True), shape)


def expand(samples, size):
    return F.interpolate(samples, size=size, mode='bilinear', align_corners=False)


def blind(frame, anchors):
    samples = coarse(frame, grid(frame.shape[-2:], anchors)).flatten(1) - .5
    pilots = 2 * anchors - samples.shape[1]
    raw = F.pad(samples, (0, pilots), value=.25)
    return normalize(raw.reshape(len(frame), anchors, 2))


def recover(symbols, size):
    rows, cols = grid(size, symbols.shape[1])
    signal, pilots = symbols.flatten(1).split([rows * cols, 2 * symbols.shape[1] - rows * cols], 1)
    scale = .25 / pilots.mean(1, keepdim=True).clamp_min(.2)
    return (.5 + signal * scale).reshape(-1, 1, rows, cols).clamp(0, 1)


class LowBand(Compensated):
    def __init__(self, backbone, fraction, *, adaptive=True):
        super().__init__(backbone, control_stride=2, soft_trust=True)
        if fraction not in (1 / 96, 1 / 48, 1 / 24, 1 / 12, 1 / 8):
            raise ValueError('Unknown anchor rate')
        self.fraction = fraction
        self.adaptive = adaptive

    def stream_layout(self, size):
        _, _, side, count = allocation(size, self.control_stride)
        anchors = round(count * self.fraction)
        grid(size, anchors)
        return count, side, count - side - anchors, anchors

    def base(self, aligned, anchor):
        prediction = .5 + .68 * (aligned - .5)
        low = coarse(prediction, anchor.shape[-2:])
        return prediction + .14 * expand(anchor - low, prediction.shape[-2:])

    def reconstruct(self, decoded, previous, header, anchor, confidence=None):
        flow, gain = header
        aligned = self.reference(previous, flow)
        image = self.base(aligned, anchor) + (decoded - .5) / gain
        image = image + self.detail(image, aligned)
        if confidence is not None and self.adaptive:
            gap = anchor - coarse(image, anchor.shape[-2:])
            evidence = F.avg_pool2d(gap.square(), 3, 1, 1, count_include_pad=False)
            weight = confidence * (1 - .004 / (evidence + 1e-8)).clamp(0, .85)
            image = image + expand(weight * gap, image.shape[-2:])
        return image.clamp(0, 1)

    def project(self, frame, anchors):
        return blind(frame, anchors)

    def emit(self, video):
        size = video.shape[-2:]
        count, side, payload, anchors = self.stream_layout(size)
        power = (count - self.control_energy * side) / (count - side)
        rows, cols = allocation(size, self.control_stride)[:2]
        previous = torch.full_like(video[:, 0], .5)
        streams = []
        for index, frame in enumerate(video.unbind(1)):
            flow = estimate(frame, previous, self.control_stride) if index else frame.new_zeros(len(frame), rows, cols, 2)
            signal = self.project(frame, anchors) * math.sqrt(power)
            anchor = recover(signal, size)
            residual = frame - self.base(self.reference(previous, flow), anchor)
            rms = residual.square().mean((1, 2, 3)).sqrt().clamp_min(.01)
            scale = (32 * torch.log2(.19 / rms)).round().clamp(0, 63)
            header = control(flow, scale, self.control_amplitude)
            gain = 2 ** (scale[:, None, None, None] / 32)
            innovation = self.payload(.5 + residual * gain, side, payload, power * payload)
            packet = torch.cat((header, innovation, signal), 1)
            streams.append(packet)
            with torch.no_grad():
                decoded = self.spatial(packet, size, side=side, payload_count=payload, payload_energy=power * payload)
                previous = self.reconstruct(decoded, previous, parse(header, size, self.control_stride), anchor)
        return torch.stack(streams, 1)

    def unpack(self, values, size):
        count, side, payload, anchors = self.stream_layout(size)
        power = (count - self.control_energy * side) / (count - side)
        decoded = self.spatial(values, size, side=side, payload_count=payload, payload_energy=power * payload)
        return decoded, recover(values[:, -anchors:], size)

    def rollout(self, decoded, anchors, values, erased, size):
        previous = decoded.new_full((len(values), 3, *size), .5)
        confidence = decoded.new_zeros(len(values), 1, 1, 1)
        outputs = []
        for index, image in enumerate(decoded.unbind(1)):
            header = parse(values[:, index], size, self.control_stride)
            candidate = self.reconstruct(image, previous, header, anchors[:, index], confidence)
            lost = erased[:, index, None, None, None]
            previous = torch.where(lost, previous, candidate)
            confidence = torch.where(lost, 1., .55 * confidence)
            outputs.append(previous)
        return torch.stack(outputs, 1)

    def receive(self, values, erased, size):
        groups = [self.unpack(part, size) for part in values.flatten(0, 1).split(8)]
        decoded, anchors = [torch.cat(parts).unflatten(0, erased.shape) for parts in zip(*groups)]
        return self.rollout(decoded, anchors, values, erased, size)


class SensorReset(LowBand):
    """Dual-use coarse projection. Only the receiver may reset stale history."""

    def base(self, aligned, anchor):
        prediction = .5 + .68 * (aligned - .5)
        gap = anchor - coarse(prediction, anchor.shape[-2:])
        return prediction + .02 * expand(gap, aligned.shape[-2:])

    @staticmethod
    def reset(image, aligned, anchor, confidence, *, cut_history=True):
        size = image.shape[-2:]
        shape = anchor.shape[-2:]
        gap = anchor - coarse(image, shape)
        evidence = F.avg_pool2d(gap.square(), 3, 1, 1, count_include_pad=False)
        weight = confidence * (1 - .004 / (evidence + 1e-8)).clamp(0, .95)
        correction = expand(weight * gap, size)
        if not cut_history:
            return image + correction, aligned
        coarse_image = expand(anchor, size)
        strength = expand(weight, size)
        history = aligned + strength * (coarse_image - aligned)
        texture = aligned - expand(coarse(aligned, shape), size)
        return image + correction - .45 * strength * texture, history

    cut_history = True

    def reconstruct(self, decoded, previous, header, anchor, confidence=None):
        flow, gain = header
        aligned = self.reference(previous, flow)
        image = self.base(aligned, anchor) + (decoded - .5) / gain
        if confidence is not None and self.adaptive:
            image, aligned = self.reset(image, aligned, anchor, confidence, cut_history=self.cut_history)
        return (image + self.detail(image, aligned)).clamp(0, 1)
