"""Closed-loop signal prediction with charged, noisy in-band control symbols."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .channel import normalize, transmit, uses
from .temporal import slots

PRED = 'Predictive-JSCC'
RX = 'Rx-Multiscale'


def allocation(size, stride=1):
    if stride < 1:
        raise ValueError('Invalid control stride')
    rows, cols = [(extent + 64*stride - 1)//(64*stride) for extent in size]
    side = 7*rows*cols + 3
    count = uses(size, 128)
    if 2*side >= count:
        raise ValueError('Image too small for control budget')
    return rows, cols, side, count


def bits(values, width):
    shifts = torch.arange(width, device=values.device)
    return ((values.long().unsqueeze(-1) >> shifts) & 1).flatten(1)


def integers(signs, width):
    shifts = torch.arange(width, device=signs.device)
    return ((signs.reshape(len(signs), -1, width) > 0).long() << shifts).sum(-1).float()


def control(flow, scale, amplitude=1.):
    code = torch.cat((bits(flow+64, 7), bits(scale, 6)), 1)
    return (code.reshape(len(flow), -1, 2).float()*2-1) * amplitude


def parse(symbols, size, stride=1):
    rows, cols, side, _ = allocation(size, stride)
    signs = symbols[:, :side].flatten(1)
    flow = integers(signs[:, :-6], 7).reshape(-1, rows, cols, 2) - 64
    gain = 2**(integers(signs[:, -6:], 6)/32)
    return flow, gain.reshape(-1, 1, 1, 1)


def warp(image, flow):
    height, width = image.shape[-2:]
    vertical, horizontal = torch.meshgrid(torch.arange(height, device=image.device),
                                          torch.arange(width, device=image.device), indexing='ij')
    grid = torch.stack((horizontal, vertical), -1).float()
    displacement = F.interpolate(flow.permute(0, 3, 1, 2), size=(height, width),
                                 mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
    sampling = (grid + displacement + .5) * image.new_tensor([2/width, 2/height])-1
    return F.grid_sample(image.float(), sampling, padding_mode='border', align_corners=False)


@torch.no_grad()
def estimate(current, reference, stride=1):
    """Two-pass backward block search, one integer vector per coarse tile."""
    height, width = current.shape[-2:]
    rows, cols, _, _ = allocation((height, width), stride)
    def coordinates(vertical, horizontal):
        return torch.stack(torch.meshgrid(vertical, horizontal, indexing='ij')[::-1], -1).reshape(-1, 2)
    device = current.device
    centers = coordinates((torch.arange(rows, device=device)+.5)*height/rows,
                          (torch.arange(cols, device=device)+.5)*width/cols)
    points = torch.arange(-28, 29, 8, device=device)
    query = centers[None, :, None, None, :] + coordinates(points, points)[None, None, None, :, :]
    factor = current.new_tensor([2/width, 2/height])
    best = torch.zeros(len(current), rows*cols, 2, device=device)
    for stride, radius, pool in [(4, 9, 4), (1, 3, 2)]:
        offsets = torch.arange(-radius, radius+1, device=device)*stride
        candidates = best[:, :, None, :] + coordinates(offsets, offsets)
        def sample(image, grid):
            gray = F.avg_pool2d(image.float().mean(1, keepdim=True), pool)
            values = F.grid_sample(gray, (grid*factor-1).flatten(1, 2), padding_mode='border', align_corners=False)
            return values.reshape(*grid.shape[:-1])
        target = sample(current, query.expand(len(current), -1, -1, -1, -1))
        past = sample(reference, query+candidates.unsqueeze(3))
        cost = (past-target).abs().mean(-1) + .00018*candidates.abs().sum(-1)
        best = candidates.gather(2, cost.argmin(2)[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
    return best.reshape(-1, rows, cols, 2)


class Detail(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(nn.Conv2d(144, 64, 3, padding=1), nn.GELU())
        self.coarse = nn.Sequential(nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.GELU(),
                                    nn.Conv2d(64, 64, 3, padding=1), nn.GELU())
        self.output = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.GELU(),
                                    nn.Conv2d(64, 48, 1), nn.PixelShuffle(4))
        nn.init.zeros_(self.output[-2].weight)
        nn.init.zeros_(self.output[-2].bias)

    def forward(self, image, history):
        height, width = image.shape[-2:]
        features = torch.cat((image-.5, history-.5, image-history), 1)
        padded = F.pad(features, (0, -width%4, 0, -height%4), mode='replicate')
        fine = self.fine(F.pixel_unshuffle(padded, 4))
        coarse = F.interpolate(self.coarse(fine), size=fine.shape[-2:], mode='bilinear', align_corners=False)
        return self.output(torch.cat((fine, coarse), 1)).float()[..., :height, :width]


class EnergyGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, residual, shape):
        rows, cols = shape
        height, width = residual.shape[-2:]
        values = residual.abs().mean(1, keepdim=True)
        padded = F.pad(values, (0, cols * 16 - width, 0, rows * 16 - height), mode='replicate')
        logits = self.net(F.avg_pool2d(padded, 16, 16))
        return torch.exp(2 * torch.tanh(logits)).flatten(1)


class AlignmentTrust(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 1, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.bias = nn.Parameter(torch.tensor(5.0))

    def forward(self, flow, size):
        magnitude = flow.square().sum(-1, keepdim=True).sqrt()
        features = torch.cat((flow, magnitude), -1).permute(0, 3, 1, 2)
        logits = self.bias + self.net(features)
        return F.interpolate(torch.sigmoid(logits), size=size, mode='bilinear', align_corners=False)


class Compensated(nn.Module):
    def __init__(self, backbone, name=PRED, *, local=True, motion=True, scale=True, detail=True,
                 control_stride=1, energy_gate=False, soft_trust=False, control_energy=2.):
        super().__init__()
        if name not in (PRED, RX) or backbone.cbr_divisor != 128 or not backbone.stable:
            raise ValueError('Expected stable 1/128 backbone')
        if not 1. <= control_energy <= 2.:
            raise ValueError('Invalid control energy')
        self.backbone = backbone
        self.name = name
        self.local, self.motion, self.scale = local, motion, scale
        self.control_stride = control_stride
        self.control_energy = control_energy
        self.control_amplitude = math.sqrt(control_energy / 2.)
        self.energy_gate = EnergyGate() if energy_gate else None
        self.trust = AlignmentTrust() if soft_trust else None
        self.detail = Detail() if detail else None

    def reference(self, previous, flow):
        aligned = warp(previous, flow)
        if self.trust is None:
            return aligned
        trust = self.trust(flow, previous.shape[-2:])
        return trust * aligned + (1 - trust) * .5

    def payload_slots(self, count, capacity, device, size):
        return slots(count, capacity, device)

    def payload(self, image, side, payload_count=None, payload_energy=None):
        size = image.shape[-2:]
        raw = self.backbone.encode_latent(image[:, None])[..., :12].reshape(len(image), -1, 2)
        count = uses(size, 128)
        if payload_count is None:
            payload_count = count - side
        if payload_energy is None:
            payload_energy = count - self.control_energy * side
        kept = self.payload_slots(payload_count, raw.shape[1], image.device, size)
        selected = raw.index_select(1, kept)
        if self.energy_gate is not None:
            rows, cols = self.backbone.latent_shape(size)
            gate = self.energy_gate(image - .5, (rows, cols))
            gate = gate.repeat_interleave(6, 1).index_select(1, kept)
            selected = selected * gate.unsqueeze(-1)
        return normalize(selected) * math.sqrt(payload_energy / payload_count)

    def spatial(self, values, size, *, side=None, payload_count=None, payload_energy=None):
        count = uses(size, 128)
        if side is None:
            side = allocation(size, self.control_stride)[2] if self.name == PRED else 0
        if payload_count is None:
            payload_count = count - side
        if payload_energy is None:
            payload_energy = count - self.control_energy * side
        rows, cols = self.backbone.latent_shape(size)
        kept = self.payload_slots(payload_count, rows*cols*6, values.device, size)
        cells = values.new_zeros(len(values), rows*cols*6, 2)
        data = values[:, side:side + payload_count] / (1.1 * math.sqrt(payload_energy / payload_count))
        cells.index_copy_(1, kept, data)
        tokens = cells.reshape(len(values), rows, cols, 12)
        tokens = self.synthesize(tokens, kept, values, size)
        latent = F.pad(tokens[:, None], (0, 52))
        return self.backbone.decode_latent(latent, size)[:, 0].float()

    def synthesize(self, tokens, kept, values, size):
        return tokens

    def update(self, decoded, previous, side_info, *, disable_detail=False):
        if self.name == PRED:
            flow, gain = side_info
            aligned = self.reference(previous, flow)
            image = .5 + .68*(aligned-.5) + (decoded-.5)/gain
        else:
            aligned = warp(previous, estimate(decoded, previous))
            image = decoded
        if self.detail is not None and not disable_detail:
            image = image + self.detail(image, aligned)
        return image.clamp(0, 1)

    def emit(self, video):
        if self.name == RX:
            return self.backbone.encode(video)
        size = video.shape[-2:]
        rows, cols, side, _ = allocation(size, self.control_stride)
        previous = torch.full_like(video[:, 0], .5)
        streams = []
        for index, frame in enumerate(video.unbind(1)):
            flow = frame.new_zeros(len(frame), rows, cols, 2)
            if index and self.motion:
                flow = estimate(frame, previous, self.control_stride)
            residual = frame-.5 - .68*(self.reference(previous, flow)-.5)
            rms = residual.square().mean((1, 2, 3)).sqrt().clamp_min(.01)
            scale = (32*torch.log2(.19/rms)).round().clamp(0, 63) if self.scale else torch.zeros_like(rms)
            header = control(flow, scale, self.control_amplitude)
            gain = 2**(scale[:, None, None, None]/32)
            payload = self.payload(.5+residual*gain, side)
            symbols = torch.cat((header, payload), 1)
            streams.append(symbols)
            with torch.no_grad():
                if self.local:
                    previous = self.update(self.spatial(symbols, size), previous,
                                           parse(header, size, self.control_stride))
                else:
                    previous = frame
        return torch.stack(streams, 1)

    def receive(self, values, erased, size, *, disable_detail=False):
        batch, frames = values.shape[:2]
        decoded = torch.cat([self.spatial(part, size) for part in values.flatten(0, 1).split(8)])
        previous = decoded.new_full((batch, 3, *size), .5)
        outputs = []
        for index, image in enumerate(decoded.reshape(batch, frames, 3, *size).unbind(1)):
            header = parse(values[:, index], size, self.control_stride) if self.name == PRED else None
            candidate = self.update(image, previous, header, disable_detail=disable_detail)
            previous = torch.where(erased[:, index, None, None, None], previous, candidate)
            outputs.append(previous)
        return torch.stack(outputs, 1)

    def forward(self, video, trace):
        size = video.shape[-2:]
        symbols = self.emit(video)
        received = transmit(symbols, size, trace, 128)
        return self.receive(received, trace.erased, size), symbols


class ImplicitPredictive(nn.Module):
    """Full-budget residual codec with no explicit motion or scale side stream."""

    name = 'Implicit-Predictive'

    def __init__(self, backbone, *, detail=True):
        super().__init__()
        if backbone.cbr_divisor != 128 or not backbone.stable:
            raise ValueError('Expected stable 1/128 backbone')
        self.backbone = backbone
        self.detail = Detail() if detail else None

    def predicted(self, previous):
        return .5 + .68*(previous-.5)

    def encode_frame(self, frame, previous):
        residual = (frame-self.predicted(previous))/2 + .5
        return self.backbone.encode(residual[:, None])[:, 0]

    def decode_frame(self, symbols, size):
        latent = self.backbone.symbols_to_latent(symbols[:, None], size)
        return self.backbone.decode_latent(latent, size)[:, 0].float()

    def update(self, code, previous, *, disable_detail=False):
        candidate = self.predicted(previous) + 2*(code-.5)
        if self.detail is not None and not disable_detail:
            candidate = candidate + self.detail(candidate.clamp(0, 1), previous)
        return candidate.clamp(0, 1)

    def emit(self, video):
        previous = torch.full_like(video[:, 0], .5)
        streams = []
        for frame in video.unbind(1):
            symbols = self.encode_frame(frame, previous)
            streams.append(symbols)
            with torch.no_grad():
                previous = self.update(self.decode_frame(symbols, video.shape[-2:]), previous)
        return torch.stack(streams, 1)

    def receive(self, values, erased, size, *, disable_detail=False):
        previous = values.new_full((values.shape[0], 3, *size), .5)
        outputs = []
        for index, symbols in enumerate(values.unbind(1)):
            code = self.decode_frame(symbols, size)
            candidate = self.update(code, previous, disable_detail=disable_detail)
            previous = torch.where(erased[:, index, None, None, None], previous, candidate)
            outputs.append(previous)
        return torch.stack(outputs, 1)

    def forward(self, video, trace):
        size = video.shape[-2:]
        symbols = self.emit(video)
        received = transmit(symbols, size, trace, 128)
        return self.receive(received, trace.erased, size), symbols
