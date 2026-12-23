import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import Trace, check_budget, transmit
from anchorjscc.lowband import LowBand, blind, coarse, grid, recover
from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC
from anchorjscc.compensated import Compensated, RX
from anchorjscc.lowrate import LowRate
from experiments.eval_round10 import FRAME, prepare, replay
from experiments.train_round10 import training_trace


class AnchorContracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1010)
        self.video = torch.rand(1, 4, 3, 65, 81)
        self.model = LowBand(SwinJSCC('small', 128, stable=True), 1/24)

    @torch.no_grad()
    def test_all_streams(self):
        for rate in (1/24, 1/12, 1/8):
            self.model.fraction = rate
            size = self.video.shape[-2:]
            count, side, payload, anchors = self.model.stream_layout(size)
            symbols = self.model.emit(self.video)
            check_budget(symbols, size, 128)
            power = (count - 2 * side) / (count - side)
            for stream, expected in zip(symbols.split([side, payload, anchors], 2), [2., power, power]):
                energy = stream.square().sum(-1).mean(-1)
                torch.testing.assert_close(energy, torch.full_like(energy, expected))
            for size in ((256, 256), (480, 854), (1080, 1920)):
                anchors = self.model.stream_layout(size)[-1]
                frame = torch.rand(1, 3, *size)
                signal = blind(frame, anchors)
                torch.testing.assert_close(recover(signal, size), coarse(frame, grid(size, anchors)))

    @torch.no_grad()
    def test_actual_packets(self):
        first, other = [trace_for(self.video, seed, 10, 0, 1, 128) for seed in (1, 2)]
        second = Trace(torch.tensor([[True, False, True, True]]), other.fading, other.noise)
        with patch('anchorjscc.compensated.transmit', wraps=transmit) as capture:
            clean = self.model(self.video, first)[0]
            erased = self.model(self.video, second)[0]
        original, changed = [call.args[0] for call in capture.call_args_list]
        self.assertTrue(torch.equal(original, changed))
        self.assertTrue(torch.equal(erased[:, 1], erased[:, 3]))
        self.assertTrue((erased[:, 0] == .5).all())
        other_source = self.video.clone()
        other_source[:, 2:] = 0
        output, stream = self.model(other_source, first)
        self.assertTrue(torch.equal(stream[:, :2], original[:, :2]))
        self.assertTrue(torch.equal(clean[:, :2], output[:, :2]))
        anchors = self.model.stream_layout(self.video.shape[-2:])[-1]
        other_source[:, :2] = 0
        other_source[:, 2:] = self.video[:, 2:]
        changed = self.model.emit(other_source)
        self.assertTrue(torch.equal(original[:, 2:, -anchors:], changed[:, 2:, -anchors:]))
        self.assertFalse(torch.equal(original[:, 2:, :-anchors], changed[:, 2:, :-anchors]))

    @torch.no_grad()
    def test_fixed_is_receiver_only(self):
        trace = trace_for(self.video, 5, 10, 0, 1, 128)
        adaptive, packets = self.model(self.video, trace)
        self.model.adaptive = False
        fixed, other = self.model(self.video, trace)
        self.assertTrue(torch.equal(packets, other))
        self.assertTrue(torch.equal(adaptive, fixed))

    @torch.no_grad()
    def test_replay_matches_masked_channel(self):
        clean = trace_for(self.video, 12, 10, 0, 1, 128)
        mask = torch.tensor([[True, False, True, False]])
        burst = Trace(mask, clean.fading, clean.noise)
        size = self.video.shape[-2:]
        backbone = self.model.backbone
        for name, model in [('LF4', self.model), (FRAME, LowRate(backbone, FRAME)),
                            (RX, Compensated(backbone, RX)), ('SoftTrust', Compensated(backbone, control_stride=2, soft_trust=True))]:
            direct, symbols = model(self.video, burst)
            channel = transmit(symbols, size, clean, 128)
            decoded, anchors = prepare(model, name, channel, clean, size)
            actual = replay(model, name, decoded, anchors, channel, mask, size)
            torch.testing.assert_close(actual, direct)

    def test_training_recovery_support(self):
        clip = self.video.repeat(1, 4, 1, 1, 1)
        for step in range(201, 213):
            trace, length = training_trace(clip, step)
            self.assertEqual(trace.erased.sum().item(), length)
            self.assertFalse(trace.erased[:, -4:].any())
