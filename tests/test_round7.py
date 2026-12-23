import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import check_budget, transmit
from anchorjscc.compensated import Compensated, PRED, RX, allocation, control, estimate, parse
from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC


class InBandTests(unittest.TestCase):
    def test_charged_header(self):
        for size in [(256, 256), (480, 854), (65, 81)]:
            rows, cols, side, count = allocation(size)
            motion = torch.randint(-64, 64, (64, rows, cols, 2)).float()
            scales = torch.arange(64)
            packet = control(motion, scales)
            self.assertEqual(packet.shape, (64, side, 2))
            self.assertEqual(side, rows*cols*7+3)
            self.assertTrue((packet.square().sum((1, 2)) == 2*side).all())
            self.assertLess(2*side, count)
            decoded, gain = parse(packet, size)
            torch.testing.assert_close(decoded, motion)
            torch.testing.assert_close(gain.flatten(), 2**(scales/32))
            packet[:, -1] *= -1
            self.assertFalse(torch.equal(gain, parse(packet, size)[1]))

    @torch.no_grad()
    def test_translation(self):
        torch.manual_seed(24)
        previous = torch.rand(1, 3, 192, 192)
        shifted = previous.roll((4, -8), (-2, -1))
        torch.testing.assert_close(estimate(shifted, previous)[0, 1, 1], torch.tensor([8., -4.]))

    @torch.no_grad()
    def test_tx_contract(self):
        torch.manual_seed(735)
        video = torch.rand(2, 4, 3, 65, 81)
        first = trace_for(video, 605, 10, .1, 4, 128)
        second = trace_for(video, 606, 10, .2, 8, 128)
        second.erased[:] = ~first.erased
        changed = video.clone()
        changed[:, 2:] = 0
        for name in (RX, PRED):
            model = Compensated(SwinJSCC('small', 128, stable=True), name).train()
            model.detail.output[-2].weight.normal_(0, .01)
            with patch('anchorjscc.compensated.transmit', wraps=transmit) as capture:
                output, _ = model(video, first)
                model(video, second)
                altered, _ = model(changed, first)
                original, other, modified = [call.args[0] for call in capture.call_args_list]
            check_budget(original, video.shape[-2:], 128)
            self.assertTrue(torch.equal(original, other))
            self.assertTrue(torch.equal(original[:, :2], modified[:, :2]))
            self.assertTrue(torch.equal(output[:, :2], altered[:, :2]))
            if name == RX:
                self.assertTrue(torch.equal(original, model.backbone.encode(video)))
            else:
                _, _, side, count = allocation(video.shape[-2:])
                torch.testing.assert_close(original[:, :, side:].square().sum((-2, -1)),
                                           torch.full((2, 4), float(count-2*side)))
            mask = torch.tensor([[True, False, True, True]]).expand(2, -1)
            received = model.receive(original, mask, video.shape[-2:])
            self.assertTrue((received[:, 0] == .5).all())
            self.assertTrue(torch.equal(received[:, 1], received[:, 3]))
