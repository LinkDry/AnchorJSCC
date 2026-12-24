import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import Trace, check_budget, transmit
from anchorjscc.methods import trace_for
from anchorjscc.shared import DriftSensor
from anchorjscc.spatial import SwinJSCC
from experiments.eval_round10 import budget, prepare, replay


class Round12(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1202)
        self.size = (103, 121)
        self.video = torch.rand(1, 5, 3, *self.size)
        self.clean = trace_for(self.video, 205, 10, 0, 1, 128)

    @torch.no_grad()
    def test_causal_charged_and_replay(self):
        other = trace_for(self.video, 707, 10, 0, 1, 128)
        mask = torch.tensor([[True, False, True, True, False]])
        burst = Trace(mask, other.fading, other.noise)
        for shared in (True, False):
            model = DriftSensor(SwinJSCC('small', 128, stable=True), shared=shared).eval()
            with patch('anchorjscc.compensated.transmit', wraps=transmit) as capture:
                pristine, packet = model(self.video, self.clean)
                received, _ = model(self.video, burst)
            first, second = [call.args[0] for call in capture.call_args_list]
            self.assertTrue(torch.equal(first, second))
            check_budget(packet, self.size, 128)
            row = budget(model, 'drift', packet, self.size)
            count = row['anchor']
            self.assertEqual(count, round(row['uses']/96))
            past = self.video.clone()
            past[:, :3] = 0
            changed = model.emit(past)
            self.assertTrue(torch.equal(packet[:, 3:, -count:], changed[:, 3:, -count:]))
            self.assertFalse(torch.equal(packet[:, 3:, :-count], changed[:, 3:, :-count]))
            future = self.video.clone()
            future[:, 3:] = 0
            early, symbols = model(future, self.clean)
            self.assertTrue(torch.equal(pristine[:, :3], early[:, :3]))
            self.assertTrue(torch.equal(packet[:, :3], symbols[:, :3]))
            values = transmit(packet, self.size, other, 128)
            decoded, anchors = prepare(model, 'drift', values, other, self.size)
            torch.testing.assert_close(received, replay(model, 'drift', decoded, anchors, values, mask, self.size))
            model.adaptive = False
            fixed, repeated = model(self.video, self.clean)
            self.assertTrue(torch.equal(packet, repeated))
            self.assertTrue(torch.equal(pristine, fixed))
            values = transmit(packet, self.size, self.clean, 128)
            values[:, :, -count:] = 0
            muted = model.receive(values, self.clean.erased, self.size)
            self.assertEqual(torch.equal(pristine, muted), not shared)

    def test_clean_projection_gradient(self):
        model = DriftSensor(SwinJSCC('small', 128, stable=True), shared=True)
        output, _ = model(self.video, self.clean)
        (output - self.video).square().mean().backward()
        for branch in (model.projection.analysis, model.projection.synthesis):
            gradient = branch[-1].weight.grad
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.)

    def test_no_direct_brightness(self):
        model = DriftSensor(SwinJSCC('small', 128, stable=True), shared=False)
        image = torch.full((1, 3, *self.size), .5)
        header = (torch.zeros(1, 1, 1, 2), torch.ones(1, 1, 1, 1))
        output = model.reconstruct(image, image, header, torch.ones(1, 1, 3, 4), torch.ones(1, 1, 1, 1))
        torch.testing.assert_close(output, image)
        model.first_only = True
        for confidence in (0., .55, 1.):
            result = model.reconstruct(image, image, header, torch.ones(1, 1, 3, 4), torch.full((1, 1, 1, 1), confidence))
            self.assertEqual(torch.equal(result, image), confidence != 1.)
