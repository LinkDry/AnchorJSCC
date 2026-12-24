import unittest
from unittest.mock import patch

import numpy as np
import torch

from anchorjscc.channel import Trace, check_budget, transmit
from anchorjscc.methods import trace_for
from anchorjscc.oneshot import OneShot, SoftSynth
from anchorjscc.spatial import SwinJSCC
from experiments.eval_round13 import FULL, SOFT, budget, metrics, outputs, prepare


class Contracts(unittest.TestCase):
    def setUp(self):
        self.size = (103, 121)
        torch.manual_seed(1300)
        self.video = torch.rand(1, 6, 3, *self.size)
        self.clean, self.other = [trace_for(self.video, seed, 10, 0, 1, 128) for seed in (501, 502)]
        self.mask = torch.tensor([[True, False, True, True, False, False]])
        self.burst = Trace(self.mask, self.other.fading, self.other.noise)

    @torch.no_grad()
    def test_packets_and_factorial(self):
        counts = []
        for name, cls in [(SOFT, SoftSynth), (FULL, OneShot)]:
            model = cls(SwinJSCC('small', 128, stable=True)).eval()
            counts.append(sum(param.numel() for param in model.parameters()))
            with patch('anchorjscc.compensated.transmit', wraps=transmit) as captured:
                direct, packet = model(self.video, self.burst)
                pristine, _ = model(self.video, self.clean)
            first, other = [call.args[0] for call in captured.call_args_list]
            self.assertTrue(torch.equal(first, other))
            check_budget(packet, self.size, 128)
            row = budget(model, name, packet, self.size)
            self.assertEqual(row['anchor'], round(row['uses']/96) if name == FULL else 0)
            future = self.video.clone()
            future[:, 3:] = 0
            early, changed = model(future, self.clean)
            self.assertTrue(torch.equal(pristine[:, :3], early[:, :3]))
            self.assertTrue(torch.equal(packet[:, :3], changed[:, :3]))
            values = transmit(packet, self.size, self.other, 128)
            decoded, anchors = prepare(model, name, values, self.other, self.size)
            if name == FULL:
                past = self.video.clone()
                past[:, :3] = 0
                later = model.emit(past)
                count = row['anchor']
                self.assertTrue(torch.equal(packet[:, 3:, -count:], later[:, 3:, -count:]))
                self.assertFalse(torch.equal(packet[:, 3:, :-count], later[:, 3:, :-count]))
                with patch.object(model, 'finish', wraps=model.finish) as calls:
                    cells = dict(outputs(model, name, decoded, anchors, values, self.mask, self.size))
                self.assertEqual(len(calls.call_args_list), 24)
                for index in range(6):
                    maps = [call.args[2] for call in calls.call_args_list[index*4:index*4+4]]
                    self.assertTrue(all(item is maps[0] for item in maps))
                    if index not in (1, 4):
                        self.assertFalse(maps[0][1].any())
            else:
                cells = dict(outputs(model, name, decoded, anchors, values, self.mask, self.size))
            torch.testing.assert_close(cells[name], direct)
        self.assertEqual(counts[0], counts[1])

    def test_gradients(self):
        self.video[:, 1] *= .1
        self.video[:, 4] = .9 + .1 * self.video[:, 4]
        for cls in (OneShot, SoftSynth):
            model = cls(SwinJSCC('small', 128, stable=True))
            output, _ = model(self.video, self.burst)
            (output - self.video).square().mean().backward()
            for branch in (model.projection.analysis, model.projection.synthesis, model.calibration):
                grad = branch[-1].weight.grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()), 0.)

    def test_tail_and_boundaries(self):
        lost = np.array([True, False, True, False, False, False, False, False, True, False, True])
        scores = np.arange(len(lost), dtype=float)
        row = metrics(scores, scores/10, lost)
        self.assertEqual((row['events'], row['eligible']), (3, 6))
        self.assertEqual(row['first'], np.mean([1, 3, 9]))
        self.assertEqual(row['recovery'], np.mean([1, 3, 4, 5, 6, 9]))
        self.assertEqual(row['p5'], 1.)
        clean = metrics(scores, scores/10, np.zeros_like(lost))
        self.assertTrue(np.isnan(clean['recovery']))
        self.assertEqual(clean['p10'], .5)
        self.assertTrue(np.isnan(metrics(scores, scores/10, np.ones_like(lost))['p5']))
