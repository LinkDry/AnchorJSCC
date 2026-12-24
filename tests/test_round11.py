import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import Trace, check_budget, transmit
from anchorjscc.lowband import SensorReset
from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC
from experiments.eval_round10 import budget, prepare, replay
from experiments.train_round11 import continuation


class SensorContracts(unittest.TestCase):
    @torch.no_grad()
    def test_two_rates_and_independent_traces(self):
        torch.manual_seed(1101)
        size = (99, 113)
        video = torch.rand(1, 5, 3, *size)
        clean, other = [trace_for(video, seed, 10, 0, 1, 128) for seed in (10, 11)]
        erased = torch.tensor([[False, True, True, False, False]])
        burst = Trace(erased, other.fading, other.noise)
        for fraction in (1/96, 1/48):
            model = SensorReset(SwinJSCC('small', 128, stable=True), fraction).eval()
            with patch('anchorjscc.compensated.transmit', wraps=transmit) as capture:
                received, packet = model(video, burst)
                pristine, _ = model(video, clean)
            first, second = [call.args[0] for call in capture.call_args_list]
            self.assertTrue(torch.equal(first, second))
            check_budget(packet, size, 128)
            row = budget(model, 'reset', packet, size)
            anchors = row['anchor']
            self.assertEqual(anchors, round(row['uses'] * fraction))
            past = video.clone()
            past[:, :3] = 0
            changed = model.emit(past)
            self.assertTrue(torch.equal(packet[:, 3:, -anchors:], changed[:, 3:, -anchors:]))
            self.assertFalse(torch.equal(packet[:, 3:, :-anchors], changed[:, 3:, :-anchors]))
            future = video.clone()
            future[:, 3:] = 0
            output, later = model(future, clean)
            self.assertTrue(torch.equal(packet[:, :3], later[:, :3]))
            self.assertTrue(torch.equal(pristine[:, :3], output[:, :3]))
            values = transmit(packet, size, other, 128)
            decoded, coarse = prepare(model, 'reset', values, other, size)
            torch.testing.assert_close(replay(model, 'reset', decoded, coarse, values, erased, size), received)
            self.assertTrue(torch.equal(received[:, 0], received[:, 2]))
            model.adaptive = False
            fixed, same = model(video, clean)
            self.assertTrue(torch.equal(same, packet))
            self.assertTrue(torch.equal(pristine, fixed))
            model.adaptive = True
            model.cut_history = False
            low_only, same = model(video, clean)
            self.assertTrue(torch.equal(same, packet))
            self.assertTrue(torch.equal(pristine, low_only))

    def test_local_reset_and_preservation(self):
        image = torch.full((1, 3, 32, 32), .25)
        anchor = torch.full((1, 1, 8, 8), .25)
        anchor[..., 4:] = .75
        result, history = SensorReset.reset(image, image, anchor, torch.ones(1, 1, 1, 1))
        for output in (result, history):
            self.assertTrue((output[..., :6] == .25).all())
            self.assertTrue((output[..., -6:] > .65).all())

    def test_continuation(self):
        clip = torch.zeros(1, 16, 3, 48, 48)
        counts = {0: 0, 4: 0, 8: 0}
        for step in range(1, 401):
            trace, length = continuation(clip, step)
            counts[length] += 1
            self.assertEqual(int(trace.erased.sum()), length)
            self.assertFalse(trace.erased[:, -4:].any())
        self.assertEqual(counts, {0: 200, 4: 100, 8: 100})
