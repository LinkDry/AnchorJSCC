import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import check_budget, transmit, uses
from anchorjscc.lowrate import LowRate
from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC, layout
from anchorjscc.temporal import NAMES, Temporal
from experiments.eval_round6 import probes, render


class LowRateTests(unittest.TestCase):
    @torch.no_grad()
    def test_paired_recovery(self):
        video = torch.rand(1, 27, 3, 32, 32)
        clean = trace_for(video, 605, 10, 0, 1, 128)
        traces = dict(probes(clean))
        for length in (4, 8):
            trace = traces[f'probe{length}']
            self.assertIs(trace.noise, clean.noise)
            self.assertEqual(trace.erased[0].nonzero().flatten().tolist(), list(range(11, 11+length)))
        for name in NAMES[:3]:
            model = LowRate(SwinJSCC('small', 128, stable=True), name).eval()
            output, symbols = model(video, traces['probe8'])
            actual = render(model, symbols, traces['probe8'], (32, 32))
            torch.testing.assert_close(actual, output, atol=2e-5, rtol=1e-4)
            torch.testing.assert_close(actual[:, 11:19], actual[:, 10:11].expand_as(actual[:, 11:19]))

    def test_grid(self):
        for size in [(256, 256), (480, 854), (33, 51), (1080, 1920)]:
            _, _, keep = layout(size, 'cpu', 128, aligned=True)
            self.assertEqual(keep.unique().numel(), uses(size, 128))
            self.assertTrue((keep % 32 < 6).all())
        self.assertEqual(uses((256, 256), 128), 1536)

    @torch.no_grad()
    def test_sender_only(self):
        for divisor, kind in [(48, Temporal), (128, LowRate)]:
            model = kind(SwinJSCC('small', divisor, stable=True), NAMES[2])
            if divisor == 48:
                model.condition[-1].weight.normal_(0, .1)
            latent = torch.randn(1, 4, 2, 3, 64)
            normal = model.encode_features(latent, (32, 48))
            masked = model.encode_features(latent, (32, 48), mask_history=True)
            self.assertTrue(torch.equal(normal[:, 0], masked[:, 0]))
            self.assertFalse(torch.equal(normal[:, 1:], masked[:, 1:]))
            check_budget(masked, (32, 48), divisor)

    @torch.no_grad()
    def test_contract(self):
        torch.manual_seed(616)
        video = torch.rand(2, 5, 3, 33, 51)
        clean = trace_for(video, 611, 10, 0, 1, 128)
        other = trace_for(video, 612, 10, .2, 4, 128)
        other.erased[:, 1:3] = True
        for name in NAMES[:3]:
            model = LowRate(SwinJSCC('small', 128, stable=True), name).train()
            for key, value in model.named_parameters():
                if not key.startswith('backbone.'):
                    value.normal_(0, .02)
            future = video.clone()
            future[:, 3:] = 0
            with patch('anchorjscc.lowrate.transmit', wraps=transmit) as capture:
                result, _ = model(video, clean)
                model(video, other)
                changed, _ = model(future, clean)
                original, alternative, modified = [call.args[0] for call in capture.call_args_list]
            check_budget(original, (33, 51), 128)
            self.assertTrue(torch.equal(original, alternative))
            self.assertTrue(torch.equal(original[:, :3], modified[:, :3]))
            self.assertTrue(torch.equal(result[:, :3], changed[:, :3]))
            if name != NAMES[2]:
                self.assertTrue(torch.equal(original, model.backbone.encode(video)))
            if name == NAMES[0]:
                torch.testing.assert_close(result, model.backbone(video, clean, 10)[0])
