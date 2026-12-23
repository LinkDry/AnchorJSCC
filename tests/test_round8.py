import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import check_budget, transmit
from anchorjscc.compensated import Compensated, ImplicitPredictive, PRED, allocation, estimate
from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC


class Round8Contracts(unittest.TestCase):
    def test_sparse_allocation(self):
        for size in [(256, 256), (480, 854), (1080, 1920)]:
            full = allocation(size, 1)[2]
            sparse = allocation(size, 2)[2]
            self.assertLess(sparse, full)
            self.assertLess(2*sparse, (3*size[0]*size[1]+127)//128)

    @torch.no_grad()
    def test_full_budget_implicit(self):
        model = ImplicitPredictive(SwinJSCC('small', 128, stable=True), detail=False)
        video = torch.rand(1, 4, 3, 65, 81)
        trace = trace_for(video, 808, 10, 0, 1, 128)
        output, symbols = model(video, trace)
        check_budget(symbols, video.shape[-2:], 128)
        self.assertEqual(symbols.shape[2], (3*65*81+127)//128)
        self.assertEqual(output.shape, video.shape)

    @torch.no_grad()
    def test_sparse_causality_and_budget(self):
        torch.manual_seed(808)
        video = torch.rand(1, 4, 3, 65, 81)
        changed = video.clone()
        changed[:, 2:] = 0
        trace = trace_for(video, 808, 10, .2, 4, 128)
        for model in (Compensated(SwinJSCC('small', 128, stable=True), PRED, control_stride=2),
                      ImplicitPredictive(SwinJSCC('small', 128, stable=True), detail=False)):
            with patch('anchorjscc.compensated.transmit', wraps=transmit) as capture:
                first, symbols = model(video, trace)
                model(changed, trace)
                original, altered = [call.args[0] for call in capture.call_args_list]
            self.assertTrue(torch.equal(original[:, :2], altered[:, :2]))
            self.assertTrue(torch.equal(first[:, :2], model(changed, trace)[0][:, :2]))
            check_budget(symbols, video.shape[-2:], 128)

    @torch.no_grad()
    def test_translation_estimator_shape(self):
        image = torch.rand(2, 3, 192, 192)
        flow = estimate(image.roll((4, -8), (-2, -1)), image, stride=2)
        self.assertEqual(flow.shape, (2, 2, 2, 2))
