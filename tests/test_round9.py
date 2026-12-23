import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import check_budget, transmit
from anchorjscc.compensated import Compensated, PRED
from anchorjscc.methods import trace_for
from anchorjscc.spatial import SwinJSCC


class Round9Contracts(unittest.TestCase):
    @torch.no_grad()
    def test_gate_and_trust_preserve_budget(self):
        video = torch.rand(1, 3, 3, 65, 81)
        model = Compensated(SwinJSCC('small', 128, stable=True), PRED, control_stride=2,
                            energy_gate=True, soft_trust=True, control_energy=2.)
        output, symbols = model(video, trace_for(video, 909, 10, 0, 1, 128))
        check_budget(symbols, video.shape[-2:], 128)
        self.assertEqual(output.shape, video.shape)

    @torch.no_grad()
    def test_reduced_control_energy_is_charged_exactly(self):
        video = torch.rand(1, 3, 3, 65, 81)
        model = Compensated(SwinJSCC('small', 128, stable=True), PRED, control_stride=2,
                            energy_gate=True, soft_trust=True, control_energy=1.25)
        _, symbols = model(video, trace_for(video, 910, 10, 0, 1, 128))
        check_budget(symbols, video.shape[-2:], 128)
        side = 7 * ((65 + 127) // 128) * ((81 + 127) // 128) + 3
        self.assertAlmostEqual(symbols[:, :, :side].square().sum(-1).mean().item(), 1.25, places=3)

    @torch.no_grad()
    def test_sender_output_ignores_channel_trace(self):
        torch.manual_seed(911)
        video = torch.rand(1, 3, 3, 65, 81)
        traces = [trace_for(video, seed, 10, .2, 4, 128) for seed in (1, 2)]
        model = Compensated(SwinJSCC('small', 128, stable=True), PRED, control_stride=2,
                            energy_gate=True, soft_trust=True)
        with patch('anchorjscc.compensated.transmit', wraps=transmit) as capture:
            model(video, traces[0])
            model(video, traces[1])
        self.assertTrue(torch.equal(capture.call_args_list[0].args[0], capture.call_args_list[1].args[0]))


if __name__ == '__main__':
    unittest.main()