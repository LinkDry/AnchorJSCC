import unittest

import torch

from anchorjscc.channel import check_budget, uses
from anchorjscc.methods import make_method, trace_for
from anchorjscc.spatial import SwinJSCC


class Round4Contracts(unittest.TestCase):
    def test_sender_symbols_are_independent_of_trace(self):
        torch.manual_seed(7)
        video = torch.rand(1, 4, 3, 32, 32)
        backbone = SwinJSCC("small", cbr_divisor=48)
        methods = [
            make_method("Framewise-Freeze", backbone),
            make_method("Pure-Predictive", SwinJSCC("small", cbr_divisor=48)),
            make_method("AnchorJSCC-Fixed", SwinJSCC("small", cbr_divisor=48)),
            make_method("AnchorJSCC-AgeGate", SwinJSCC("small", cbr_divisor=48)),
        ]
        trace_a = trace_for(video, 11, 10, 0.1, 4, 48)
        trace_b = trace_for(video, 29, 10, 0.2, 8, 48)
        for method in methods:
            if hasattr(method, "emit_symbols"):
                symbols_a = method.emit_symbols(video)
                symbols_b = method.emit_symbols(video)
            else:
                symbols_a = method.backbone.encode(video)
                symbols_b = method.backbone.encode(video)
            self.assertTrue(torch.equal(symbols_a, symbols_b))
            check_budget(symbols_a, video.shape[-2:], 48)
            self.assertNotEqual(trace_a.erased.tolist(), trace_b.erased.tolist())

    def test_anchor_slots_and_energy_are_exact(self):
        torch.manual_seed(8)
        video = torch.rand(1, 2, 3, 32, 32)
        method = make_method("AnchorJSCC-AgeGate", SwinJSCC("small", cbr_divisor=48))
        symbols = method.emit_symbols(video)
        self.assertEqual(symbols.shape[2], uses(video.shape[-2:], 48))
        self.assertTrue(torch.allclose(symbols.square().sum((-2, -1)), torch.full((1, 2), symbols.shape[2], dtype=symbols.dtype), atol=1e-5))

    def test_all_methods_forward(self):
        torch.manual_seed(9)
        video = torch.rand(1, 3, 3, 32, 32)
        trace = trace_for(video, 13, 10, 0.2, 4, 48)
        for name in ("Framewise-Freeze", "Framewise+Rx-Temporal", "Pure-Predictive", "AnchorJSCC-Fixed", "AnchorJSCC-AgeGate"):
            output = make_method(name, SwinJSCC("small", cbr_divisor=48))(video, trace, 10)
            self.assertEqual(output.shape, video.shape)
            self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()