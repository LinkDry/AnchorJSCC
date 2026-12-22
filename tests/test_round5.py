import unittest
from unittest.mock import patch

import torch

from anchorjscc.channel import draw_trace, normalize, transmit, uses
from anchorjscc.methods import freeze_received, make_method, trace_for
from anchorjscc.spatial import SwinJSCC, layout
from anchorjscc.temporal import NAMES, Temporal
from experiments.eval_round5 import cases, event_offsets, reconstruct


class GateContracts(unittest.TestCase):
    def test_recovery_timing_and_shared_noise(self):
        self.assertEqual(list(event_offsets([0,1,1,0,0,1,0,1])), [0,0,0,1,2,0,1,0])
        video = torch.rand(1,27,3,32,32)
        traces = dict(cases(video,505,True))
        for trace in traces.values():
            self.assertTrue(torch.equal(trace.noise,traces['clean'].noise))
        for length in (4,8):
            mask = traces[f'probe{length}'].erased[0].tolist()
            self.assertEqual(sum(mask),length)
            self.assertEqual(list(event_offsets(mask))[11+length:19+length],list(range(1,9)))

    @torch.no_grad()
    def test_chunked_rollout(self):
        video = torch.rand(1,7,3,32,32)
        trace = trace_for(video, 9, 10, .2, 4, 48)
        trace.erased[:,2:5] = True
        for name in NAMES:
            model = Temporal(SwinJSCC('small',48,stable=True),name).eval()
            expected, _ = model(video,trace)
            actual, _ = reconstruct(model,model.emit(video),trace,video.shape[-2:])
            torch.testing.assert_close(actual,expected,atol=2e-5,rtol=1e-4)

    @torch.no_grad()
    def test_actual_tx_causality_budget_and_blind_slots(self):
        torch.manual_seed(205)
        video = torch.rand(1, 5, 3, 33, 51)
        first = trace_for(video, 505, 10, .1, 4, 48)
        second = trace_for(video, 506, 10, .2, 8, 48)
        second.erased[:] = ~first.erased
        for name in NAMES:
            model = Temporal(SwinJSCC('small',48,stable=True), name).train()
            for module in model.children():
                if module is not model.backbone:
                    for param in module.parameters():
                        param.normal_(0,.02)
            with patch('anchorjscc.temporal.transmit', wraps=transmit) as tx:
                result,_ = model(video,first)
                model(video,second)
                original, altered = [call.args[0] for call in tx.call_args_list]
                self.assertTrue(torch.equal(original,altered))
                future = video.clone()
                future[:,3:] = 0
                changed,_ = model(future,first)
                self.assertTrue(torch.equal(original[:,:3], tx.call_args.args[0][:,:3]))
                self.assertTrue(torch.equal(result[:,:3],changed[:,:3]))
                if model.anchor:
                    past = video.clone()
                    past[:,:3] = 0
                    count = uses(video.shape[-2:],48)//4
                    self.assertTrue(torch.equal(original[:,3:,-count:],model.emit(past)[:,3:,-count:]))
                    for stream in [original[:,:,:-count], original[:,:,-count:]]:
                        torch.testing.assert_close(stream.square().sum(-1).mean(-1),torch.ones(1,5))

    def test_freeze_cold_start_and_recovery(self):
        model = make_method('Framewise-Freeze', SwinJSCC('small', 48, stable=True)).eval()
        video = torch.rand(2, 5, 3, 32, 32)
        trace = trace_for(video, 20, 10, 0, 1, 48)
        trace.erased[:] = torch.tensor([[1,0,1,1,0],[0,1,0,1,1]], dtype=torch.bool)
        with torch.no_grad():
            result = model(video, trace, 10)
            decoded = model.backbone(video, trace, 10)[0]
        self.assertTrue((result[0,0] == .5).all())
        self.assertTrue(torch.equal(result[0,1:], decoded[0,[1,1,1,4]]))
        self.assertTrue(torch.equal(result[1], decoded[1,[0,0,2,2,2]]))
        self.assertTrue(torch.equal(freeze_received(decoded, trace.erased), result))

    def test_aligned_puncturing(self):
        for size in [(480,854), (1080,1920), (33,51), (256,256)]:
            rows, cols, keep = layout(size, 'cpu', 48, aligned=True)
            self.assertTrue((keep % 2 == 0).all())
            self.assertLess(keep.max().item(), rows*cols*32)
            self.assertEqual(len(keep.unique()), uses(size,48))

    def test_gradient_through_iq_and_power(self):
        size = (32,32)
        trace = draw_trace(1,2,size,seed=20,snr_db=10,cbr_divisor=48)
        trace.erased[0,1] = True
        raw = torch.randn_like(trace.noise, requires_grad=True)
        symbols = normalize(raw)
        received = transmit(symbols, size, trace, 48)
        torch.testing.assert_close(received[:,0], symbols[:,0]+trace.noise[:,0])
        received.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        self.assertGreater(raw.grad[:,0].norm().item(), 0)
        self.assertEqual(raw.grad[:,1].norm().item(), 0)
