import unittest

import torch

from anchorjscc.channel import check_budget, uses
from anchorjscc.oneshot import SoftSynth
from anchorjscc.spatial import SwinJSCC
from experiments.matrix_round14 import ack_emit, periodic_receive, chunk_apply, cases, capacity


class RateOutage(unittest.TestCase):
    def test_no_recovery_without_decode(self):
        import pandas as pd
        from experiments.report_round14 import account_outage

        rows = pd.DataFrame([dict(method=method, kind='awgn', snr=snr, mask='m40',
                                  psnr=12., received=7, events=1, eligible=4, first=12., p5=12.)
                             for method, snr in [('x265-IDR', 5), ('x265-IDR', 10), ('Soft-Synth', 5)]])
        result = account_outage(rows)
        self.assertEqual(result.received.tolist(), [0, 7, 7])
        self.assertEqual(result.events.tolist(), [0, 1, 1])
        self.assertEqual(result['first'].isna().tolist(), [True, False, False])
        self.assertTrue(result[['psnr', 'mask']].equals(rows[['psnr', 'mask']]))
        pd.testing.assert_frame_equal(result, account_outage(result))


class Round14(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(146)
        self.video = torch.rand(1, 18, 3, 80, 96)
        self.size = self.video.shape[-2:]
        self.model = SoftSynth(SwinJSCC('small', 128, stable=True)).eval()

    @torch.no_grad()
    def test_ack_observes_only_previous_outcomes(self):
        mask = torch.zeros(1, 18, dtype=torch.bool)
        clean = self.model.emit(self.video)
        self.assertTrue(torch.equal(clean, ack_emit(self.model, self.video, mask)))
        mask[:, 3:6] = True
        changed = ack_emit(self.model, self.video, mask)
        check_budget(changed, self.size, 128)
        self.assertTrue(torch.equal(clean[:, :4], changed[:, :4]))
        self.assertFalse(torch.equal(clean[:, 4], changed[:, 4]))

    @torch.no_grad()
    def test_refresh(self):
        packet = chunk_apply(self.model.emit, self.video, 16)
        check_budget(packet, self.size, 128)
        self.assertTrue(torch.equal(packet[:,16:], self.model.emit(self.video[:,16:])))
        mask = torch.zeros(1, 18, dtype=torch.bool)
        decoded = self.model.spatial(packet[0], self.size)[None]
        reference = periodic_receive(self.model, decoded, packet, mask, self.size)
        mask[:, :16] = True
        changed = periodic_receive(self.model, decoded, packet, mask, self.size)
        self.assertTrue(torch.equal(reference[:,16:], changed[:,16:]))
        mask[:, 16] = True
        lost = periodic_receive(self.model, decoded, packet, mask, self.size)
        self.assertTrue(torch.equal(lost[:,15], lost[:,16]))

    def test_deadlines(self):
        for size in [(480,854), (540,960), (1080,1920)]:
            budget = uses(size,128)*3
            self.assertTrue(capacity(size,5) < budget < capacity(size,10) < capacity(size,15))
        with self.assertRaises(ValueError):
            list(cases(self.video, 605, ['probe8']))
        mask = dict(cases(self.video, 605, ['probe8'], 2))['probe8']
        self.assertEqual(mask.nonzero()[:,1].tolist(), list(range(2,10)))
