import unittest

import numpy as np
import torch

from anchorjscc.channel import check_budget, uses
from experiments.fec_round15 import WLAN, capacity, envelope, valid
from experiments.ray_round15 import CACHE, intervene
from experiments.separation_round15 import chain


class Round15(unittest.TestCase):
    def test_envelope(self):
        for count in (10238, 12150):
            payload = bytes(capacity(count))
            frame = bytearray(envelope(payload, count))
            self.assertTrue(valid(frame))
            frame[2] ^= 1
            self.assertFalse(valid(frame))
            with self.assertRaises(ValueError):
                envelope(payload+b'X', count)

    @unittest.skipUnless((CACHE/'WiFiLDPC.h').exists(), 'Download the pinned WLAN matrix first')
    def test_parity_energy_and_recovery(self):
        codec = WLAN(CACHE/'WiFiLDPC.h', 'cpu')
        for size in ((480, 910), (540, 960)):
            count = uses(size, 128)
            signals, data, whitening = codec.modulate([b'ABC', bytes(capacity(count))], count, 0)
            check_budget(signals[None], size, 128)
            signals[:, 0, 0].neg_()
            ok, errors = codec.demodulate(signals, 10, data, whitening)
            self.assertTrue(ok.all())
            self.assertFalse(errors.any())

    def test_gop_break(self):
        np.testing.assert_array_equal(chain([1,0,0,1,0,1], [1,0,1,0,1,1]), [1,0,0,0,0,1])

    def test_controls_only(self):
        packet = torch.ones(1, 4, 64, 2)
        actual = -packet
        ideal, flow, scale = intervene(packet, actual, 10)
        self.assertEqual(flow.sum().item(), 4*14)
        self.assertEqual(scale.sum().item(), 4*6)
        self.assertTrue(torch.equal(ideal[:, :, 10:], actual[:, :, 10:]))
        self.assertTrue(torch.equal(ideal[:, :, :10], packet[:, :, :10]))
        self.assertTrue(torch.equal(actual, -packet))
