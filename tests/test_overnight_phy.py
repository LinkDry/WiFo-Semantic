import unittest

import numpy as np

from wifo_semantic.overnight_phy import phase_metrics, simulate


class OvernightLinkTests(unittest.TestCase):
    def test_mrt_matches_channel_norm_and_coherent_qpsk(self):
        channel = np.array([[[[1+2j, 2-3j, -1j]]]])
        bits = np.array([[[[[0, 1]], [[1, 0]]]]])
        noise = np.zeros((1, 1, 2, 1))
        result = simulate(channel, channel, bits, noise, 0.25)
        np.testing.assert_allclose(result.sinr, (abs(channel)**2).sum() / 0.25)
        self.assertFalse(result.errors.any())

    def test_lmmse_recovers_symbols_after_a_nondiagonal_channel(self):
        predicted = np.array([[[[2, 0], [0, 1]]]], dtype=complex)
        actual = np.array([[[[0, 1j], [1j, 0]]]])
        bits = np.array([[[[[0, 1], [1, 1]], [[1, 0], [0, 0]]]]])
        noise = np.zeros((1, 1, 2, 2))
        self.assertTrue(simulate(actual, predicted, bits, noise, 0.05).errors.any())
        self.assertFalse(simulate(actual, predicted, bits, noise, 0.05, observed=actual).errors.any())

    def test_phase_decomposition_keeps_inter_rx_error(self):
        actual = np.ones((1, 1, 2, 3), dtype=complex)
        predicted = actual * np.array([1j, -1j])[None, None, :, None]
        metrics = phase_metrics(actual, predicted)
        self.assertAlmostEqual(metrics['amp_nrmse'], 0)
        self.assertAlmostEqual(metrics['phase_deg'], 90)
        self.assertAlmostEqual(metrics['rx_rel_phase_deg'], 180)
