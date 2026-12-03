import unittest

import numpy as np

from wifo_semantic.phy import (
    Geometry,
    complex_normal,
    geometric_channel,
    qpsk,
    transmit,
)
from wifo_semantic.predictors import RxSlicePredictor, ar_forecast, persistence


class LinkTests(unittest.TestCase):
    def test_qpsk_gray_constellation_has_unit_power(self):
        bits = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        np.testing.assert_allclose(qpsk(bits),
                                   np.array([1+1j, 1-1j, -1+1j, -1-1j]) / np.sqrt(2))
        np.testing.assert_allclose(abs(qpsk(bits))**2, 1)

    def test_oracle_noiseless_round_trip_and_diagonalization(self):
        rng = np.random.default_rng(42)
        for nr, nt, carriers in [(2, 2, 16), (4, 4, 32), (3, 2, 1), (2, 3, 4)]:
            with self.subTest(rx=nr, tx=nt, carriers=carriers):
                true = complex_normal(rng, (3, carriers, nr, nt))
                streams = min(nr, nt)
                bits = rng.integers(0, 2, (3, carriers, 11, streams, 2))
                noise = np.zeros((3, carriers, 11, nr))
                result = transmit(true, true.copy(), bits, noise, tx_power=2.5, noise_var=0)
                diagonal = np.linalg.svd(true, compute_uv=False)[..., None, :] * np.eye(streams)
                np.testing.assert_allclose(result.effective, diagonal, atol=2e-14)
                np.testing.assert_array_equal(result.bits, bits)
                np.testing.assert_allclose(result.tx_sample_power, 2.5, atol=1e-14)

    def test_known_iui_sinr_and_phase_mismatch(self):
        pred = np.array([[[[3, 0], [0, 1]]]], dtype=complex)
        true = np.array([[[[3, 2], [1, 1]]]], dtype=complex)
        bits = np.zeros((1, 1, 1, 2, 2), dtype=int)
        noise = np.zeros((1, 1, 1, 2), dtype=complex)
        result = transmit(true, pred, bits, noise, tx_power=2, noise_var=0.5)
        np.testing.assert_allclose(result.iui.reshape(-1), [4, 1])
        np.testing.assert_allclose(result.sinr.reshape(-1), [9/4.5, 1/1.5])
        rotated = transmit(-pred, pred, bits, noise, tx_power=2, noise_var=0)
        np.testing.assert_array_equal(rotated.bits, 1 - bits)

    def test_complex_awgn_convention(self):
        noise = complex_normal(np.random.default_rng(521), (100_000,))
        self.assertAlmostEqual(float(abs(noise).dot(abs(noise))) / noise.size, 1, delta=0.015)
        self.assertAlmostEqual(float(noise.real.var()), 0.5, delta=0.01)


class ChannelTests(unittest.TestCase):
    def test_geometry_is_reproducible_frequency_selective_and_speed_sensitive(self):
        spec = Geometry(nr=3, nt=4, carriers=16)
        static = geometric_channel(spec, np.random.default_rng(7), 4, 8, 0)
        moving = geometric_channel(spec, np.random.default_rng(7), 4, 8, 120)
        repeat = geometric_channel(spec, np.random.default_rng(7), 4, 11, 120)
        self.assertEqual(moving.shape, (4, 8, 16, 3, 4))
        np.testing.assert_allclose(static[:, 0], static[:, -1])
        np.testing.assert_allclose(static[:, 0], moving[:, 0])
        np.testing.assert_allclose(repeat[:, :8], moving)
        self.assertFalse(np.allclose(moving[:, 0], moving[:, -1]))
        self.assertFalse(np.allclose(moving[:, :, 0], moving[:, :, -1]))


class PredictorTests(unittest.TestCase):
    def test_ar_recovers_complex_tone_from_history_only(self):
        tone = np.exp(1j * 0.24 * np.arange(24))[None, :, None, None, None]
        history = tone[:, :16]
        predicted = ar_forecast(history, 8, order=1, ridge=1e-9)
        np.testing.assert_allclose(predicted, tone[:, 16:], atol=1e-7)
        np.testing.assert_allclose(persistence(history, 8), np.repeat(history[:, -1:], 8, axis=1))
        self.assertFalse(np.allclose(persistence(history, 8), tone[:, 16:]))

    def test_miso_adapter_packs_rx_without_mixing_phase_or_future(self):
        values = np.arange(2*8*4*3*4).reshape(2, 8, 4, 3, 4)
        history = values + 1j * (1 + values[..., ::-1])
        seen = []

        def fake_model(batch, horizon):
            seen.append(batch.copy())
            return np.repeat(batch[:, -1:], horizon, axis=1) * 1j

        result = RxSlicePredictor(fake_model)(history, 3)
        expected = np.stack([history[trial, :, :, rx] for trial in range(2) for rx in range(3)])
        np.testing.assert_array_equal(seen[0], expected)
        np.testing.assert_array_equal(result, persistence(history, 3) * 1j)


if __name__ == '__main__':
    unittest.main()
