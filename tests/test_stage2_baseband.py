import unittest

import numpy as np

from wifo_semantic.stage2_baseband import link, quantize


class FixedQuantizationTests(unittest.TestCase):
    def test_upstream_quantizer_math(self):
        features = np.random.default_rng(20).normal(size=(2, 19)).astype(np.float32)
        symbols, decoded, _ = quantize(features)
        for index, row in enumerate(features):
            mean = row.mean()
            std = row.std(ddof=1)
            normalized = (row - mean) / std
            low, high = normalized.min(), normalized.max()
            step = (high - low) / 15
            zero = 15 - np.round(high / step)
            expected = np.clip(np.round(normalized / step) + zero, 0, 15)
            np.testing.assert_array_equal(symbols[index], expected)
            np.testing.assert_allclose(decoded[index], mean + std * np.clip((expected - zero) * step, low, high), atol=1e-7)

    def test_oracle_noiseless_roundtrip_even_with_padding(self):
        features = np.array([np.linspace(-1, 1, 17), np.full(17, 0.3)], dtype=np.float32)
        channel = np.full((2, 3, 4), 0.1 + 1j, dtype=np.complex64)
        noise = np.zeros((2, 12, 3), dtype=np.complex64)
        result = link(features, channel, channel, noise)
        np.testing.assert_array_equal(result.received, quantize(features)[1])
        self.assertEqual(result.bit_errors, 0)
        self.assertEqual(result.payload_bits, 2 * 17 * 4)
        self.assertEqual(result.padding_bits, 2 * (12 * 3 * 2 - 17 * 4))

    def test_known_phase_inversion_flips_every_bit(self):
        features = np.linspace(-0.8, 0.93, 5, dtype=np.float32)[None, :]
        channel = np.ones((1, 4, 2), dtype=np.complex64)
        noise = np.zeros((1, 3, 4), dtype=np.complex64)
        result = link(features, channel, -channel, noise)
        self.assertEqual(result.bit_errors, result.payload_bits)
