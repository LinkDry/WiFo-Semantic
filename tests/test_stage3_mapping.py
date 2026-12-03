import unittest

import numpy as np

from wifo_semantic.stage2_baseband import link, quantize
from wifo_semantic.stage3_mapping import PriorityMapping, pairing, random_priority


class MappingTests(unittest.TestCase):
    def test_random_priority_is_reproducible_and_unique(self):
        first = random_priority(48, 71)
        np.testing.assert_array_equal(first, random_priority(48, 71))
        self.assertFalse(np.array_equal(first, random_priority(48, 83)))
        np.testing.assert_array_equal(np.sort(first), np.arange(48))

    def test_bijection_and_budget_with_padding(self):
        features = np.linspace(-1, 1, 15, dtype=np.float32).reshape(1, -1)
        forecast = np.array([1, 3, 4, 2, 8, 5], np.complex64).reshape(1, 6, 1)
        noise = np.zeros((1, 5, 6), np.complex64)
        mapping = PriorityMapping([2, 0, 1])
        plain = link(features, forecast, forecast, noise)
        mapped = link(features, forecast, forecast, noise, mapping=mapping)
        np.testing.assert_array_equal(mapped.received, quantize(features)[1])
        self.assertEqual(mapped.bit_errors, 0)
        for field in ('data_re', 'payload_bits', 'padding_bits', 'side_bits'):
            self.assertEqual(getattr(mapped, field), getattr(plain, field))

    def test_gives_top_channel_the_reliable_tone_pair(self):
        feature = np.linspace(-1, 1, 8, dtype=np.float32)[None]
        predicted = np.asarray([4, 1, 3, 2], dtype=np.complex64).reshape(1, 4, 1)
        actual = predicted * np.asarray([1, -1, 1, -1], dtype=np.complex64).reshape(1, 4, 1)
        received = link(feature, actual, predicted, np.zeros((1, 4, 4)), mapping=PriorityMapping([1, 0]))
        np.testing.assert_array_equal(received.received[:, 4:], quantize(feature)[1][:, 4:])
        self.assertEqual(received.bit_errors, 16)

    def test_pairing_changes_bindings_but_not_trajectory_set(self):
        original = np.random.default_rng(10).permutation(1000)[:500]
        first, second = (original[pairing(500, seed)] for seed in (20261204, 20261205))
        np.testing.assert_array_equal(np.sort(first), np.sort(original))
        np.testing.assert_array_equal(np.sort(second), np.sort(original))
        self.assertFalse(np.array_equal(first, second))
        self.assertEqual(np.count_nonzero(first == original), 0)
