import unittest

import numpy as np

from wifo_semantic.stage2_link import noise_for_image
from wifo_semantic.stage3_mapping import PriorityMapping
from wifo_semantic.stage5 import METHODS, SNRS, calibration_sets, ranking_correlation, summarize_snr


class Stage5Tests(unittest.TestCase):
    def test_data_noise_keeps_legacy_15db_and_scales_same_draw(self):
        legacy = noise_for_image(7, 16, 4)
        np.testing.assert_array_equal(noise_for_image(7, 16, 4, data_snr_db=15), legacy)
        np.testing.assert_allclose(noise_for_image(7, 16, 4, data_snr_db=5), legacy*np.sqrt(10), rtol=1e-6)

    def test_explicit_bit_layout_and_inverse(self):
        forecast = np.asarray([1, 3, 2, 4]).reshape(1, 4, 1)
        words = np.asarray([[9, 6, 11]], dtype=np.uint8)
        for msb_first, expected in ((False, [[2, 2, 3, 1], [0, 1, 0, 2]]),
                                    (True, [[3, 1, 2, 2], [0, 2, 0, 1]])):
            mapper = PriorityMapping([0], msb_on_stronger_tone=msb_first)
            symbols, plan = mapper.pack(words, forecast, 2)
            np.testing.assert_array_equal(symbols[0], expected)
            np.testing.assert_array_equal(mapper.unpack(symbols, plan), words)

    def test_calibration_nested_sizes_and_independent_replicates(self):
        default = list(range(12))
        samples = calibration_sets(100, default)
        previous = set()
        for size in (4, 8, 12, 24, 48):
            group = set(samples[f'n{size}'])
            self.assertEqual(len(group), size)
            self.assertTrue(previous <= group)
            previous = group
        self.assertEqual(samples['n12'], default)
        self.assertEqual(samples, calibration_sets(100, default))
        replicates = [tuple(group) for name, group in samples.items() if name.startswith('rep')]
        self.assertEqual(len(set(replicates)), 3)
        self.assertNotIn(tuple(default), replicates)

    def test_spearman_uses_channel_ranks(self):
        self.assertEqual(ranking_correlation([2, 0, 1], [2, 0, 1]), 1.)
        self.assertEqual(ranking_correlation([2, 0, 1], [1, 0, 2]), -1.)
        self.assertEqual(ranking_correlation([2, 0, 1], [0, 2, 1]), .5)

    def test_summary_requires_every_seed_and_averages_completed_scores(self):
        rows = [dict(data_snr_db=snr, variant=method, ap=index, ap50=2*index, ber=.1,
                     feature_mse=.5, origin='inference')
                for snr in SNRS for index, method in enumerate(METHODS)]
        summary = summarize_snr(rows)
        self.assertEqual(len(summary), 24)
        random = next(row for row in summary if row['method']=='Random')
        self.assertEqual((random['ap'], random['ap50'], random['ap_seed_sd'], random['runs']), (4., 8., 1., 3))
        with self.assertRaisesRegex(ValueError, 'incomplete or duplicate'):
            summarize_snr([row for row in rows if row['variant'] != 'Random-71'])
