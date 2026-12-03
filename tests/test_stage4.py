from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wifo_semantic.overnight import write_csv
from wifo_semantic.stage4 import link_budget, job_plan, aggregate_case
from wifo_semantic.stage4_report import collect_rates, summarize_timing
from wifo_semantic.stage3_step1 import save_json


class PaperChecks(unittest.TestCase):
    def test_bits_and_ofdm_symbols_are_rate_specific(self):
        for width, bits in ((12, 393216), (24, 786432), (48, 1572864)):
            row = link_budget(width, 'D17')
            self.assertEqual(row['payload_bits_per_image'], bits)
            self.assertEqual(row['data_re_per_image'], bits // 2)
            self.assertEqual(row['ofdm_symbols_per_image'], bits // 64)
            self.assertEqual(row['pilot_re_per_image'], 8192)

    def test_perfect_has_no_pilot_snr_dependence(self):
        jobs = job_plan()
        self.assertEqual(len(jobs), 30)
        self.assertEqual(len(set(jobs)), len(jobs))
        self.assertEqual([key[1] for key in jobs if key[2] == 'Perfect'], [10, 10])

    def test_random_average_is_over_independent_scores(self):
        rows=[dict(ap=index, ap50=2*index, feature_mse=index/10, ber=index/100, images=500) for index in (1,2,3)]
        result=aggregate_case(rows)
        self.assertEqual(result['ap'], 2)
        self.assertEqual(result['ap_seed_sd'], 1)
        with self.assertRaises(ValueError):
            aggregate_case([dict(rows[0], images=499)])

    def test_summary_uses_measured_c48_and_explicit_oracle_reuse(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for width in (12, 24):
                output = root/f'C{width}'
                output.mkdir()
                rows = []
                for dataset, pilot, method in job_plan():
                    budget = link_budget(width, dataset)
                    rows.append(dict(dataset=dataset,pilot_snr_db=pilot,method=method,images=500,ap=pilot,ap50=pilot+1,
                                     feature_mse=.1,ber=.01,payload_bits=budget['payload_bits_per_image']*500,
                                     data_re=budget['data_re_per_image']*500,padding_bits=0,quantizer_side_bits=128*500,
                                     assumed_history_pilot_re_per_image=budget['pilot_re_per_image']))
                write_csv(output/'evaluations.csv',rows)
            summary=collect_rates(root,Path(__file__).resolve().parents[1]/'results')
            self.assertEqual(len(summary),72)
            oracle=next(row for row in summary if row['width']==12 and row['pilot_snr_db']==15 and row['method']=='Perfect')
            self.assertEqual((oracle['ap'],oracle['source']),(10,'stage4 pilot-invariant oracle reuse'))
            self.assertEqual({row['source'] for row in summary if row['width']==48},{'previous full Cityscapes evaluation'})

    def test_timing_rejects_incomplete_groups(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            save_json(root/'timing_config.json',dict(repetitions=2))
            write_csv(root/'timing_samples.csv',[dict(width=12,dataset='D5',image_position=1)])
            with self.assertRaisesRegex(ValueError,'missing or duplicated'):
                summarize_timing(root)
