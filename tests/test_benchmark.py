import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wifo_semantic.benchmark import main


class BenchmarkTests(unittest.TestCase):
    def test_small_sweep_replays_exactly_and_pairs_budget(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            flags = ["--speeds", "0", "90", "--delays", "1", "4", "--trajectories", "4",
                     "--symbols", "5", "--nr", "2", "--nt", "2", "--carriers", "16", "--no-plot"]
            main([*flags, "--output", str(root / "one")])
            main([*flags, "--output", str(root / "two")])
            first = root / "one" / "metrics.csv"
            self.assertEqual(first.read_bytes(), (root / "two" / "metrics.csv").read_bytes())
            with first.open(newline="", encoding="utf-8") as result:
                rows = list(csv.DictReader(result))
            self.assertEqual(len(rows), 2 * 2 * 3)
            for row in rows:
                self.assertEqual(int(row["bit_count"]), 4 * 16 * 5 * 2 * 2)
                self.assertAlmostEqual(float(row["mean_tx_power"]), 1)
                self.assertAlmostEqual(float(row["noise_variance"]), 10**(-15/10))
                if row["method"] == "Oracle":
                    self.assertEqual(float(row["nmse"]), 0)
                    self.assertLess(float(row["iui_power"]), 1e-27)
