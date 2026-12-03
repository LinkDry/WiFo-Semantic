import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wifo_semantic.stage2_report import generate


class ReportTests(unittest.TestCase):
    def test_loaded_checkpoint_replaces_previous_blocked_status(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            for filename, contents in {
                "01_no_link_cityscapes.json": dict(images=500, ap=36, ap50=62, evaluation_s=500,
                                                    peak_allocated_mib=2500, peak_reserved_mib=6000),
                "02_link_config.json": dict(checkpoint_sha256="test-checkpoint"),
                "02_quantized_no_error.json": dict(images=500, ap=37, ap50=64, feature_mse=0.01,
                                                    seconds=500, peak_reserved_mib=6000),
            }.items():
                (output / filename).write_text(json.dumps(contents), encoding="utf-8")
            (output / "01_no_link_cityscapes.log").touch()
            generate(output)
            report = (output / "stage2_report.md").read_text(encoding="utf-8")
            self.assertIn("0/32", report)
            self.assertIn("37.00", report)
            self.assertIn("test-checkpoint", report)
            self.assertNotIn("401", report)
