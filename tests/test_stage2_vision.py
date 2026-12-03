import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wifo_semantic.stage2_vision import CITYSCAPES_CLASSES, cityscapes_evaluation_context, cityscapes_records


class CityscapesInputTests(unittest.TestCase):
    def create_files(self, root, split, city, identifier, *, label=True):
        image = root / "leftImg8bit" / split / city / f"{identifier}_leftImg8bit.png"
        target = root / "gtFine" / split / city / f"{identifier}_gtFine_instanceIds.png"
        for path in (image, target) if label else (image,):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        return image

    def test_validation_pairs_exclude_training_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            first = self.create_files(root, "val", "frankfurt", "frankfurt_000001_000002")
            second = self.create_files(root, "val", "lindau", "lindau_000003_000004")
            self.create_files(root, "train", "aachen", "aachen_000000_000001")
            rows = cityscapes_records(root, expected_count=2)
            self.assertEqual([row["file_name"] for row in rows], [str(first), str(second)])

    def test_rejects_missing_pairs_and_incomplete_split(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_files(root, "val", "lindau", "lindau_000001_000001", label=False)
            with self.assertRaisesRegex(ValueError, "matching"):
                cityscapes_records(root, expected_count=1)
            self.create_files(root, "val", "lindau", "lindau_000001_000001")
            with self.assertRaisesRegex(ValueError, "500"):
                cityscapes_records(root)

    @unittest.skipUnless(os.environ.get("STAGE2_EVAL_SMOKE"), "requires the isolated Detectron2 environment")
    def test_official_evaluator_accepts_an_exact_synthetic_mask(self):
        import numpy as np
        from PIL import Image
        import torch

        from detectron2.data import MetadataCatalog
        from detectron2.evaluation import CityscapesInstanceEvaluator
        from detectron2.structures import Instances

        with TemporaryDirectory() as directory:
            city = Path(directory) / "val" / "frankfurt"
            city.mkdir(parents=True)
            stem = "frankfurt_000000_000001"
            instance_ids = np.zeros((32, 32), dtype=np.uint16)
            instance_ids[1:31, 1:31] = 26001
            Image.fromarray(instance_ids).save(city / f"{stem}_gtFine_instanceIds.png")
            dataset = "wifo_stage2_evaluator_fixture"
            MetadataCatalog.get(dataset).set(thing_classes=list(CITYSCAPES_CLASSES), gt_dir=str(city.parent))
            prediction = Instances(instance_ids.shape)
            prediction.pred_classes = torch.tensor([CITYSCAPES_CLASSES.index("car")])
            prediction.scores = torch.tensor([0.99])
            prediction.pred_masks = torch.from_numpy((instance_ids == 26001)[None])
            evaluator = CityscapesInstanceEvaluator(dataset)
            evaluator.reset()
            evaluator.process([{"file_name": str(city / f"{stem}_leftImg8bit.png")}], [{"instances": prediction}])
            with cityscapes_evaluation_context():
                scores = evaluator.evaluate()["segm"]
            self.assertAlmostEqual(scores["AP"], 100)
            self.assertAlmostEqual(scores["AP50"], 100)
