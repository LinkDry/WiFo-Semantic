import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from wifo_semantic.stage2_matching import ground_truth, match_image


@unittest.skipUnless(os.environ.get("STAGE2_EVAL_SMOKE"), "requires CityscapesScripts")
class CityscapesMatchingTests(unittest.TestCase):
    def test_matches_exact_official_records(self):
        from PIL import Image
        from cityscapesscripts.evaluation import evalInstanceLevelSemanticLabeling as evaluator
        from cityscapesscripts.evaluation.instances2dict import instances2dict
        from cityscapesscripts.helpers.labels import name2label

        with TemporaryDirectory() as temp:
            path = Path(temp)
            labels = np.zeros((28, 37), dtype=np.uint16)
            labels[:10, :] = 7
            labels[:10, 20:] = 24
            labels[10:25, :20] = 26000
            labels[10:25, 20:] = 26001
            masks = np.stack([labels == 26000, labels == 26001, labels == 7,
                              (labels == 26001) | (labels == 0), labels == 0,
                              labels == 30000, labels == 24])
            names = ["car", "car", "car", "car", "car", "car", "person"]
            scores = [0.9, 0.8, 0.7, 0.65, 0.4, 0.2, 0.1]
            label_file = path / "labels.png"
            Image.fromarray(labels).save(label_file)
            prefix = str(path / "pred")
            preds = {}
            for index, (mask, name, score) in enumerate(zip(masks, names, scores)):
                filename = f"{prefix}_{index}.png"
                Image.fromarray(mask.astype(np.uint8)*255).save(filename)
                preds[filename] = {"labelID": name2label[name].id, "conf": score}
            evaluator.setInstanceLabels(evaluator.args)
            originals = evaluator.filterGtInstances(instances2dict(str(label_file))[str(label_file)], evaluator.args)
            with Image.open(label_file) as image:
                expected = evaluator.assignGt2Preds(originals, image, preds, evaluator.args)
            computed = match_image(ground_truth(labels), masks, names, scores, prefix)
            self.assertEqual(computed, {"groundTruth": expected[0], "prediction": expected[1]})
