from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from wifo_semantic.stage3_train import training_split


class SplitTests(unittest.TestCase):
    def test_city_partition_does_not_cross_calibration_or_validation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for city in ('alfa', 'beta', 'gamma', 'held'):
                directory = root/'leftImg8bit'/'train'/city
                directory.mkdir(parents=True)
                for index in range(4):
                    (directory/f'{city}_000000_{index:06d}_leftImg8bit.png').touch()
            val = root/'leftImg8bit'/'val'/'val_city'
            val.mkdir(parents=True)
            (val/'val_city_000000_000001_leftImg8bit.png').touch()
            train, dev = training_split(root, ['held_000000_000000_leftImg8bit.png'], train_count=5, dev_count=4)
            self.assertEqual((len(train), len(dev)), (5, 4))
            train_cities = {Path(record['file_name']).parent.name for record in train}
            dev_cities = {Path(record['file_name']).parent.name for record in dev}
            self.assertFalse(train_cities & dev_cities)
            self.assertFalse((train_cities | dev_cities) & {'held','val_city'})
            self.assertEqual((train,dev), training_split(root, ['held_000000_000000_leftImg8bit.png'], train_count=5, dev_count=4))
