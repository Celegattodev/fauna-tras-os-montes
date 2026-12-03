import json
import shutil
import tempfile
import unittest
from pathlib import Path

import yaml
from PIL import Image

from src.data.prepare_dataset import prepare_coco_dataset


class PrepareCocoDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.source = self.root / "source"
        self._write_split("train", 1)
        self._write_split("valid", 2)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_split(self, split: str, image_id: int) -> None:
        split_dir = self.source / split
        split_dir.mkdir(parents=True, exist_ok=True)
        filename = f"image-{image_id}.jpg"
        Image.new("RGB", (32, 24), color=(20, 80, 120)).save(split_dir / filename)
        document = {
            "images": [
                {"id": image_id, "file_name": filename, "width": 32, "height": 24}
            ],
            "categories": [{"id": 5, "name": "lynx"}],
            "annotations": [
                {
                    "id": image_id,
                    "image_id": image_id,
                    "category_id": 5,
                    "bbox": [4, 5, 12, 10],
                }
            ],
        }
        (split_dir / "_annotations.coco.json").write_text(
            json.dumps(document), encoding="utf-8"
        )

    def test_creates_yolo_and_classification_splits_without_mutating_source(self) -> None:
        output = self.root / "prepared"

        prepare_coco_dataset(self.source, output)

        data_config = yaml.safe_load(
            (output / "detect" / "data.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(data_config["names"], ["lynx"])
        self.assertEqual(data_config["train"], "images/train")
        self.assertEqual(data_config["val"], "images/val")
        train_label = next((output / "detect" / "labels" / "train").glob("*.txt"))
        self.assertTrue(train_label.read_text(encoding="utf-8").startswith("0 "))
        self.assertEqual(
            len(list((output / "classify" / "train" / "lynx").glob("*.jpg"))), 1
        )
        self.assertEqual(
            len(list((output / "classify" / "val" / "lynx").glob("*.jpg"))), 1
        )
        self.assertTrue((self.source / "train" / "image-1.jpg").is_file())
        self.assertTrue((self.source / "valid" / "image-2.jpg").is_file())

    def test_applies_explicit_category_aliases(self) -> None:
        output = self.root / "aliased"

        prepare_coco_dataset(self.source, output, class_aliases={"lynx": "felid"})

        data_config = yaml.safe_load(
            (output / "detect" / "data.yaml").read_text(encoding="utf-8")
        )
        self.assertEqual(data_config["names"], ["felid"])
        self.assertTrue((output / "classify" / "train" / "felid").is_dir())

    def test_requires_existing_splits_and_cleans_failed_output(self) -> None:
        shutil.rmtree(self.source / "valid")
        output = self.root / "incomplete"

        with self.assertRaisesRegex(ValueError, "train e val/valid"):
            prepare_coco_dataset(self.source, output)

        self.assertFalse(output.exists())

    def test_does_not_overwrite_existing_output(self) -> None:
        output = self.root / "existing"
        output.mkdir()
        marker = output / "keep.txt"
        marker.write_text("keep", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            prepare_coco_dataset(self.source, output)

        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")


if __name__ == "__main__":
    unittest.main()
