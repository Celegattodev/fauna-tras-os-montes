import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from PIL import Image

from src.training import train_from_config


class FakeYOLO:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.trainer = None

    def train(self, **arguments: object) -> None:
        run_dir = Path(str(arguments["project"])) / str(arguments["name"])
        weights_dir = run_dir / "weights"
        weights_dir.mkdir(parents=True)
        (weights_dir / "best.pt").write_bytes(b"mock weights")
        (run_dir / "results.csv").write_text("epoch,metric\n1,1.0\n", encoding="utf-8")
        self.trainer = types.SimpleNamespace(save_dir=run_dir)


class LocalTrainingTests(unittest.TestCase):
    def test_auto_trains_available_detection_and_classification_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            config_path = project_root / "configs" / "config.yaml"
            config_path.parent.mkdir(parents=True)
            dataset_root = project_root / "data" / "incoming" / "wildlife"
            for split, image_id in (("train", 1), ("valid", 2)):
                split_dir = dataset_root / "lynx-coco" / split
                split_dir.mkdir(parents=True)
                filename = f"lynx-{image_id}.jpg"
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
            for split in ("train", "valid"):
                fox_dir = dataset_root / "fox-folder" / split / "fox"
                fox_dir.mkdir(parents=True)
                (fox_dir / f"fox-{split}.jpg").write_bytes(b"mock image")
            config = {
                "paths": {"models": "models", "runs": "runs", "processed": "data/processed"},
                "dataset": {
                    "input_dir": "data/incoming",
                    "task": "auto",
                    "detection_model": "detector.pt",
                    "classification_model": "classifier.pt",
                    "epochs": 1,
                },
            }
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            fake_ultralytics = types.SimpleNamespace(YOLO=FakeYOLO)

            with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}), patch(
                "src.training._cuda_available", return_value=False
            ):
                outputs = train_from_config(config_path, dataset_path=dataset_root)

            self.assertEqual(len(outputs), 2)
            self.assertEqual(
                {prefix for prefix in ("detect", "classify") if any(
                    path.name.startswith(f"{prefix}-") for path in outputs
                )},
                {"detect", "classify"},
            )
            self.assertTrue(all((path / "best.pt").is_file() for path in outputs))
            self.assertTrue(all((path / "results.csv").is_file() for path in outputs))
            self.assertTrue(any((path / "classes.json").is_file() for path in outputs))
            self.assertTrue(any((path / "data.yaml").is_file() for path in outputs))
            classification_model = next(path for path in outputs if path.name.startswith("classify-"))
            self.assertEqual(
                json.loads((classification_model / "classes.json").read_text(encoding="utf-8")),
                ["fox", "lynx"],
            )
            classes = yaml.safe_load(
                (classification_model / "training_config.yaml").read_text(encoding="utf-8")
            )
            self.assertEqual(classes["task"], "classify")
            prepared_roots = list((project_root / "data" / "processed" / "datasets").iterdir())
            self.assertTrue((prepared_roots[0] / "classify" / "train" / "lynx").is_dir())
            self.assertTrue((prepared_roots[0] / "classify" / "train" / "fox").is_dir())

    def test_auto_merges_species_folder_datasets_from_incoming_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            project_root = Path(temporary_directory)
            config_path = project_root / "configs" / "config.yaml"
            config_path.parent.mkdir(parents=True)
            incoming = project_root / "data" / "incoming"
            for species in ("fox", "lynx"):
                for split in ("train", "val"):
                    class_dir = incoming / species / split / species
                    class_dir.mkdir(parents=True)
                    (class_dir / f"{species}-{split}.jpg").write_bytes(b"mock image")
            config = {
                "paths": {"models": "models", "runs": "runs", "processed": "data/processed"},
                "dataset": {
                    "input_dir": "data/incoming",
                    "task": "auto",
                    "classification_model": "classifier.pt",
                    "epochs": 1,
                },
            }
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            fake_ultralytics = types.SimpleNamespace(YOLO=FakeYOLO)

            with patch.dict(sys.modules, {"ultralytics": fake_ultralytics}), patch(
                "src.training._cuda_available", return_value=False
            ):
                outputs = train_from_config(config_path)

            self.assertEqual(len(outputs), 1)
            self.assertTrue(outputs[0].name.startswith("classify-"))
            self.assertEqual(
                json.loads((outputs[0] / "classes.json").read_text(encoding="utf-8")),
                ["fox", "lynx"],
            )


if __name__ == "__main__":
    unittest.main()
