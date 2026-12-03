"""Train local Ultralytics detection and classification datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from src.data.prepare_dataset import prepare_coco_dataset

TASK_SETTINGS = {
    "detect": {
        "model_key": "detection_model",
        "imgsz_key": "detection_imgsz",
        "batch_key": "detection_batch",
    },
    "classify": {
        "model_key": "classification_model",
        "imgsz_key": "classification_imgsz",
        "batch_key": "classification_batch",
    },
}


def _read_config(config_path: Path) -> dict[str, Any]:
    with config_path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Configuração inválida ou vazia: {config_path}")
    return config


def _has_class_splits(dataset_dir: Path) -> bool:
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    valid_dir = dataset_dir / "valid"
    return (
        train_dir.is_dir()
        and (val_dir.is_dir() or valid_dir.is_dir())
        and any(
            path.is_dir()
            and any(image.is_file() for image in path.rglob("*"))
            for path in train_dir.iterdir()
        )
    )


def _classification_sources(source_dir: Path) -> list[Path]:
    candidates = [source_dir, *(path for path in source_dir.rglob("*") if path.is_dir())]
    return [candidate for candidate in candidates if _has_class_splits(candidate)]


def _merge_classification_sources(
    source_dirs: list[Path],
    output_dir: Path,
    class_aliases: dict[str, str],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=False)
    split_names = {"train": "train", "val": "val", "valid": "val", "test": "test"}
    copied = 0
    for source_dir in source_dirs:
        for source_split, output_split in split_names.items():
            split_dir = source_dir / source_split
            if not split_dir.is_dir():
                continue
            for class_dir in (path for path in split_dir.iterdir() if path.is_dir()):
                class_name = class_aliases.get(class_dir.name, class_dir.name)
                for image_path in class_dir.rglob("*"):
                    if not image_path.is_file() or image_path.suffix.lower() not in {
                        ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
                    }:
                        continue
                    identity = f"{source_dir.resolve()}|{image_path.relative_to(source_dir)}"
                    prefix = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:10]
                    destination = output_dir / output_split / class_name / f"{prefix}_{image_path.name}"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(image_path, destination)
                    copied += 1
    if not copied:
        shutil.rmtree(output_dir)
        raise ValueError(f"Não encontrei imagens classificáveis em {source_dirs}.")
    return output_dir


def _dataset_sources(
    source_dir: Path,
    processed_dir: Path,
    class_aliases: dict[str, str],
) -> dict[str, Path]:
    """Resolve available local formats without changing the source dataset."""
    source_dir = source_dir.resolve()
    coco_files = list(source_dir.rglob("_annotations.coco.json"))
    if coco_files:
        dataset_name = source_dir.name
        prepared_dir = processed_dir / (
            f"{dataset_name}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        )
        prepared_dir.parent.mkdir(parents=True, exist_ok=True)
        prepared_dir = prepare_coco_dataset(
            source_dir, prepared_dir, class_aliases=class_aliases
        )
        folder_sources = _classification_sources(source_dir)
        if folder_sources:
            _merge_classification_sources(
                folder_sources,
                prepared_dir / "classify-folder-data",
                class_aliases,
            )
            _merge_classification_sources(
                [prepared_dir / "classify", prepared_dir / "classify-folder-data"],
                prepared_dir / "classify-combined",
                {},
            )
            shutil.rmtree(prepared_dir / "classify")
            shutil.rmtree(prepared_dir / "classify-folder-data")
            (prepared_dir / "classify-combined").rename(prepared_dir / "classify")
        return {
            "detect": prepared_dir / "detect",
            "classify": prepared_dir / "classify",
        }

    sources: dict[str, Path] = {}
    detection_dir = source_dir / "detect"
    if (detection_dir / "data.yaml").is_file():
        sources["detect"] = detection_dir
    elif (source_dir / "data.yaml").is_file():
        sources["detect"] = source_dir

    folder_sources = _classification_sources(source_dir)
    if folder_sources:
        prepared_dir = processed_dir / (
            f"{source_dir.name}-classification-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
        )
        prepared_dir.parent.mkdir(parents=True, exist_ok=True)
        sources["classify"] = _merge_classification_sources(
            folder_sources, prepared_dir, class_aliases
        )
    return sources


def _validate_dataset(dataset_dir: Path, task: str) -> Path:
    if task == "detect":
        data_yaml = dataset_dir / "data.yaml"
        if not data_yaml.is_file():
            raise FileNotFoundError(f"Dataset de deteção sem data.yaml: {data_yaml}")
        with data_yaml.open(encoding="utf-8") as file:
            data_config = yaml.safe_load(file)
        if not isinstance(data_config, dict) or not data_config.get("names"):
            raise ValueError(f"data.yaml precisa definir os nomes das classes: {data_yaml}")
        if not data_config.get("train") or not data_config.get("val"):
            raise ValueError(f"data.yaml precisa definir train e val: {data_yaml}")
        return data_yaml

    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    valid_dir = dataset_dir / "valid"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Dataset de classificação sem divisão train: {train_dir}")
    if not val_dir.is_dir() and not valid_dir.is_dir():
        raise FileNotFoundError(f"Dataset precisa de val/ ou valid/: {dataset_dir}")
    for split_dir in (train_dir, val_dir if val_dir.is_dir() else valid_dir):
        classes = [path for path in split_dir.iterdir() if path.is_dir()]
        if not classes:
            raise ValueError(f"Não encontrei pastas de classes em {split_dir}.")
    return dataset_dir


def _ultralytics_classification_root(
    dataset_dir: Path, processed_dir: Path
) -> Path:
    if (dataset_dir / "val").is_dir():
        return dataset_dir
    staged_dir = processed_dir / (
        f"classification-valid-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    )
    staged_dir.mkdir(parents=True, exist_ok=False)
    for split_name in ("train", "valid", "test"):
        split_dir = dataset_dir / split_name
        if split_dir.is_dir():
            shutil.copytree(split_dir, staged_dir / split_name)
    (staged_dir / "valid").rename(staged_dir / "val")
    return staged_dir


def _train_one(
    config: dict[str, Any],
    config_path: Path,
    dataset_dir: Path,
    task: str,
) -> Path:
    from ultralytics import YOLO

    dataset_config = config.get("dataset", {})
    task_settings = TASK_SETTINGS[task]
    data_path = _validate_dataset(dataset_dir, task)
    processed_dir = _project_path(
        config_path, config.get("paths", {}).get("processed", "data/processed")
    )
    if task == "classify":
        data_path = _ultralytics_classification_root(dataset_dir, processed_dir)

    model_name = dataset_config.get(task_settings["model_key"])
    if not model_name:
        raise ValueError(f"Falta dataset.{task_settings['model_key']} em configs/config.yaml.")
    model = YOLO(model_name)

    run_name = f"{task}-{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
    runs_dir = _project_path(
        config_path, config.get("paths", {}).get("runs", "runs")
    ) / "ultralytics"
    train_args: dict[str, Any] = {
        "data": str(data_path),
        "epochs": int(dataset_config.get("epochs", 50)),
        "imgsz": int(dataset_config.get(task_settings["imgsz_key"], 640)),
        "batch": int(dataset_config.get(task_settings["batch_key"], 16)),
        "workers": int(dataset_config.get("workers", 2)),
        "cache": dataset_config.get("cache", False),
        "patience": int(dataset_config.get("patience", 15)),
        "seed": int(dataset_config.get("seed", 42)),
        "device": "0" if _cuda_available() else "cpu",
        "project": str(runs_dir / task),
        "name": run_name,
        "exist_ok": False,
    }
    print(f"Treino local: {task} | dataset: {dataset_dir} | device: {train_args['device']}")
    model.train(**train_args)

    run_dir = Path(model.trainer.save_dir)
    best_weights = run_dir / "weights" / "best.pt"
    metrics_file = run_dir / "results.csv"
    if not best_weights.is_file() or not metrics_file.is_file():
        raise FileNotFoundError(f"Treino sem pesos ou métricas completos em {run_dir}.")

    models_dir = _project_path(
        config_path, config.get("paths", {}).get("models", "models")
    )
    output_dir = models_dir / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(best_weights, output_dir / "best.pt")
    shutil.copy2(metrics_file, output_dir / "results.csv")
    if task == "detect":
        shutil.copy2(data_path, output_dir / "data.yaml")
    if task == "classify":
        class_names = sorted(path.name for path in (data_path / "train").iterdir() if path.is_dir())
        (output_dir / "classes.json").write_text(
            json.dumps(class_names, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (output_dir / "training_config.yaml").write_text(
        yaml.safe_dump(train_args | {"model": model_name, "task": task}, sort_keys=False),
        encoding="utf-8",
    )
    print(f"Modelo e resultados guardados em: {output_dir}")
    return output_dir


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def _project_path(config_path: Path, configured_path: str | Path) -> Path:
    path = Path(configured_path)
    return path if path.is_absolute() else config_path.parent.parent / path


def train_from_config(
    config_path: str | Path,
    task: str | None = None,
    dataset_path: str | Path | None = None,
) -> list[Path]:
    """Train available tasks from a local COCO, YOLO, or image-folder dataset."""
    config_path = Path(config_path).resolve()
    config = _read_config(config_path)
    dataset_config = config.get("dataset", {})
    selected_task = task or dataset_config.get("task", "auto")
    if selected_task not in (*TASK_SETTINGS, "auto"):
        raise ValueError("A tarefa deve ser 'detect', 'classify' ou 'auto'.")

    source_path = Path(dataset_path or dataset_config.get("input_dir", "data/incoming"))
    if not source_path.is_absolute():
        source_path = config_path.parent.parent / source_path
    if not source_path.is_dir():
        raise FileNotFoundError(f"Pasta de datasets não encontrada: {source_path}")
    source_dirs = (
        [source_path]
        if dataset_path
        or list(source_path.rglob("_annotations.coco.json"))
        or _classification_sources(source_path)
        or (source_path / "data.yaml").is_file()
        or (source_path / "detect" / "data.yaml").is_file()
        else sorted(path for path in source_path.iterdir() if path.is_dir() and not path.name.startswith("."))
    )
    if not source_dirs:
        raise FileNotFoundError(f"Não encontrei datasets dentro de {source_path}.")

    processed_dir = _project_path(
        config_path, config.get("paths", {}).get("processed", "data/processed")
    ) / "datasets"
    aliases = dataset_config.get("class_aliases", {})
    trained_models: list[Path] = []
    for source_dir in source_dirs:
        sources = _dataset_sources(source_dir, processed_dir, aliases)
        tasks = list(TASK_SETTINGS) if selected_task == "auto" else [selected_task]
        available = [current_task for current_task in tasks if current_task in sources]
        if not available:
            raise ValueError(
                f"Nenhum dataset compatível para {selected_task} em {source_dir}. "
                "Use COCO com train/val, YOLO com data.yaml, ou pastas train/val por classe."
            )
        for current_task in available:
            trained_models.append(
                _train_one(config, config_path, sources[current_task], current_task)
            )
    return trained_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina modelos com datasets locais.")
    parser.add_argument("--config", default="configs/config.yaml", help="Configuração YAML")
    parser.add_argument("--dataset", help="Pasta de um dataset; por padrão usa dataset.input_dir")
    parser.add_argument("--task", choices=("auto", "detect", "classify"))
    args = parser.parse_args()
    outputs = train_from_config(args.config, task=args.task, dataset_path=args.dataset)
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
