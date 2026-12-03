"""Prepare COCO exports for local YOLO detection and image classification."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

SPLIT_NAMES = {
    "train": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


def _split_for(annotation_file: Path, source_root: Path) -> str:
    for parent in annotation_file.parents:
        if parent == source_root.parent:
            break
        split = SPLIT_NAMES.get(parent.name.lower())
        if split:
            return split
    raise ValueError(
        f"Não consegui inferir o split de {annotation_file}. "
        "Coloque as anotações dentro de train/, val/valid/ ou test/."
    )


def _safe_source_image(source_root: Path, annotation_file: Path, filename: str) -> Path:
    image_path = (annotation_file.parent / filename).resolve()
    try:
        image_path.relative_to(source_root.resolve())
    except ValueError as exc:
        raise ValueError(f"Caminho de imagem fora do dataset: {filename}") from exc
    if not image_path.is_file():
        raise FileNotFoundError(f"Imagem referenciada no COCO não encontrada: {image_path}")
    return image_path


def prepare_coco_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    class_aliases: dict[str, str] | None = None,
    padding: float = 0.05,
) -> Path:
    """Convert COCO annotations into a YOLO dataset and matching classification crops.

    The source is never modified. The destination must not already exist.
    Category names are preserved unless the caller explicitly supplies aliases.
    """
    source_root = Path(source_dir).resolve()
    destination = Path(output_dir).resolve()
    annotation_files = sorted(source_root.rglob("_annotations.coco.json"))
    if not source_root.is_dir() or not annotation_files:
        raise FileNotFoundError(
            f"Não encontrei _annotations.coco.json dentro de {source_root}."
        )
    if destination.exists():
        raise FileExistsError(f"A saída já existe; escolha outro destino: {destination}")
    if not 0 <= padding <= 1:
        raise ValueError("padding deve estar entre 0 e 1.")

    documents: list[tuple[Path, str, dict[str, Any]]] = []
    category_names: set[str] = set()
    for annotation_file in annotation_files:
        split = _split_for(annotation_file, source_root)
        with annotation_file.open(encoding="utf-8") as file:
            document = json.load(file)
        categories = document.get("categories", [])
        if not categories:
            raise ValueError(f"O COCO não define categorias: {annotation_file}")
        for category in categories:
            original_name = str(category["name"])
            category_names.add((class_aliases or {}).get(original_name, original_name))
        documents.append((annotation_file, split, document))

    names = sorted(category_names)
    if not names:
        raise ValueError("O dataset COCO não possui nomes de classes.")
    class_ids = {name: index for index, name in enumerate(names)}
    annotations_by_image: dict[int | str, list[dict[str, Any]]]

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.mkdir()
    detection_root = destination / "detect"
    classification_root = destination / "classify"
    image_counts: dict[str, int] = defaultdict(int)
    crop_counts: dict[str, int] = defaultdict(int)

    try:
        for annotation_file, split, document in documents:
            categories = {
                category["id"]: (class_aliases or {}).get(
                    str(category["name"]), str(category["name"])
                )
                for category in document["categories"]
            }
            annotations_by_image = defaultdict(list)
            for annotation in document.get("annotations", []):
                annotations_by_image[annotation["image_id"]].append(annotation)

            for image_data in document.get("images", []):
                source_image = _safe_source_image(
                    source_root, annotation_file, str(image_data["file_name"])
                )
                relative_annotation = annotation_file.relative_to(source_root).as_posix()
                identity = f"{relative_annotation}|{image_data['file_name']}"
                unique_prefix = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:10]
                output_name = f"{unique_prefix}_{source_image.name}"
                image_output = detection_root / "images" / split / output_name
                label_output = detection_root / "labels" / split / f"{Path(output_name).stem}.txt"
                image_output.parent.mkdir(parents=True, exist_ok=True)
                label_output.parent.mkdir(parents=True, exist_ok=True)

                with Image.open(source_image) as image:
                    image_width, image_height = image.size
                    if image_width < 1 or image_height < 1:
                        raise ValueError(f"Dimensões inválidas: {source_image}")
                    labels: list[str] = []
                    for annotation_index, annotation in enumerate(
                        annotations_by_image.get(image_data["id"], [])
                    ):
                        category_name = categories.get(annotation["category_id"])
                        if category_name is None:
                            raise ValueError(
                                f"Categoria {annotation['category_id']} não definida em "
                                f"{annotation_file}."
                            )
                        x, y, width, height = map(float, annotation["bbox"])
                        left = max(0.0, x)
                        top = max(0.0, y)
                        right = min(float(image_width), x + width)
                        bottom = min(float(image_height), y + height)
                        box_width = right - left
                        box_height = bottom - top
                        if box_width <= 0 or box_height <= 0:
                            continue
                        center_x = (left + right) / (2 * image_width)
                        center_y = (top + bottom) / (2 * image_height)
                        width_norm = box_width / image_width
                        height_norm = box_height / image_height
                        labels.append(
                            f"{class_ids[category_name]} {center_x:.6f} "
                            f"{center_y:.6f} {width_norm:.6f} {height_norm:.6f}"
                        )

                        pad_x = box_width * padding
                        pad_y = box_height * padding
                        crop = image.convert("RGB").crop(
                            (
                                max(0, int(left - pad_x)),
                                max(0, int(top - pad_y)),
                                min(image_width, int(right + pad_x)),
                                min(image_height, int(bottom + pad_y)),
                            )
                        )
                        crop_name = f"{unique_prefix}_{annotation_index}.jpg"
                        crop_path = (
                            classification_root
                            / split
                            / category_name
                            / crop_name
                        )
                        crop_path.parent.mkdir(parents=True, exist_ok=True)
                        crop.save(crop_path, quality=95)
                        crop_counts[split] += 1

                shutil.copy2(source_image, image_output)
                label_output.write_text("\n".join(labels), encoding="utf-8")
                image_counts[split] += 1

        if image_counts["train"] == 0 or image_counts["val"] == 0:
            raise ValueError(
                "O dataset COCO precisa conter imagens nos splits train e val/valid; "
                "nenhuma divisão aleatória será criada automaticamente."
            )
        if crop_counts["train"] == 0 or crop_counts["val"] == 0:
            raise ValueError(
                "São necessárias caixas anotadas em train e val/valid para gerar "
                "recortes de classificação."
            )

        detection_data = {
            "path": detection_root.as_posix(),
            "train": "images/train",
            "val": "images/val",
            "names": names,
        }
        if image_counts["test"]:
            detection_data["test"] = "images/test"
        (detection_root / "data.yaml").write_text(
            yaml.safe_dump(detection_data, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(destination)
        raise

    summary = {
        "source": str(source_root),
        "classes": names,
        "detection_images_by_split": dict(image_counts),
        "classification_crops_by_split": dict(crop_counts),
        "class_aliases": class_aliases or {},
    }
    (destination / "dataset_summary.yaml").write_text(
        yaml.safe_dump(summary, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return destination
