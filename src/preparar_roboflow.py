"""Legacy command name for safe conversion of a local COCO dataset."""

import argparse
import json
from pathlib import Path

from src.data.prepare_dataset import prepare_coco_dataset


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Converte um dataset COCO local para deteção YOLO e crops de classificação."
    )
    parser.add_argument("--source", required=True, help="Pasta do dataset COCO")
    parser.add_argument("--output", required=True, help="Pasta de saída nova e ainda inexistente")
    parser.add_argument(
        "--class-aliases",
        help="JSON opcional com nomes originais mapeados para classes canónicas",
    )
    args = parser.parse_args()
    aliases = json.loads(Path(args.class_aliases).read_text(encoding="utf-8")) if args.class_aliases else {}
    output = prepare_coco_dataset(args.source, args.output, class_aliases=aliases)
    print(f"Dataset preparado em: {output}")


if __name__ == "__main__":
    main()