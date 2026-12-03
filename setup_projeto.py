import os
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DIRECTORIES = (
    "configs",
    "data/incoming",
    "data/sample_test",
    "data/raw",
    "data/external",
    "data/interim/megadetector",
    "data/processed/crops",
    "data/review/inbox",
    "data/review/corrected",
    "data/manifests",
    "notebooks",
    "src/data",
    "src/detection",
    "src/classification",
    "src/review",
    "src/evaluation",
    "models",
    "runs",
)

PACKAGE_DOCSTRINGS = {
    "src/data/__init__.py": "\"\"\"Leitura de metadados, sequências de captura e preparação de recortes.\"\"\"\n",
    "src/detection/__init__.py": "\"\"\"Integrações para localizar animais nas imagens de camera trap.\"\"\"\n",
    "src/classification/__init__.py": "\"\"\"Treino e inferência dos classificadores de espécies.\"\"\"\n",
    "src/review/__init__.py": "\"\"\"Seleção e gestão de previsões para revisão humana.\"\"\"\n",
    "src/evaluation/__init__.py": "\"\"\"Métricas, relatórios e avaliação dos modelos.\"\"\"\n",
}

for relative_path in DIRECTORIES:
    (BASE_DIR / relative_path).mkdir(parents=True, exist_ok=True)

for relative_path, content in PACKAGE_DOCSTRINGS.items():
    package_file = BASE_DIR / relative_path
    if not package_file.exists():
        package_file.write_text(content, encoding="utf-8")

for relative_path in (
    "data/sample_test/.gitkeep",
    "data/incoming/.gitkeep",
    "data/raw/.gitkeep",
    "data/external/.gitkeep",
    "data/interim/megadetector/.gitkeep",
    "data/processed/crops/.gitkeep",
    "data/review/inbox/.gitkeep",
    "data/review/corrected/.gitkeep",
    "data/manifests/.gitkeep",
    "models/.gitkeep",
    "runs/.gitkeep",
):
    (BASE_DIR / relative_path).touch(exist_ok=True)

print(f"Estrutura do projeto verificada em: {BASE_DIR}")