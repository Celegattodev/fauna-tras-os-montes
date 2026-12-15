"""Leitura do config.yaml e caminhos do Drive."""
import importlib.util
from pathlib import Path

import yaml

RAIZ_REPO = Path(__file__).resolve().parent.parent
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def em_colab():
    return importlib.util.find_spec('google.colab') is not None


def carregar(caminho=None, base=None):
    """Lê o config.yaml. A pasta do Drive é `drive.base` no Colab e `drive.base_local` fora dele;
    `base` força outra pasta."""
    cfg = yaml.safe_load(open(caminho or RAIZ_REPO / 'config.yaml', encoding='utf-8'))
    raiz = Path(base or (cfg['drive']['base'] if em_colab() else cfg['drive'].get('base_local', cfg['drive']['base'])))
    cfg['caminhos'] = {'base': raiz, **{k: raiz / v for k, v in cfg['drive']['pastas'].items()}}
    return cfg


def listar_imagens(pasta):
    return sorted(p for p in Path(pasta).rglob('*') if p.suffix.lower() in IMG_EXTS)
