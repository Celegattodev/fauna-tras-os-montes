"""Leitura do config.yaml e caminhos do Drive."""
from pathlib import Path

import yaml

RAIZ_REPO = Path(__file__).resolve().parent.parent
IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def carregar(caminho=None, base=None):
    """Lê o config.yaml. `base` troca a pasta do Drive (ex.: 'G:/My Drive/fotoarmadilhas' fora do Colab)."""
    cfg = yaml.safe_load(open(caminho or RAIZ_REPO / 'config.yaml', encoding='utf-8'))
    raiz = Path(base or cfg['drive']['base'])
    cfg['caminhos'] = {'base': raiz, **{k: raiz / v for k, v in cfg['drive']['pastas'].items()}}
    return cfg


def listar_imagens(pasta):
    return sorted(p for p in Path(pasta).rglob('*') if p.suffix.lower() in IMG_EXTS)
