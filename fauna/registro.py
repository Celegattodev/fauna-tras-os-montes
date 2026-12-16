"""Runs versionados (uma pasta por treino, nada é sobrescrito) e registro de experimentos."""
import hashlib
import json
import platform
import time
from pathlib import Path

import yaml

from .config import IMG_EXTS

REGISTRO = 'registro_experimentos.csv'


def nome_run(sufixo=''):
    """Ex.: 2026-12-15_1030_lila. A data na frente deixa os runs em ordem cronológica."""
    return time.strftime('%Y-%m-%d_%H%M') + (f'_{sufixo}' if sufixo else '')


def resolver_run(runs_dir, nome='ultimo', modelo=None):
    """Pasta do run pedido; 'ultimo' = o mais recente que tenha pesos do `modelo`."""
    runs_dir = Path(runs_dir)
    if nome and nome != 'ultimo':
        pasta = runs_dir / nome
        if not pasta.is_dir():
            raise FileNotFoundError(f'Run não encontrado: {pasta}')
        return pasta
    candidatos = sorted(p for p in runs_dir.iterdir()
                        if p.is_dir() and p.name != 'experimentos'
                        and (modelo is None or (p / modelo / 'weights' / 'best.pt').exists()))
    if not candidatos:
        raise FileNotFoundError(f'Nenhum run com pesos em {runs_dir}: rode o notebook 02.')
    return candidatos[-1]


def resumo_dados(pasta_recortes):
    """Contagem por split e classe + uma impressão digital da lista de arquivos (identifica a versão dos dados)."""
    pasta = Path(pasta_recortes)
    arquivos = sorted(p.relative_to(pasta).as_posix() for p in pasta.rglob('*') if p.suffix.lower() in IMG_EXTS)
    contagem = {}
    for a in arquivos:
        split, classe = a.split('/')[:2]
        contagem.setdefault(split, {}).setdefault(classe, 0)
        contagem[split][classe] += 1
    return {'hash': hashlib.md5('\n'.join(arquivos).encode()).hexdigest()[:10],
            'total': len(arquivos), 'contagem': contagem}


def versoes():
    v = {'python': platform.python_version()}
    for mod in ('ultralytics', 'torch'):
        try:
            v[mod] = __import__(mod).__version__
        except ImportError:
            pass
    try:
        import torch
        v['dispositivo'] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    except ImportError:
        pass
    return v


def salvar_metadados(run_dir, cfg, pasta_recortes, extra=None):
    """Grava no run a configuração usada, as versões das bibliotecas e o resumo dos dados."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_limpo = {k: v for k, v in cfg.items() if k != 'caminhos'}
    (run_dir / 'config_usada.yaml').write_text(yaml.safe_dump(cfg_limpo, allow_unicode=True, sort_keys=False),
                                               encoding='utf-8')
    meta = {'versoes': versoes(), 'dados': resumo_dados(pasta_recortes), **(extra or {})}
    (run_dir / 'metadados.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding='utf-8')
    return meta


def registrar(runs_dir, **linha):
    """Acrescenta uma linha ao registro_experimentos.csv (colunas novas são criadas quando aparecem)."""
    import pandas as pd   # aqui dentro: a ferramenta de triagem importa este módulo e não precisa do pandas
    arq = Path(runs_dir) / REGISTRO
    linha = {'quando': time.strftime('%Y-%m-%d %H:%M'), **linha}
    df = pd.read_csv(arq) if arq.exists() else pd.DataFrame()
    df = pd.concat([df, pd.DataFrame([linha])], ignore_index=True)
    df.to_csv(arq, index=False)
    return df
