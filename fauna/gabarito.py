"""Gabarito "há animal visível?" de cada imagem, para avaliar o detector (scripts/avaliar_detector.py).

De onde vem a resposta, em ordem de prioridade:
  1. gabarito_detector.csv (scripts/gabarito_detector.py): conferência feita só para isto;
  2. pasta vazia/                                -> sem animal;
  3. conferencia.csv (scripts/conferir.py) com a foto aceita numa classe de espécie -> com animal;
  4. recortes_manuais.csv                         -> com animal.
O resto fica sem gabarito (None): fotos de espécie que nunca geraram recorte, então ninguém olhou. O
rótulo dessas vem da sequência e o animal pode não estar neste quadro.
"""
import csv
import json
from pathlib import Path

GABARITO = 'gabarito_detector.csv'
CAMPOS = ['data', 'imagem', 'tem_animal']   # tem_animal: sim | nao | incerto
VAZIA = 'vazia'


def ler_csv(caminho):
    if not Path(caminho).exists():
        return []
    with open(caminho, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def gravar_gabarito(base, linhas):
    with open(Path(base) / GABARITO, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(linhas)


def imagens(base):
    """As imagens atuais (saida_etapa1/imagens.csv), por caminho relativo a imagens_brutas/."""
    return {l['imagem']: l for l in ler_csv(Path(base) / 'saida_etapa1' / 'imagens.csv')}


def gabarito(base, imgs=None):
    """{imagem: True | False | None}. None = sem gabarito ou marcada como incerta."""
    base = Path(base)
    imgs = imgs if imgs is not None else imagens(base)
    aceitas = {l['imagem'] for l in ler_csv(base / 'conferencia.csv')
               if l['decisao'] not in ('descartar', 'varias', VAZIA)}
    # a conferência pode ter mudado a classe: a foto foi movida e o caminho no log é o antigo
    for l in ler_csv(base / 'conferencia.csv'):
        if l['decisao'] not in ('ok', 'descartar', 'varias', VAZIA) and l.get('destino'):
            aceitas.add(l['destino'].removeprefix('imagens_brutas/'))
    manuais = {l['imagem'] for l in ler_csv(base / 'recortes_manuais.csv')}
    feito = {l['imagem']: {'sim': True, 'nao': False}.get(l['tem_animal'])
             for l in ler_csv(base / GABARITO)}
    out = {}
    for im, l in imgs.items():
        if im in feito:
            out[im] = feito[im]
        elif l['especie'] == VAZIA:
            out[im] = False
        elif im in aceitas or im in manuais:
            out[im] = True
        else:
            out[im] = None
    return out


def pendentes(base, imgs=None):
    """Imagens sem gabarito e ainda não vistas em gabarito_detector.csv."""
    base = Path(base)
    imgs = imgs if imgs is not None else imagens(base)
    vistas = {l['imagem'] for l in ler_csv(base / GABARITO)}
    g = gabarito(base, imgs)
    return [im for im in imgs if g[im] is None and im not in vistas]


def deteccoes(base, modelo, baixo=False):
    """{imagem: [deteccao, ...]} (fica a versão mais recente de cada imagem).
    baixo=False: progresso_<modelo>.jsonl do notebook 01, só caixas com confiança >= conf_desenho (0,20).
    baixo=True: baixo_<modelo>.jsonl de scripts/detectar_baixo.py, todas as caixas >= 0,01 (tempo: tempos())."""
    caminho = Path(base) / 'saida_etapa1' / f'{"baixo" if baixo else "progresso"}_{modelo}.jsonl'
    out = {}
    if not caminho.exists():
        return out
    with open(caminho, encoding='utf-8') as f:
        for linha in f:
            try:
                r = json.loads(linha)
            except json.JSONDecodeError:
                continue
            for d in r['deteccoes']:
                d['rotulo'] = {'car': 'vehicle'}.get(str(d['rotulo']).lower(), str(d['rotulo']).lower())
            out[r['imagem']] = r['deteccoes']
    return out


def tempos(base, modelo):
    """{imagem: segundos de detecção} de baixo_<modelo>.jsonl (sem a leitura do arquivo)."""
    out = {}
    caminho = Path(base) / 'saida_etapa1' / f'baixo_{modelo}.jsonl'
    if caminho.exists():
        with open(caminho, encoding='utf-8') as f:
            for linha in f:
                try:
                    r = json.loads(linha)
                    out[r['imagem']] = r['segundos']
                except (json.JSONDecodeError, KeyError):
                    pass
    return out
