"""Divisão treino/val/teste sem vazamento de CÂMERA.

Fotos da mesma câmera compartilham fundo, ângulo e iluminação. Se uma câmera aparece no treino e no
teste, o modelo pode acertar pelo cenário e a métrica fica otimista. Por isso cada câmera inteira fica
num único split (além das duplicatas, que o notebook 01 já junta por nome e pHash).

A câmera vem do atribuicoes.csv de cada fonte:
- gbif*: dataset_key + coluna `local` (locationID). No Peneda-Gerês, 'C6_2021_w' e 'C6_2018' são o
  mesmo sítio em anos diferentes: agrupa por 'C6'.
- lila*: coluna `local` (já vem como 'Base : id'), exceto bases em que ela é igual para tudo (Missouri).
- inat*: o observador (fotos da mesma pessoa tendem a ser do mesmo lugar).
- demais fontes (Roboflow, Commons, fotoarmadilhas reais): sem câmera conhecida.
"""
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

SPLITS = ('train', 'val', 'test')
LILA_SEM_CAMERA = {'Missouri Camera Traps'}      # `local` é o nome da base, não a câmera
SITIO_ANO = re.compile(r'^([A-Z]\d+)_\d{4}(_w)?$')   # Peneda-Gerês: 'C6_2021_w' -> 'C6'


def camera_da_linha(fonte, linha):
    """Identificador da câmera de uma linha do atribuicoes.csv ('' se desconhecida)."""
    local = (linha.get('local') or '').strip()
    if fonte.startswith('gbif'):
        if not local:
            return ''
        m = SITIO_ANO.match(local)
        return f"gbif:{linha.get('dataset_key', '')}:{m.group(1) if m else local}"
    if fonte.startswith('lila'):
        if not local or linha.get('dataset') in LILA_SEM_CAMERA:
            return ''
        return f'lila:{local}'
    if fonte.startswith('inat'):
        obs = (linha.get('observador') or '').strip()
        return f'inat:{obs}' if obs else ''
    return ''


def cameras(raiz_imagens):
    """{'classe/fonte/arquivo': câmera} para todas as imagens com câmera conhecida."""
    out = {}
    for tabela in Path(raiz_imagens).glob('*/*/atribuicoes.csv'):
        fonte, classe = tabela.parent.name, tabela.parent.parent.name
        with open(tabela, encoding='utf-8', newline='') as f:
            for linha in csv.DictReader(f):
                cam = camera_da_linha(fonte, linha)
                if cam:
                    out[f"{classe}/{fonte}/{linha['arquivo']}"] = cam
    return out


def estrato(reg):
    """Espécie + origem (conjunto do GBIF, base do LILA ou tipo de fonte). A divisão busca as proporções
    em cada estrato: sem isso, as câmeras grandes (quase todas do Peneda-Gerês) iam todas para o treino."""
    fonte, cam = reg.get('fonte', ''), reg.get('camera', '')
    if cam.startswith('gbif:'):
        origem = 'gbif:' + cam.split(':')[1]
    elif cam.startswith('lila:'):
        origem = 'lila:' + cam[5:].split(' : ')[0]
    else:
        origem = fonte.split('_')[0] or 'roboflow'
    return f"{reg['especie']}|{origem}"


def dividir(especies_por_grupo, proporcoes, chave):
    """Atribui cada grupo a um split, perto das proporções em CADA estrato (espécie + origem).

    especies_por_grupo: {grupo: Counter(estrato -> nº de imagens)}; chave(grupo) desempata de forma
    estável. Os grupos maiores (câmeras com muitas fotos) são encaixados primeiro, e cada grupo vai para
    o split com o maior déficit relativo nas suas espécies. Determinístico: mesma entrada, mesma divisão.
    """
    total = Counter()
    for c in especies_por_grupo.values():
        total.update(c)
    atual = {s: Counter() for s in SPLITS}
    alvo = dict(zip(SPLITS, proporcoes))
    resultado = {}
    for g in sorted(especies_por_grupo, key=lambda g: (-sum(especies_por_grupo[g].values()), chave(g))):
        c = especies_por_grupo[g]

        def deficit(s):
            return sum(n * (alvo[s] - atual[s][e] / total[e]) for e, n in c.items())

        s = max(SPLITS, key=lambda s: (deficit(s), -SPLITS.index(s)))
        resultado[g] = s
        atual[s].update(c)
    return resultado


def resumo_origem(regs, trecho):
    """Imagens por split das câmeras cujo identificador contém `trecho` (ex.: o dataset_key do Peneda-Gerês)."""
    c = Counter(r['split'] for r in regs if trecho in r.get('camera', ''))
    return dict(c)


def resumo(regs):
    """Tabela texto: imagens e câmeras por espécie e split."""
    imgs, cams = defaultdict(Counter), defaultdict(lambda: defaultdict(set))
    for r in regs:
        imgs[r['especie']][r['split']] += 1
        if r.get('camera'):
            cams[r['especie']][r['split']].add(r['camera'])
    splits = [s for s in (*SPLITS, 'test_camtrap') if any(imgs[e][s] for e in imgs)]
    linhas = [f"{'espécie':16s}" + ''.join(f'{s:>20s}' for s in splits)]
    for e in sorted(imgs):
        tot = sum(imgs[e].values())
        linhas.append(f'{e:16s}' + ''.join(
            f"{imgs[e][s]:>5d} ({imgs[e][s] / tot:4.0%}) {len(cams[e][s]):>3d} cam" for s in splits))
    return '\n'.join(linhas)
