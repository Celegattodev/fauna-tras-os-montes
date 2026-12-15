"""Gera manifesto_dados.csv: uma linha por imagem, em uso ou descartada, com origem, licença e split.

Lê imagens_brutas/ e descartados/, junta os atribuicoes.csv de cada fonte e, se existir,
o saida_etapa1/imagens.csv (split e grupo). Grava <base>/manifesto_dados.csv e imprime um resumo.

Uso (no computador, com o Google Drive para Desktop):
    python scripts/gerar_manifesto.py "G:/My Drive/fotoarmadilhas"
"""
import argparse
import collections
import csv
from pathlib import Path

IMG_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

MOTIVOS = {
    'corco_veados_genericos_roboflow': 'Roboflow "Deer": a maioria não é corço (outras espécies de veado)',
    'lobo_roboflow_misturado': 'Roboflow de lobo: misturava cães e lobos-árticos',
    'excedente_reducao_50': 'redução para 50 imagens por espécie (prazo); pode voltar',
    'lila_vazias_com_animal': 'rotulada "empty" no LILA, mas tem um animal visível',
    'gbif_xenocanto_espectrogramas': 'GBIF/Xeno-canto: espectrograma de som de ave, não é foto',
    'conferencia_descartadas': 'conferência visual: sem o animal, irreconhecível ou não é foto',
    'conferencia_varias_especies': 'conferência visual: várias espécies na mesma foto',
}
CLASSE_DESCARTE = {'corco_veados_genericos_roboflow': 'corco', 'lobo_roboflow_misturado': 'lobo',
                   'lila_vazias_com_animal': 'vazia'}


def origem(fonte):
    if fonte.startswith('inat'):
        return 'iNaturalist'
    if fonte.startswith('lila'):
        return 'LILA BC'
    if fonte.startswith('gbif'):
        return 'GBIF (fotoarmadilha)'
    if fonte.startswith('commons'):
        return 'Wikimedia Commons'
    if fonte.startswith('camtrap'):
        return 'fotoarmadilha real (parceiro)'
    if fonte == '':
        return 'Roboflow Universe'
    return fonte


def ler_atribuicoes(raizes):
    """(classe, fonte, arquivo) -> dict com licença, autor e url, de todos os atribuicoes.csv."""
    idx = {}
    for raiz in raizes:
        for arq in Path(raiz).rglob('atribuicoes.csv'):
            fonte, classe = arq.parent.name, arq.parent.parent.name
            for r in csv.DictReader(open(arq, encoding='utf-8')):
                idx[(classe, fonte, r['arquivo'])] = dict(
                    licenca=r.get('licenca', ''),
                    autor=r.get('observador') or r.get('autor') or r.get('dataset', ''),
                    url=r.get('url_observacao') or r.get('url_ocorrencia') or r.get('url', ''))
    return idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('base', type=Path, help='pasta fotoarmadilhas no Drive')
    args = ap.parse_args()
    brutas, desc = args.base / 'imagens_brutas', args.base / 'descartados'
    atrib = ler_atribuicoes([brutas, desc])

    splits = {}
    img_csv = args.base / 'saida_etapa1' / 'imagens.csv'
    if img_csv.exists():
        for r in csv.DictReader(open(img_csv, encoding='utf-8')):
            splits[r['imagem']] = (r.get('split', ''), r.get('grupo', ''))

    linhas = []
    for raiz, situacao in ((brutas, 'em_uso'), (desc, 'descartada')):
        for p in sorted(raiz.rglob('*')):
            if p.suffix.lower() not in IMG_EXTS:
                continue
            rel = p.relative_to(raiz).parts
            motivo = ''
            if situacao == 'descartada':
                motivo = MOTIVOS.get(rel[0], rel[0])
                rel = rel[1:]
                if len(rel) == 1:   # descartados/<pasta>/arquivo.jpg: a classe é a da pasta original
                    rel = (CLASSE_DESCARTE.get(p.parent.name, '?'),) + rel
            classe = rel[0]
            fonte = rel[1] if len(rel) >= 3 else ''
            a = atrib.get((classe, fonte, p.name), {})
            split, grupo = splits.get('/'.join(rel), ('', '')) if situacao == 'em_uso' else ('', '')
            linhas.append(dict(caminho=p.relative_to(args.base).as_posix(), classe=classe, fonte=fonte or 'roboflow',
                               origem=origem(fonte), situacao=situacao, motivo=motivo,
                               licenca=a.get('licenca') or ('ver Roboflow Universe' if not fonte else ''),
                               autor=a.get('autor', ''), url=a.get('url', ''), split=split, grupo=grupo))

    saida = args.base / 'manifesto_dados.csv'
    with open(saida, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    print(f'{len(linhas)} imagens -> {saida}\n')
    em_uso = collections.Counter((l['classe'], l['origem']) for l in linhas if l['situacao'] == 'em_uso')
    print('Em uso, por classe e origem:')
    for (c, o), n in sorted(em_uso.items()):
        print(f'  {c:16s} {o:32s} {n:4d}')
    desc_c = collections.Counter(l['motivo'] for l in linhas if l['situacao'] == 'descartada')
    print('\nDescartadas:')
    for m, n in desc_c.items():
        print(f'  {n:4d}  {m}')
    sem_lic = sum(1 for l in linhas if l['situacao'] == 'em_uso' and not l['licenca'])
    print(f'\nEm uso sem licença registrada: {sem_lic}')


if __name__ == '__main__':
    main()
