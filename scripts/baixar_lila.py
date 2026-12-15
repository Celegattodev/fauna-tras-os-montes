"""Baixa fotos de fotoarmadilha do LILA BC para imagens_brutas/<classe>/<fonte>/.

Passos:
1. Baixe a lista de todas as imagens do LILA (~870 MB):
       curl -L -o lila.csv.zip https://lila.science/public/lila_image_urls_and_labels.csv.zip
   O script lê o zip em streaming e para onde o arquivo acabar, mas as bases estão em ordem
   alfabética: para ter todas as espécies (WCS, WSU Lynx...), baixe o arquivo inteiro.
2. python scripts/baixar_lila.py lila.csv.zip "G:/My Drive/fotoarmadilhas/imagens_brutas" --periodo noite
   python scripts/baixar_lila.py lila.csv.zip "G:/My Drive/fotoarmadilhas/imagens_brutas" --periodo dia --por-classe 100
   python scripts/baixar_lila.py lila.csv.zip ... --classes lobo outras_especies --por-classe 150
3. CONFIRA as fotos: a lista do LILA rotula a sequência inteira, então há quadros sem o animal.
   Apague os que não mostram o animal e a linha correspondente em atribuicoes.csv.
   (Em 14/12/2026, --periodo noite: ficaram 27 lobos, 25 javalis, 18 corços, 23 de outras e 30 vazias.)

Seleção: um quadro por sequência, no máximo --por-local por câmera, alternando entre as bases (e, em
outras_especies, entre as espécies) para variar a origem.
  --periodo noite: hora entre 21h e 4h (quando a base informa) e foto quase sem cor (infravermelho)
  --periodo dia:   hora entre 8h e 18h (quando a base informa) e foto colorida
  --periodo todos: sem filtro
É retomável e cumulativo: fotos já presentes em qualquer subpasta lila* da classe são puladas, e as
linhas antigas do atribuicoes.csv são mantidas; --por-classe conta o total da subpasta.
Licenças: CDLA-Permissive-1.0, exceto Idaho Camera Traps (Idaho Department of Fish and Game: uso
científico, venda proibida, citar o IDFG).
"""
import argparse
import collections
import csv
import hashlib
import random
import re
import struct
import subprocess
import zlib
from pathlib import Path

from PIL import Image

# classe do projeto -> {nome científico do LILA: bases aceitas (None = qualquer base)}
CLASSES = {
    'javali': {'sus scrofa': {'Missouri Camera Traps', 'NACTI', 'SWG Camera Traps', 'Island Conservation Camera Traps',
                              'WCS Camera Traps', 'Felidae Conservation Fund 2020-2025', 'California Small Animals'}},
    'corco': {'capreolus': {'Missouri Camera Traps'}},   # única base do LILA com corço (fauna europeia)
    'lobo': {'canis lupus': {'Idaho Camera Traps', 'NACTI', 'WSU Lynx'}},   # nas outras bases "canis lupus" é cão
    'outras_especies': {n: None for n in (
        'canis familiaris', 'vulpes vulpes', 'cervus elaphus', 'meles meles', 'genetta genetta', 'felis catus',
        'lepus europaeus', 'lepus', 'oryctolagus cuniculus', 'erinaceus europaeus', 'bos taurus', 'ovis aries',
        'capra hircus', 'equus caballus', 'aves')},
}
BASES_VAZIA = {'Missouri Camera Traps', 'Idaho Camera Traps', 'NACTI', 'ENA24', 'SWG Camera Traps'}
LICENCA = {'Idaho Camera Traps': 'Idaho Department of Fish and Game: uso científico, venda proibida, citar IDFG'}
HORA = re.compile(r'(\d{1,2}):\d{2}:\d{2}')
PERIODOS = {'noite': lambda h: h >= 21 or h <= 4, 'dia': lambda h: 8 <= h <= 18, 'todos': lambda h: True}
FONTE = {'noite': 'lila_noturnas', 'dia': 'lila_diurnas', 'todos': 'lila'}
CAMPOS = ['arquivo', 'dataset', 'rotulo', 'cientifico', 'local', 'sequencia', 'datahora', 'url', 'licenca', 'cor_media']


def ler_linhas(zip_path):
    """Lê o CSV de dentro do zip em streaming (funciona com zip incompleto)."""
    with open(zip_path, 'rb') as f:
        cab = f.read(30)
        nl, el = struct.unpack('<HH', cab[26:30])
        f.read(nl + el)
        d, resto = zlib.decompressobj(-15), b''
        while True:
            bloco = f.read(1 << 22)
            if not bloco:
                break
            try:
                dados = resto + d.decompress(bloco)
            except zlib.error:
                break
            partes = dados.split(b'\n')
            resto = partes.pop()
            yield from csv.reader(p.decode('utf-8', 'ignore') for p in partes)


def classe_de(base, cient, rotulo, classes):
    for c in classes:
        if c == 'vazia':
            if base in BASES_VAZIA and rotulo == 'empty':
                return c
            continue
        bases = CLASSES[c].get(cient, False)
        if bases is None or (bases and base in bases):
            return c
    return None


def candidatos(zip_path, classes, periodo, por_local, maximo=400):
    """Amostra de até `maximo` candidatos por (classe, espécie), um por sequência."""
    random.seed(0)
    vistos_seq, n_local, vistos = set(), collections.Counter(), collections.Counter()
    cand, hd = collections.defaultdict(list), None
    for row in ler_linhas(zip_path):
        if hd is None:
            hd = {k: i for i, k in enumerate(row)}
            continue
        if len(row) != len(hd):
            continue
        base, cient = row[hd['dataset_name']], row[hd['scientific_name']]
        classe = classe_de(base, cient, row[hd['original_label']], classes)
        if classe is None:
            continue
        m = HORA.search(row[hd['datetime']])
        if m and not PERIODOS[periodo](int(m.group(1))):
            continue   # sem hora: fica como candidato e o filtro de cor decide depois
        seq = row[hd['sequence_id']]
        if not seq or seq.endswith('unknown'):
            seq = row[hd['image_id']]
        local = (classe, seq if base == 'Missouri Camera Traps' else (row[hd['location_id']] or seq))
        if seq in vistos_seq or n_local[local] >= por_local:
            continue
        vistos_seq.add(seq)
        n_local[local] += 1
        chave = (classe, cient)
        vistos[chave] += 1
        item = dict(dataset=base, rotulo=row[hd['original_label']], cientifico=cient, local=row[hd['location_id']],
                    sequencia=seq, datahora=row[hd['datetime']], url=row[hd['url_gcp']])
        lista = cand[chave]
        if len(lista) < maximo:
            lista.append(item)
        else:   # amostragem de reservatório: cada candidato tem a mesma chance
            j = random.randrange(vistos[chave])
            if j < maximo:
                lista[j] = item
    return cand


def cor_media(p):
    im = Image.open(p).convert('RGB').resize((48, 48))
    px = im.get_flattened_data() if hasattr(im, 'get_flattened_data') else im.getdata()
    return sum(max(c) - min(c) for c in px) / (48 * 48)


def cor_aceita(cor, periodo, limite):
    if periodo == 'noite':
        return cor < limite
    if periodo == 'dia':
        return limite <= cor < 99
    return cor < 99


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lista_zip', type=Path)
    ap.add_argument('imagens_brutas', type=Path)
    ap.add_argument('--periodo', choices=sorted(PERIODOS), default='noite')
    ap.add_argument('--classes', nargs='+', choices=[*CLASSES, 'vazia'], default=[*CLASSES, 'vazia'])
    ap.add_argument('--por-classe', type=int, default=30, help='total de fotos por classe nesta fonte')
    ap.add_argument('--por-local', type=int, default=2, help='máximo de sequências por câmera')
    ap.add_argument('--limite-cor', type=float, default=8, help='abaixo disso a foto conta como infravermelho')
    ap.add_argument('--fonte', help='subpasta de fonte (padrão: lila_noturnas, lila_diurnas ou lila)')
    args = ap.parse_args()
    fonte = args.fonte or FONTE[args.periodo]

    cand = candidatos(args.lista_zip, args.classes, args.periodo, args.por_local)
    random.seed(1)
    for classe in args.classes:
        pasta = args.imagens_brutas / classe / fonte
        pasta.mkdir(parents=True, exist_ok=True)
        tabela = pasta / 'atribuicoes.csv'
        aceitos = list(csv.DictReader(open(tabela, encoding='utf-8'))) if tabela.exists() else []
        ja_tem = {p.name for p in (args.imagens_brutas / classe).glob('lila*/*.jpg')}
        # uma fila por (espécie, base); alterna entre elas para equilibrar
        filas = collections.defaultdict(list)
        for (c, cient), lista in cand.items():
            if c == classe:
                for item in lista:
                    filas[(cient, item['dataset'])].append(item)
        filas = {k: random.sample(l, len(l)) for k, l in filas.items()}
        novos = 0
        while len(aceitos) < args.por_classe and any(filas.values()):
            for k in list(filas):
                if not filas[k] or len(aceitos) >= args.por_classe:
                    continue
                r = filas[k].pop()
                nome = 'lila_' + hashlib.md5(r['url'].encode()).hexdigest()[:12] + '.jpg'
                if nome in ja_tem:
                    continue
                arq = pasta / nome
                ok = subprocess.run(['curl', '-sfL', '--max-time', '60', '-o', str(arq), r['url']]).returncode == 0
                try:
                    cor = cor_media(arq) if ok else 99
                except Exception:
                    cor = 99
                if ok and cor_aceita(cor, args.periodo, args.limite_cor):
                    aceitos.append({**r, 'arquivo': nome, 'cor_media': round(cor, 1),
                                    'licenca': LICENCA.get(r['dataset'], 'CDLA-Permissive-1.0')})
                    ja_tem.add(nome)
                    novos += 1
                elif arq.exists():
                    arq.unlink()
        with open(tabela, 'w', newline='', encoding='utf-8') as o:
            w = csv.DictWriter(o, fieldnames=CAMPOS, extrasaction='ignore')
            w.writeheader()
            w.writerows(aceitos)
        print(classe, f'{novos} novas, {len(aceitos)} no total;',
              dict(collections.Counter(a['cientifico'] or a['dataset'] for a in aceitos)), flush=True)
    print('Agora confira as fotos e apague as que não mostram o animal.')


if __name__ == '__main__':
    main()
