"""Baixa fotos NOTURNAS de fotoarmadilha (infravermelho) do LILA BC para imagens_brutas/<classe>/lila_noturnas/.

Passos:
1. Baixe a lista de todas as imagens do LILA (~870 MB):
       curl -L -o lila.csv.zip https://lila.science/public/lila_image_urls_and_labels.csv.zip
   Um download parcial (~30%) já basta: o script lê o zip em streaming e para onde o arquivo acabar.
2. python scripts/baixar_lila.py lila.csv.zip "G:/My Drive/fotoarmadilhas/imagens_brutas"
3. CONFIRA as fotos: a lista do LILA rotula a sequência inteira, então há quadros sem o animal.
   Apague os que não mostram o animal e a linha correspondente em atribuicoes.csv.
   (Em 14/12/2026 ficaram 27 lobos, 25 javalis, 18 corços, 23 de outras espécies e 30 vazias.)

Seleção: só quadros noturnos (hora entre 21h e 4h quando a base informa a hora) e quase sem cor
(infravermelho), um por sequência, no máximo 2 por local, alternando entre as bases para variar a origem.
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

# (base do LILA, nome científico) -> classe do projeto
CLASSES = {
    'javali': {('Missouri Camera Traps', 'sus scrofa'), ('NACTI', 'sus scrofa'), ('SWG Camera Traps', 'sus scrofa'),
               ('Island Conservation Camera Traps', 'sus scrofa'), ('WCS Camera Traps', 'sus scrofa')},
    'corco': {('Missouri Camera Traps', 'capreolus')},   # o "Missouri Camera Traps" tem fauna europeia
    'lobo': {('Idaho Camera Traps', 'canis lupus')},
    'outras_especies': {('Missouri Camera Traps', 'vulpes vulpes'), ('NACTI', 'vulpes vulpes'),
                        ('ENA24', 'vulpes vulpes'), ('Missouri Camera Traps', 'cervus elaphus'),
                        ('WCS Camera Traps', 'genetta genetta'), ('NACTI', 'meles meles')},
}
BASES_VAZIA = {'Missouri Camera Traps', 'Idaho Camera Traps', 'NACTI', 'ENA24', 'SWG Camera Traps'}
LICENCA = {'Idaho Camera Traps': 'Idaho Department of Fish and Game: uso científico, venda proibida, citar IDFG'}
HORA = re.compile(r'(\d{1,2}):\d{2}:\d{2}')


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


def candidatos(zip_path, por_local=2, maximo=400):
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
        classe = next((c for c, s in CLASSES.items() if (base, cient) in s), None)
        if classe is None and base in BASES_VAZIA and row[hd['original_label']] == 'empty':
            classe = 'vazia'
        if classe is None:
            continue
        m = HORA.search(row[hd['datetime']])
        if m and not (int(m.group(1)) >= 21 or int(m.group(1)) <= 4):
            continue   # sem hora: fica como candidato e o filtro de cor decide depois
        seq = row[hd['sequence_id']]
        if not seq or seq.endswith('unknown'):
            seq = row[hd['image_id']]
        local = (classe, seq if base == 'Missouri Camera Traps' else (row[hd['location_id']] or seq))
        if seq in vistos_seq or n_local[local] >= por_local:
            continue
        vistos_seq.add(seq)
        n_local[local] += 1
        vistos[classe] += 1
        item = dict(dataset=base, rotulo=row[hd['original_label']], cientifico=cient, local=row[hd['location_id']],
                    sequencia=seq, datahora=row[hd['datetime']], url=row[hd['url_gcp']])
        lista = cand[classe]
        if len(lista) < maximo:
            lista.append(item)
        else:   # amostragem de reservatório: cada candidato tem a mesma chance
            j = random.randrange(vistos[classe])
            if j < maximo:
                lista[j] = item
    return cand


def cor_media(p):
    im = Image.open(p).convert('RGB').resize((48, 48))
    px = im.get_flattened_data() if hasattr(im, 'get_flattened_data') else im.getdata()
    return sum(max(c) - min(c) for c in px) / (48 * 48)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('lista_zip', type=Path)
    ap.add_argument('imagens_brutas', type=Path)
    ap.add_argument('--por-classe', type=int, default=30)
    ap.add_argument('--limite-cor', type=float, default=8, help='abaixo disso a foto conta como infravermelho')
    ap.add_argument('--fonte', default='lila_noturnas')
    args = ap.parse_args()

    random.seed(1)
    for classe, lista in candidatos(args.lista_zip).items():
        filas = collections.defaultdict(list)
        for item in lista:
            filas[item['dataset']].append(item)
        filas = {b: random.sample(l, len(l)) for b, l in filas.items()}
        pasta = args.imagens_brutas / classe / args.fonte
        pasta.mkdir(parents=True, exist_ok=True)
        aceitos = []
        while len(aceitos) < args.por_classe and any(filas.values()):
            for base in list(filas):   # alterna entre as bases
                if not filas[base] or len(aceitos) >= args.por_classe:
                    continue
                r = filas[base].pop()
                nome = 'lila_' + hashlib.md5(r['url'].encode()).hexdigest()[:12] + '.jpg'
                arq = pasta / nome
                ok = subprocess.run(['curl', '-sfL', '--max-time', '60', '-o', str(arq), r['url']]).returncode == 0
                try:
                    cor = cor_media(arq) if ok else 99
                except Exception:
                    cor = 99
                if cor < args.limite_cor:
                    aceitos.append({**r, 'arquivo': nome, 'cor_media': round(cor, 1),
                                    'licenca': LICENCA.get(r['dataset'], 'CDLA-Permissive-1.0')})
                elif arq.exists():
                    arq.unlink()
        campos = ['arquivo', 'dataset', 'rotulo', 'cientifico', 'local', 'sequencia', 'datahora', 'url', 'licenca', 'cor_media']
        with open(pasta / 'atribuicoes.csv', 'w', newline='', encoding='utf-8') as o:
            w = csv.DictWriter(o, fieldnames=campos, extrasaction='ignore')
            w.writeheader()
            w.writerows(aceitos)
        print(classe, len(aceitos), dict(collections.Counter(a['dataset'] for a in aceitos)), flush=True)
    print('Agora confira as fotos e apague as que não mostram o animal.')


if __name__ == '__main__':
    main()
