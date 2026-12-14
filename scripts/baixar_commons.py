"""Baixa paisagens sem animais do Wikimedia Commons para imagens_brutas/vazia/<fonte>/.

Busca termos de paisagens e florestas do Nordeste de Portugal, aceita só licenças CC0, CC BY,
CC BY-SA ou domínio público e grava autor, licença e URL em atribuicoes.csv.

ATENÇÃO: confira as imagens uma a uma depois de baixar e apague as que mostram animais,
pessoas ou construções. As 30 de vazia/commons_paisagens foram escolhidas assim, de 97 candidatas.

Uso:
    python scripts/baixar_commons.py "G:/My Drive/fotoarmadilhas/imagens_brutas/vazia/commons_paisagens"
"""
import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:   # no Windows, o Python pode falhar com "certificate has expired": usa os certificados do sistema
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

TERMOS = ['Montesinho landscape', 'Montesinho forest', 'Trás-os-Montes landscape', 'Parque Natural de Montesinho',
          'Serra da Nogueira', 'Portugal oak forest', 'Peneda-Gerês forest']
LICENCA_OK = re.compile(r'^(CC0|CC BY(-SA)? [0-9.]+|Public domain)', re.I)
UA = {'User-Agent': 'fauna-camtrap-research-script/0.1'}


def get(url, params=None):
    if params:
        url += '?' + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('saida', type=Path)
    ap.add_argument('--por-termo', type=int, default=30)
    ap.add_argument('--largura-minima', type=int, default=800)
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    linhas, vistos = [], set()
    for termo in TERMOS:
        dados = json.loads(get('https://commons.wikimedia.org/w/api.php', dict(
            action='query', format='json', generator='search', gsrsearch=f'{termo} filetype:bitmap',
            gsrnamespace=6, gsrlimit=args.por_termo, prop='imageinfo', iiprop='url|extmetadata|size',
            iiurlwidth=1024)))
        for p in (dados.get('query') or {}).get('pages', {}).values():
            ii = p['imageinfo'][0]
            md = ii.get('extmetadata', {})
            licenca = md.get('LicenseShortName', {}).get('value', '')
            if p['title'] in vistos or not LICENCA_OK.match(licenca) or ii['width'] < args.largura_minima:
                continue
            vistos.add(p['title'])
            nome = f"commons_{p['pageid']}.jpg"
            try:
                (args.saida / nome).write_bytes(get(ii['thumburl']))
            except Exception as e:   # o Commons às vezes responde 429 (muitas requisições)
                print('erro', nome, e)
                continue
            autor = re.sub('<[^>]+>', '', md.get('Artist', {}).get('value', '')).strip()
            linhas.append(dict(arquivo=nome, titulo=p['title'], url=ii['descriptionurl'], licenca=licenca, autor=autor))
            time.sleep(0.3)
        time.sleep(1)

    with open(args.saida / 'atribuicoes.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['arquivo', 'titulo', 'url', 'licenca', 'autor'])
        w.writeheader()
        w.writerows(linhas)
    print(len(linhas), 'imagens em', args.saida, '- confira e apague as que tiverem animais.')


if __name__ == '__main__':
    main()
