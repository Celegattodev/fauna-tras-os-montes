"""Move para vazia/ as fotos de espécie que o gabarito do detector marcou como SEM animal visível.

O rótulo dessas fotos vinha da sequência (GBIF/LILA) e o animal não está neste quadro: na pasta da espécie elas
contam como "animal perdido em vazia/" no notebook 03, e são vazias reais de fotoarmadilha, que faltam na classe
vazia. Faz o mesmo que a tecla 5 do scripts/conferir.py: move a foto com a sua linha do atribuicoes.csv para
imagens_brutas/vazia/<mesma fonte>/ e registra a decisão em conferencia.csv (o desfazer do conferir.py também
funciona). O split não muda: a divisão congelada segue a câmera da foto.

    .venv-md\\Scripts\\python scripts/mover_sem_animal.py              mostra o que seria movido
    .venv-md\\Scripts\\python scripts/mover_sem_animal.py --aplicar    move
    .venv-md\\Scripts\\python scripts/mover_sem_animal.py --desfazer   devolve as fotos movidas por este script

Depois, rode o notebook 01 de novo (divisão e recortes) e o 03 (métricas).
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from conferir import CAMPOS_LOG, gravar_csv, ler_csv, mover_foto  # noqa: E402
from fauna.config import carregar  # noqa: E402
from fauna.gabarito import GABARITO, VAZIA  # noqa: E402

MARCA = 'vazia'   # mesma decisão que a tecla 5 do conferir.py


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--aplicar', action='store_true', help='mover de verdade (sem isto, só lista)')
    ap.add_argument('--desfazer', action='store_true', help='devolver as fotos movidas por este script')
    a = ap.parse_args()

    base = carregar()['caminhos']['base']
    brutas = base / 'imagens_brutas'
    log_path = base / 'conferencia.csv'
    log, _ = ler_csv(log_path)
    sem_animal = {l['imagem'] for l in ler_csv(base / GABARITO)[0] if l['tem_animal'] == 'nao'}

    if a.desfazer:
        meus = [l for l in log if l['decisao'] == MARCA and l['imagem'] in sem_animal]
        for l in meus:
            mover_foto(base / l['destino'], brutas / l['imagem'])
        gravar_csv(log_path, [l for l in log if l not in meus], CAMPOS_LOG)
        print(f'{len(meus)} fotos devolvidas.')
        return

    fila = sorted(im for im in sem_animal
                  if not im.startswith(VAZIA + '/') and (brutas / im).exists())
    print(f'{len(fila)} fotos sem animal em pastas de espécie:')
    for k, n in sorted(Counter('/'.join(im.split('/')[:2]) for im in fila).items()):
        print(f'  {k}: {n}')
    if not a.aplicar:
        print('\nNada foi movido. Rode com --aplicar para mover.')
        return

    for im in fila:
        destino_rel = Path(VAZIA, *Path(im).parts[1:]).as_posix()
        mover_foto(brutas / im, brutas / destino_rel)
        log.append(dict(data=time.strftime('%Y-%m-%d %H:%M:%S'), imagem=im, decisao=MARCA,
                        destino='imagens_brutas/' + destino_rel))
        gravar_csv(log_path, log, CAMPOS_LOG)   # a cada foto: se parar no meio, o log bate com as pastas
    print(f'\n{len(fila)} fotos movidas para vazia/. Rode o notebook 01 de novo.')


if __name__ == '__main__':
    main()
