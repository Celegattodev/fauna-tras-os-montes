"""Roda o MegaDetector com limiar baixo (padrão 0,01) e grava TODAS as caixas, para avaliar limiares abaixo do
conf_desenho do notebook 01 (0,20) e a cascata -c -> -e (scripts/avaliar_detector.py).

A imagem entra como na ferramenta (fauna/pipeline.py): RGB, já girada pelo EXIF, como array. Retomável: grava
uma linha por imagem em saida_etapa1/baixo_<modelo>.jsonl, com o tempo gasto. Não mexe em mais nada.

    .venv-md\\Scripts\\python scripts/detectar_baixo.py --modelo MDV6-yolov10-c
    .venv-md\\Scripts\\python scripts/detectar_baixo.py --modelo MDV6-yolov10-e --split test test_camtrap val
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fauna.config import carregar  # noqa: E402
from fauna.gabarito import imagens  # noqa: E402

FONTES_FOTOARMADILHA = ('gbif', 'lila', 'camtrap')
ORDEM_SPLIT = {'test': 0, 'test_camtrap': 1, 'val': 2, 'train': 3}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--modelo', required=True)
    ap.add_argument('--split', nargs='+', choices=list(ORDEM_SPLIT))
    ap.add_argument('--limiar', type=float, default=0.01)
    ap.add_argument('--base', type=Path)
    a = ap.parse_args()
    import sparrow_engine

    cfg = carregar(Path(__file__).resolve().parent.parent / 'config.yaml')
    base = a.base or cfg['caminhos']['base']
    imgs = imagens(base)
    saida = base / 'saida_etapa1' / f'baixo_{a.modelo}.jsonl'
    feitas = set()
    if saida.exists():
        for linha in open(saida, encoding='utf-8'):
            try:
                feitas.add(json.loads(linha)['imagem'])
            except (json.JSONDecodeError, KeyError):
                pass
    fila = sorted((im for im, l in imgs.items() if l['fonte'].startswith(FONTES_FOTOARMADILHA)
                   and (not a.split or l['split'] in a.split) and im not in feitas),
                  key=lambda im: (ORDEM_SPLIT.get(imgs[im]['split'], 9), im))
    print(f'{a.modelo}: {len(fila)} imagens a processar ({len(feitas)} já feitas)', flush=True)
    inicio = time.time()
    with open(saida, 'a', encoding='utf-8') as log:
        for k, im in enumerate(fila, 1):
            try:
                arr = np.asarray(ImageOps.exif_transpose(Image.open(base / 'imagens_brutas' / im)).convert('RGB'))
                t = time.time()
                r = sparrow_engine.detect(arr, model=a.modelo, threshold=a.limiar, channel_order='rgb')[0]
                seg = time.time() - t
            except Exception as e:  # noqa: BLE001
                print('erro', im, repr(e), flush=True)
                continue
            h, w = arr.shape[:2]
            dets = []
            for i, d in enumerate(r.detections):
                b = d.bbox
                x2 = b.x_max if hasattr(b, 'x_max') else b.x_min + b.width
                y2 = b.y_max if hasattr(b, 'y_max') else b.y_min + b.height
                dets.append(dict(n_det=i, rotulo={'car': 'vehicle'}.get(str(d.label).lower(), str(d.label).lower()),
                                 conf=round(float(d.confidence), 4), x1=int(b.x_min * w), y1=int(b.y_min * h),
                                 x2=int(x2 * w), y2=int(y2 * h)))
            log.write(json.dumps(dict(imagem=im, modelo=a.modelo, limiar=a.limiar, segundos=round(seg, 3),
                                      deteccoes=dets), ensure_ascii=False) + '\n')
            log.flush()
            os.fsync(log.fileno())
            if k % 50 == 0 or k == len(fila):
                gasto = time.time() - inicio
                print(f'[{time.strftime("%H:%M:%S")}] {k}/{len(fila)} | {gasto / k:.1f} s/imagem | '
                      f'faltam ~{gasto / k * (len(fila) - k) / 60:.0f} min', flush=True)
    print('Pronto.', flush=True)


if __name__ == '__main__':
    main()
