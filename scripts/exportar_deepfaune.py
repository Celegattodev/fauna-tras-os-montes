"""Exporta o DeepFaune 1.5 + a cabeça treinada no exp03 para um único ONNX, que a ferramenta roda só com onnxruntime.

    .venv-md\\Scripts\\python scripts/exportar_deepfaune.py [--exp 2026-12-17_1231_deepfaune] [--alvo 0.99]

O ONNX recebe recortes QUADRADOS (fauna.pipeline.recortar_quadrado) redimensionados para 224x224 (bicúbico),
em 0-1 e CHW, e devolve as probabilidades de corco, javali, lobo e outras_especies. Dentro dele:
normalização do DeepFaune (ImageNet) -> ViT-L DINOv3 (pesos originais, congelado) -> class token ->
padronização + regressão logística do exp03 (dobradas numa camada linear) -> softmax.

Grava em <Drive>/<pipeline.deepfaune> (config.yaml):
  deepfaune_cabeca.onnx   (~1,2 GB)
  limiar.txt              menor limiar com acurácia >= --alvo nas decisões automáticas da VALIDAÇÃO do exp03
  origem.json             de onde veio, verificação e licença

Depois confere o caminho inteiro da ferramenta (foto original -> recorte quadrado -> ONNX) contra o que o exp03
calculou (cache dos vetores + cabeça) em recortes de validação e teste, e mede o tempo por recorte nesta CPU.

Só este script precisa de torch, timm, scikit-learn e onnx (já no .venv-md); a ferramenta não.
Licença: os pesos do DeepFaune são CC BY-SA 4.0; o ONNX é obra derivada (mesma licença, citar o DeepFaune).
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from classificar import ARQ_DEEPFAUNE  # noqa: E402
from fauna.config import carregar  # noqa: E402

BACKBONE = 'vit_large_patch16_dinov3.lvd1689m'   # classifTools.py do DeepFaune 1.5
PESOS = 'deepfaune-vit_large_patch16_dinov3.lvd1689m.pt'
N_CLASSES_DEEPFAUNE = 40
MEDIA, DESVIO = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # Normalize do DeepFaune
IMGSZ = 224


def ultimo_exp(pasta):
    exps = sorted(p for p in pasta.glob('*_deepfaune') if (p / 'cabeca_deepfaune.joblib').exists())
    if not exps:
        raise SystemExit(f'Nenhum experimento com cabeca_deepfaune.joblib em {pasta}: rode o exp03.')
    return exps[-1]


def montar_modelo(arq_pesos, cabeca):
    import timm
    import torch
    from torch import nn

    vit = timm.create_model(BACKBONE, pretrained=False, num_classes=N_CLASSES_DEEPFAUNE, global_pool='token')
    params = torch.load(arq_pesos, map_location='cpu', weights_only=False)
    estado = {k.removeprefix('base_model.'): v for k, v in params['state_dict'].items()}
    vit.load_state_dict(estado)

    escala, reg = cabeca.named_steps['standardscaler'], cabeca.named_steps['logisticregression']
    # (x - m) / s @ W.T + b  ==  x @ (W / s).T + (b - (W * m / s).sum(1))
    w = reg.coef_ / escala.scale_
    b = reg.intercept_ - (reg.coef_ * escala.mean_ / escala.scale_).sum(1)

    class DeepFauneCabeca(nn.Module):
        def __init__(self):
            super().__init__()
            self.vit = vit
            self.cabeca = nn.Linear(w.shape[1], w.shape[0])
            self.cabeca.weight.data = torch.tensor(w, dtype=torch.float32)
            self.cabeca.bias.data = torch.tensor(b, dtype=torch.float32)
            self.register_buffer('media', torch.tensor(MEDIA).view(1, 3, 1, 1))
            self.register_buffer('desvio', torch.tensor(DESVIO).view(1, 3, 1, 1))

        def forward(self, x):
            x = (x - self.media) / self.desvio
            token = self.vit.forward_features(x)[:, 0]   # class token: o mesmo vetor do Model.predict do DeepFaune
            return self.cabeca(token).softmax(dim=1)

    return DeepFauneCabeca().eval()


def exportar(modelo, destino, nomes, info):
    import onnx
    import torch

    with tempfile.TemporaryDirectory() as tmp:
        arq = Path(tmp) / ARQ_DEEPFAUNE
        with torch.no_grad():
            torch.onnx.export(modelo, torch.zeros(1, 3, IMGSZ, IMGSZ), str(arq), dynamo=False, opset_version=17,
                              input_names=['imagens'], output_names=['probabilidades'],
                              dynamic_axes={'imagens': {0: 'lote'}, 'probabilidades': {0: 'lote'}})
        m = onnx.load(str(arq))
        meta = {'names': repr(dict(enumerate(nomes))), 'imgsz': repr([IMGSZ, IMGSZ]),
                'preprocessamento': 'deepfaune', 'recorte': 'quadrado', **{k: str(v) for k, v in info.items()}}
        for k, v in meta.items():
            p = m.metadata_props.add()
            p.key, p.value = k, v
        onnx.save(m, str(arq))
        destino.mkdir(parents=True, exist_ok=True)
        shutil.copy2(arq, destino / ARQ_DEEPFAUNE)   # no fim: um ONNX pela metade nunca fica no Drive


def conferir(cfg, exp, cabeca, destino, n):
    """Caminho da ferramenta (foto -> recorte quadrado -> ONNX) contra o do exp03 (vetor do cache -> cabeça)."""
    import pandas as pd
    from fauna.pipeline import Classificador, abrir

    p = cfg['caminhos']
    z = np.load(p['runs'] / 'experimentos' / 'cache_deepfaune' / f'quadrado_{Path(PESOS).stem}.npz')
    cache = pd.DataFrame({'assinatura': z['assinatura']})
    cache[['chave', 'caixa']] = cache['assinatura'].str.split('|', expand=True)
    rec = pd.read_csv(p['etapa1'] / 'recortes.csv')
    rec['chave'] = rec['recorte'].map(lambda r: '/'.join(Path(r).parts[-3:]))
    cache = cache.reset_index().merge(rec[['chave', 'imagem']], on='chave')
    cache = cache[cache['chave'].str.split('/').str[0].isin(['val', 'test', 'test_camtrap'])
                  & (cache['caixa'] != '-1,-1,-1,-1')]   # recortes de imagem inteira não passam pelo detector
    amostra = cache.sample(min(n, len(cache)), random_state=0)

    clf = Classificador(destino / ARQ_DEEPFAUNE)
    assert clf.tipo == 'deepfaune' and clf.recorte == 'quadrado', 'metadados do ONNX não foram lidos'
    esperado = cabeca.predict_proba(z['vetores'][amostra['index'].to_numpy()])
    ordem = [list(cabeca.classes_).index(c) for c in clf.nomes.values()]
    esperado = esperado[:, ordem]

    recortes = []
    for _, r in amostra.iterrows():
        img, _ = abrir(p['imagens'] / r['imagem'])
        recortes.append(clf.recortar(img, tuple(int(v) for v in r['caixa'].split(',')), margem=0))
    clf.prever(recortes[:2])   # aquecimento
    t0 = time.perf_counter()
    obtido = []
    for rc in recortes:   # um recorte por vez, como numa foto com um animal
        obtido.append(clf._sessao.run(None, {clf._entrada: clf._preparar(rc)[None]})[0][0])
    segundos = (time.perf_counter() - t0) / len(recortes)
    obtido = np.array(obtido)

    dif = np.abs(obtido - esperado).max(1)
    concorda = (obtido.argmax(1) == esperado.argmax(1)).mean()
    print(f'Conferência em {len(recortes)} recortes (val/test): mesma classe em {concorda:.0%}; '
          f'maior diferença de probabilidade {dif.max():.4f} (mediana {np.median(dif):.4f}).')
    print(f'Tempo nesta CPU: {segundos:.2f} s por recorte (onnxruntime, lote de 1).')
    return dict(recortes=len(recortes), mesma_classe=round(float(concorda), 4),
                dif_max=round(float(dif.max()), 4), dif_mediana=round(float(np.median(dif)), 4),
                s_por_recorte_nesta_cpu=round(segundos, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', help='pasta do exp03 em runs_etapa2/experimentos (padrão: o mais recente com cabeça)')
    ap.add_argument('--alvo', type=float, default=0.99,
                    help='acurácia mínima das decisões automáticas na validação, para o limiar (padrão 0,99)')
    ap.add_argument('--conferir', type=int, default=40, help='recortes usados na conferência (0 = pular)')
    ap.add_argument('--so-conferir', action='store_true', help='não exporta; só confere o ONNX que já existe')
    a = ap.parse_args()

    import joblib
    import pandas as pd
    from fauna.avaliacao import curva_hitl, escolher_limiar

    cfg = carregar()
    p = cfg['caminhos']
    exp = p['runs'] / 'experimentos' / a.exp if a.exp else ultimo_exp(p['runs'] / 'experimentos')
    destino = p['base'] / cfg['pipeline']['deepfaune']
    cabeca = joblib.load(exp / 'cabeca_deepfaune.joblib')
    nomes = list(cabeca.classes_)
    print(f'Experimento: {exp.name} | classes: {nomes} | destino: {destino}')

    if not a.so_conferir:
        val = pd.read_csv(exp / 'previsoes_deepfaune_cabeca.csv').query("split == 'val'")
        limiar = escolher_limiar(curva_hitl(val), a.alvo)
        print(f'Limiar (validação, alvo {a.alvo}): {limiar}')
        arq_pesos = p['base'] / 'modelos' / 'deepfaune' / PESOS
        print('Montando o modelo (lê ~1,2 GB de pesos)...')
        modelo = montar_modelo(arq_pesos, cabeca)
        print('Exportando para ONNX (alguns minutos)...')
        info = {'experimento': exp.name, 'pesos_deepfaune': PESOS, 'backbone': BACKBONE,
                'licenca': 'CC BY-SA 4.0 (pesos do DeepFaune, CNRS); citar o DeepFaune'}
        exportar(modelo, destino, nomes, info)
        (destino / 'limiar.txt').write_text(str(limiar))
        origem = {**info, 'run': destino.name, 'alvo_limiar': a.alvo, 'limiar': limiar, 'classes': nomes,
                  'exportado_em': time.strftime('%Y-%m-%d %H:%M')}
        (destino / 'origem.json').write_text(json.dumps(origem, indent=1, ensure_ascii=False), encoding='utf-8')
        print(f'ONNX: {destino / ARQ_DEEPFAUNE} ({(destino / ARQ_DEEPFAUNE).stat().st_size / 1e9:.2f} GB)')

    if a.conferir:
        res = conferir(cfg, exp, cabeca, destino, a.conferir)
        arq = destino / 'origem.json'
        origem = json.loads(arq.read_text(encoding='utf-8')) if arq.exists() else {}
        arq.write_text(json.dumps({**origem, 'conferencia': res}, indent=1, ensure_ascii=False), encoding='utf-8')
        if res['mesma_classe'] < 0.95 or res['dif_max'] > 0.1:
            raise SystemExit('A conferência falhou: o ONNX não reproduz o exp03. Não use na ferramenta.')


if __name__ == '__main__':
    main()
