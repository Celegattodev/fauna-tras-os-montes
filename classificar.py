"""Tria uma pasta de fotos de fotoarmadilha: cada foto é MOVIDA para a pasta do seu destino.

    python classificar.py --entrada FOTOS --saida RESULTADO              classifica e move
    python classificar.py --entrada FOTOS --saida RESULTADO --simular    só gera resultados_simulacao.csv
    python classificar.py --saida RESULTADO --desfazer                   devolve as fotos para onde estavam
    python classificar.py --saida RESULTADO --desfazer --lote 2026-12-15_183000

Estrutura de saída: PLANO.md, seção 3. Retomável: se parar no meio, rode de novo com os mesmos argumentos
(as fotos já processadas saíram da pasta de entrada).

O classificador depende de `pipeline.classificador` no config.yaml:
  - deepfaune: DeepFaune 1.5 + cabeça treinada no exp03, num único ONNX (pasta `pipeline.deepfaune` no Drive,
    criada por scripts/exportar_deepfaune.py). Só precisa de onnxruntime.
  - yolo: o run de `pipeline.run` (por padrão o mais recente). Usa weights/best.onnx se existir (só precisa de
    onnxruntime); senão best.pt (precisa de ultralytics). Para criar o .onnx: python classificar.py --exportar-onnx
`--run` força um run YOLO, seja qual for o config.
"""
import argparse
import sys
import time
from collections import Counter
from pathlib import Path

from fauna.config import carregar
from fauna.pipeline import Classificador, Limiares, Triagem, desfazer, detector_do_config, exportar_onnx
from fauna.registro import resolver_run


MODELO_LOCAL = Path(__file__).resolve().parent / 'models' / 'classificador'   # scripts/instalar_modelos.py
DEEPFAUNE_LOCAL = Path(__file__).resolve().parent / 'models' / 'deepfaune'
ARQ_DEEPFAUNE = 'deepfaune_cabeca.onnx'   # scripts/exportar_deepfaune.py


def usa_deepfaune(cfg, args=None):
    return cfg['pipeline'].get('classificador', 'yolo') == 'deepfaune' and not getattr(args, 'run', None)


def localizar_modelo(cfg, args, local=True):
    """(pasta com limiar.txt, peso). Ordem: --modelo; o Drive (pasta do DeepFaune ou run YOLO, conforme
    pipeline.classificador); a cópia local em models/deepfaune/ ou models/classificador/ (para PCs sem o Drive;
    com --run explícito, só o Drive)."""
    if args.modelo:
        peso = Path(args.modelo)
        # DeepFaune: limiar.txt ao lado do .onnx; YOLO: <run>/<modelo>/weights/best.*
        return (peso.parent if (peso.parent / 'limiar.txt').exists() else peso.parent.parent.parent), peso
    if usa_deepfaune(cfg, args):
        pasta = cfg['caminhos']['base'] / cfg['pipeline']['deepfaune']
        if (pasta / ARQ_DEEPFAUNE).exists():
            return pasta, pasta / ARQ_DEEPFAUNE
        if local and (DEEPFAUNE_LOCAL / ARQ_DEEPFAUNE).exists():
            return DEEPFAUNE_LOCAL, DEEPFAUNE_LOCAL / ARQ_DEEPFAUNE
        raise FileNotFoundError(f'{ARQ_DEEPFAUNE} não está em {pasta} nem em {DEEPFAUNE_LOCAL}: rode '
                                'scripts/exportar_deepfaune.py (ou instalar.bat), ou use pipeline.classificador: yolo.')
    try:
        run_dir = resolver_run(cfg['caminhos']['runs'], args.run or cfg['pipeline']['run'], cfg['pipeline']['modelo'])
    except (FileNotFoundError, OSError):
        if local and not args.run and (MODELO_LOCAL / 'best.onnx').exists():
            return MODELO_LOCAL, MODELO_LOCAL / 'best.onnx'
        raise
    pesos = run_dir / cfg['pipeline']['modelo'] / 'weights'
    peso = pesos / 'best.onnx' if (pesos / 'best.onnx').exists() else pesos / 'best.pt'
    return run_dir, peso


def ler_limiares(cfg, run_dir, args):
    """--limiar > pipeline.limiar do config (número) > limiar.txt do run. pipeline.limiar_por_classe ajusta classes."""
    p = cfg['pipeline']
    if args.limiar is not None:
        padrao = args.limiar
    elif isinstance(p.get('limiar'), (int, float)):
        padrao = p['limiar']
    else:
        padrao = float((run_dir / 'limiar.txt').read_text())
    return Limiares(padrao, p.get('limiar_por_classe') or {})


def barra(i, n, arquivo, _t0=[None]):
    if _t0[0] is None:
        _t0[0] = time.time()
    feito = time.time() - _t0[0]
    resta = feito / i * (n - i) if i else 0
    nome = Path(arquivo).name if arquivo else 'pronto'
    print(f'\r  {i}/{n}  ~{resta / 60:4.1f} min restantes  {nome[:40]:<40}', end='', flush=True)
    if arquivo is None:
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--entrada', help='pasta com as fotos misturadas (subpastas incluídas)')
    ap.add_argument('--saida', help='pasta onde ficam vazia/, lobo/, ..., originais/ e os CSV')
    ap.add_argument('--simular', action='store_true', help='não move nada; grava resultados_simulacao.csv')
    ap.add_argument('--desfazer', action='store_true', help='lê log_movimentos.csv e devolve as fotos')
    ap.add_argument('--lote', help='com --desfazer: só este lote (coluna "lote" do log)')
    ap.add_argument('--run', help='usa o YOLO deste run em runs_etapa2 (padrão: pipeline.classificador do config.yaml)')
    ap.add_argument('--modelo', help=f'caminho de um {ARQ_DEEPFAUNE}, best.onnx ou best.pt (ignora --run)')
    ap.add_argument('--limiar', type=float, help='limiar do classificador (padrão: limiar.txt do modelo)')
    ap.add_argument('--exportar-onnx', action='store_true', help='cria best.onnx ao lado do best.pt do run e sai')
    ap.add_argument('--config', help='outro config.yaml')
    args = ap.parse_args()
    cfg = carregar(args.config)

    if args.desfazer:
        if not args.saida:
            ap.error('--desfazer precisa de --saida')
        feitas, falhas = desfazer(args.saida, args.lote)
        print(f'Desfeitas {feitas} operações.')
        for f in falhas:
            print('  FALHOU:', f['operacao'], f['destino'], '->', f['origem'], f['erro'])
        if falhas:
            print(f'{len(falhas)} falhas continuam no log_movimentos.csv: corrija e rode --desfazer de novo.')
        return 1 if falhas else 0

    run_dir, peso = localizar_modelo(cfg, args)
    if args.exportar_onnx:
        if peso.suffix == '.onnx' and peso.name == ARQ_DEEPFAUNE:
            ap.error('o DeepFaune se exporta com scripts/exportar_deepfaune.py; --exportar-onnx é para runs YOLO '
                     '(use com --run)')
        pt = peso.with_suffix('.pt')
        print('ONNX criado:', exportar_onnx(pt, cfg['classificador']['imgsz']))
        return 0
    if not (args.entrada and args.saida):
        ap.error('informe --entrada e --saida (ou --desfazer)')

    limiares = ler_limiares(cfg, run_dir, args)
    det = cfg['deteccao']
    detector = detector_do_config(det)
    print(f'Detector: {detector.descricao()}')
    print(f'Classificador: {peso}  | limiar {limiares.padrao}'
          + (f' {dict(limiares)}' if limiares else '')
          + f'  | sempre revisar: {cfg["pipeline"]["sempre_revisar"] or "nenhuma"}')
    triagem = Triagem(detector,
                      Classificador(peso, cfg['classificador']['imgsz']),
                      limiares, set(cfg['pipeline']['sempre_revisar'] or []), det['margem'])
    print(('SIMULAÇÃO (nada é movido): ' if args.simular else '') + f'{args.entrada} -> {args.saida}')

    t0 = time.time()
    linhas = triagem.processar_pasta(args.entrada, args.saida, simular=args.simular, progresso=barra)
    fotos = {r['arquivo']: r for r in linhas}
    erros = [r for r in fotos.values() if r.get('erro')]
    n = len(fotos)
    print(f'\n{n} fotos em {(time.time() - t0) / 60:.1f} min'
          + (f' ({(time.time() - t0) / n:.2f} s/foto)' if n else ''))
    destinos = Counter(d for r in fotos.values() if not r.get('erro') for d in r['destinos'].split(';'))
    for d, c in destinos.most_common():
        print(f'  {d:<16} {c}')
    if erros:
        print(f'{len(erros)} fotos com erro ficaram na entrada (ver coluna "erro" do CSV):')
        for r in erros[:10]:
            print('  ', r['arquivo'], r['erro'])
    return 0


if __name__ == '__main__':
    sys.exit(main())
