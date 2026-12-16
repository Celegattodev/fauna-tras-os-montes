"""Deixa os modelos da ferramenta de triagem no PC, para ela rodar sem o Google Drive. Chamado por instalar.bat.

  - MegaDetector (deteccao.modelo e, se houver, deteccao.cascata.modelo do config.yaml) em ~/.sparrow-engine/models: do zip guardado no Drive
    (modelos/<id>.zip) se o Drive estiver neste PC, senão baixado da internet pelo sparrow-engine.
  - Classificador: copia best.onnx e limiar.txt do run de pipeline.run (Drive) para models/classificador/ nesta
    pasta. Sem o Drive, copie essa pasta de um PC que o tenha. classificar.py e gui.py usam o run do Drive
    quando ele existe, senão esta cópia.

    .venv-md\\Scripts\\python scripts/instalar_modelos.py [--atualizar]
"""
import argparse
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from fauna.config import carregar  # noqa: E402

PASTA_MD = Path.home() / '.sparrow-engine' / 'models'
LOCAL = RAIZ / 'models' / 'classificador'


def detector(cfg):
    cascata = (cfg['deteccao'].get('cascata') or {}).get('modelo')
    for modelo in [cfg['deteccao']['modelo']] + ([cascata] if cascata else []):
        instalar_detector(cfg, modelo)


def instalar_detector(cfg, modelo):
    import sparrow_engine
    if (PASTA_MD / modelo).exists():
        print(f'MegaDetector {modelo}: já instalado.')
    else:
        zip_drive = cfg['caminhos']['base'] / 'modelos' / f'{modelo}.zip'
        PASTA_MD.mkdir(parents=True, exist_ok=True)
        if zip_drive.exists():
            print(f'MegaDetector {modelo}: copiando do Drive...')
            with zipfile.ZipFile(zip_drive) as z:
                z.extractall(PASTA_MD)
        else:
            print(f'MegaDetector {modelo}: baixando da internet (~30-110 MB)...')
            sparrow_engine.download_model(modelo)
    if modelo not in {m.id for m in sparrow_engine.list_models()}:
        raise SystemExit(f'O sparrow-engine não encontrou o modelo {modelo} depois da instalação.')
    print(f'MegaDetector {modelo}: ok.')


def classificador(cfg, atualizar):
    from classificar import localizar_modelo
    try:
        run_dir, peso = localizar_modelo(cfg, SimpleNamespace(modelo=None, run=None), local=False)
    except (FileNotFoundError, OSError):
        run_dir = peso = None
    if peso is not None and peso.suffix != '.onnx':
        raise SystemExit(f'O run {run_dir.name} não tem best.onnx. Crie com: '
                         r'.venv-md\Scripts\python classificar.py --exportar-onnx (precisa do ultralytics).')
    origem = LOCAL / 'origem.json'
    if peso is None:
        if (LOCAL / 'best.onnx').exists():
            info = json.loads(origem.read_text(encoding='utf-8')) if origem.exists() else {}
            print(f'Classificador: sem o Drive; usando a cópia local (run {info.get("run", "?")}).')
        else:
            raise SystemExit(f'Classificador: o Drive não está neste PC e não há cópia local. Copie a pasta '
                             f'{LOCAL.relative_to(RAIZ)} de um PC com o Drive e rode de novo.')
    else:
        info = json.loads(origem.read_text(encoding='utf-8')) if origem.exists() else {}
        mesmo = (info.get('run') == run_dir.name and (LOCAL / 'best.onnx').exists()
                 and (LOCAL / 'best.onnx').stat().st_size == peso.stat().st_size)
        if mesmo and not atualizar:
            print(f'Classificador: cópia local já é do run {run_dir.name}.')
        else:
            LOCAL.mkdir(parents=True, exist_ok=True)
            shutil.copy2(peso, LOCAL / 'best.onnx')
            if (run_dir / 'limiar.txt').exists():
                shutil.copy2(run_dir / 'limiar.txt', LOCAL / 'limiar.txt')
            origem.write_text(json.dumps({'run': run_dir.name, 'modelo': cfg['pipeline']['modelo'],
                                          'copiado_em': time.strftime('%Y-%m-%d %H:%M')}, indent=1),
                              encoding='utf-8')
            print(f'Classificador: copiado do run {run_dir.name} para {LOCAL.relative_to(RAIZ)}.')
    import onnxruntime as ort
    ort.InferenceSession(str(LOCAL / 'best.onnx'), providers=['CPUExecutionProvider'])
    print('Classificador: ok.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--atualizar', action='store_true', help='copia o classificador de novo mesmo se já existir')
    a = ap.parse_args()
    cfg = carregar()
    detector(cfg)
    classificador(cfg, a.atualizar)
    print('\nTudo pronto. Abra a ferramenta com dois cliques em Triagem.bat.')


if __name__ == '__main__':
    main()
