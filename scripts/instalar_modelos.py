"""Deixa os modelos da ferramenta de triagem no PC, para ela rodar sem o Google Drive. Chamado por instalar.bat.

  - MegaDetector (deteccao.modelo e, se houver, deteccao.cascata.modelo do config.yaml) em ~/.sparrow-engine/models: do zip guardado no Drive
    (modelos/<id>.zip) se o Drive estiver neste PC, senão baixado da internet pelo sparrow-engine.
  - Classificador (pipeline.classificador no config.yaml): copia o modelo e o limiar.txt do Drive para esta pasta:
      deepfaune -> deepfaune_cabeca.onnx (~1,2 GB) de pipeline.deepfaune para models/deepfaune/;
      yolo      -> best.onnx do run de pipeline.run para models/classificador/.
    Sem o Drive, copie essa pasta de um PC que o tenha. classificar.py e gui.py usam o Drive quando ele existe,
    senão esta cópia.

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
    from classificar import ARQ_DEEPFAUNE, DEEPFAUNE_LOCAL, localizar_modelo, usa_deepfaune
    deepfaune = usa_deepfaune(cfg)
    local, arq = (DEEPFAUNE_LOCAL, ARQ_DEEPFAUNE) if deepfaune else (LOCAL, 'best.onnx')
    nome_modelo = 'deepfaune' if deepfaune else cfg['pipeline']['modelo']
    try:
        run_dir, peso = localizar_modelo(cfg, SimpleNamespace(modelo=None, run=None), local=False)
    except (FileNotFoundError, OSError):
        run_dir = peso = None
    if peso is not None and peso.suffix != '.onnx':
        raise SystemExit(f'O run {run_dir.name} não tem best.onnx. Crie com: '
                         r'.venv-md\Scripts\python classificar.py --exportar-onnx (precisa do ultralytics).')
    origem = local / 'origem.json'
    if peso is None:
        if (local / arq).exists():
            info = json.loads(origem.read_text(encoding='utf-8')) if origem.exists() else {}
            print(f'Classificador: sem o Drive; usando a cópia local ({info.get("run", "?")}).')
        else:
            dica = (' Ou exporte o DeepFaune: .venv-md\\Scripts\\python scripts/exportar_deepfaune.py'
                    if deepfaune else '')
            raise SystemExit(f'Classificador: o modelo não está no Drive deste PC e não há cópia local. Copie a pasta '
                             f'{local.relative_to(RAIZ)} de um PC com o Drive e rode de novo.{dica}')
    else:
        info = json.loads(origem.read_text(encoding='utf-8')) if origem.exists() else {}
        mesmo = (info.get('run') == run_dir.name and (local / arq).exists()
                 and (local / arq).stat().st_size == peso.stat().st_size)
        if mesmo and not atualizar:
            print(f'Classificador: cópia local já é de {run_dir.name}.')
        else:
            local.mkdir(parents=True, exist_ok=True)
            if deepfaune:
                print('Classificador: copiando o DeepFaune do Drive (~1,2 GB)...')
            shutil.copy2(peso, local / arq)
            if (run_dir / 'limiar.txt').exists():
                shutil.copy2(run_dir / 'limiar.txt', local / 'limiar.txt')
            origem.write_text(json.dumps({'run': run_dir.name, 'modelo': nome_modelo,
                                          'copiado_em': time.strftime('%Y-%m-%d %H:%M')}, indent=1),
                              encoding='utf-8')
            print(f'Classificador: copiado de {run_dir.name} para {local.relative_to(RAIZ)}.')
    import onnxruntime as ort
    ort.InferenceSession(str(local / arq), providers=['CPUExecutionProvider'])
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
