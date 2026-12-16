"""Congela a divisão treino/val/teste atual: grava o split de cada imagem (e da sua câmera) em
<base>/divisao_congelada.csv, a partir de saida_etapa1/imagens.csv (gerado pelo notebook 01).

Nas execuções seguintes do notebook 01, imagens e câmeras congeladas mantêm o split; fotos novas de
uma câmera congelada vão para o split dela; só grupos novos são distribuídos. Assim o teste do artigo
não muda quando os dados mudam.

Congele DEPOIS de conferir as fotos e rodar o notebook 01 (o teste precisa estar limpo).

    python scripts/congelar_divisao.py                 cria o arquivo (recusa se já existir)
    python scripts/congelar_divisao.py --substituir    recongela (o teste antigo deixa de valer!)
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fauna.config import carregar  # noqa: E402
from fauna.divisao import congelar  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--substituir', action='store_true', help='recongela; guarda o arquivo antigo com a data')
    args = ap.parse_args()
    P = carregar()['caminhos']
    destino = P['base'] / 'divisao_congelada.csv'
    origem = P['etapa1'] / 'imagens.csv'
    if not origem.exists():
        raise SystemExit(f'Não achei {origem}: rode o notebook 01 antes.')
    if destino.exists():
        if not args.substituir:
            raise SystemExit(f'{destino} já existe. Use --substituir para recongelar (o teste antigo deixa de valer).')
        antigo = destino.with_name(f'divisao_congelada_ate_{time.strftime("%Y-%m-%d_%H%M%S")}.csv')
        shutil.move(str(destino), str(antigo))
        print('Arquivo anterior guardado em', antigo)
    data = time.strftime('%Y-%m-%d %H:%M')
    n = congelar(origem, destino, data)
    print(f'Divisão congelada em {data}: {dict(n)} -> {destino}')


if __name__ == '__main__':
    main()
