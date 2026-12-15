"""Revisão humana das fotos que a triagem mandou para revisao_humana/ (usado pela interface, gui.py).

Para cada foto pendente, a pessoa escolhe uma ou mais classes (ou 'vazia'). Ao confirmar:
  - a cópia marcada vai para a pasta de cada classe escolhida (as cópias automáticas que já existiam
    são mantidas se a classe foi confirmada e apagadas se não foi);
  - a cópia marcada de revisao_humana/ é apagada;
  - a original sai de revisao_humana/originais/ e vai para originais/ (ou para vazia/, se a decisão for 'vazia').

Tudo fica no log_movimentos.csv com o lote original da foto, então `desfazer` (classificar.py --desfazer
ou o botão da interface) também desfaz as revisões. Cada decisão fica em revisoes.csv: sugestão do modelo,
decisão humana, se concordaram e quanto tempo levou. É o dado de HITL para o artigo.
"""
import csv
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import CAMPOS_LOG, LOG, ORIGINAIS, RESULTADOS, REVISAO, VAZIA, _livre, mover

REVISOES = 'revisoes.csv'
CAMPOS_REVISOES = ['quando', 'lote', 'arquivo', 'sugestao', 'decisao', 'concordou', 'segundos']


@dataclass
class Pendente:
    lote: str
    arquivo: str               # caminho relativo na pasta de entrada (coluna "arquivo" do resultados.csv)
    marcada: Path              # cópia com as caixas em revisao_humana/
    original: Path             # original sem marcação em revisao_humana/originais/
    copias: list               # cópias marcadas que a triagem já pôs em pastas de espécie
    deteccoes: list = field(default_factory=list)   # linhas do resultados.csv desta foto

    def sugestao(self):
        """Classes que o modelo viu, da mais para a menos confiante, sem repetir."""
        animais = sorted((d for d in self.deteccoes if d.get('categoria_detector') == 'animal' and d.get('classe')),
                         key=lambda d: -float(d['conf_classe'] or 0))
        return list(dict.fromkeys(d['classe'] for d in animais))


@dataclass
class Feito:
    """O que uma revisão fez, na ordem, para poder voltar atrás."""
    pendente: Pendente
    decisao: list
    ops: list                  # ('movido', de, para) | ('criado', de, para) | ('apagado', caminho, bytes)


class _Anotador:
    """Acrescenta linhas ao log_movimentos.csv com o lote da foto (o mesmo formato do pipeline)."""

    def __init__(self, saida, lote):
        self.arq, self.lote = Path(saida) / LOG, lote

    def anotar(self, operacao, origem, destino):
        with open(self.arq, 'a', newline='', encoding='utf-8') as f:
            csv.DictWriter(f, CAMPOS_LOG).writerow(dict(
                lote=self.lote, quando=time.strftime('%Y-%m-%d %H:%M:%S'), operacao=operacao,
                origem=str(origem), destino=str(destino)))


def _ler_csv(arq):
    if not Path(arq).exists():
        return []
    with open(arq, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def carregar_pendentes(saida):
    """Fotos que estão em revisao_humana/ esperando decisão, em ordem de lote e nome."""
    saida = Path(saida).resolve()
    rev = saida / REVISAO
    grupos = {}                 # (lote, origem na entrada) -> criados e destino da original
    for o in _ler_csv(saida / LOG):
        g = grupos.setdefault((o['lote'], o['origem']), {'criados': [], 'movido': None})
        if o['operacao'] == 'criado':
            g['criados'].append(Path(o['destino']))
        elif o['operacao'] == 'movido':
            g['movido'] = Path(o['destino'])
    deteccoes = {}
    for r in _ler_csv(saida / RESULTADOS):
        deteccoes.setdefault((r['lote'], r['original_em']), []).append(r)

    pendentes = []
    for (lote, _), g in grupos.items():
        original = g['movido']
        if original is None or original.parent != rev / ORIGINAIS or not original.exists():
            continue
        marcadas = [p for p in g['criados'] if p.exists()]
        na_revisao = [p for p in marcadas if p.parent == rev]
        if not na_revisao:
            continue
        linhas = deteccoes.get((lote, original.relative_to(saida).as_posix()), [])
        pendentes.append(Pendente(lote, linhas[0]['arquivo'] if linhas else original.name, na_revisao[-1],
                                  original, [p for p in marcadas if p.parent != rev], linhas))
    return sorted(pendentes, key=lambda p: (p.lote, p.marcada.name))


def aplicar(saida, p, decisao, segundos=None):
    """Executa a decisão humana sobre a foto pendente `p`. Devolve um Feito (para `reverter`)."""
    saida = Path(saida).resolve()
    decisao = list(dict.fromkeys(decisao))
    if not decisao:
        raise ValueError('Escolha pelo menos uma classe.')
    if VAZIA in decisao and len(decisao) > 1:
        raise ValueError('"vazia" não combina com outras classes.')
    an, ops = _Anotador(saida, p.lote), []

    def apagar(caminho):
        dados = caminho.read_bytes()
        caminho.unlink()
        an.anotar('apagado', caminho, '')
        ops.append(('apagado', caminho, dados))

    existentes = {c.parent.name: c for c in p.copias if c.exists()}
    for classe in decisao:
        if classe != VAZIA and classe not in existentes:
            destino = _livre(saida / classe / p.marcada.name)
            destino.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p.marcada, destino)
            an.anotar('criado', p.marcada, destino)
            ops.append(('criado', p.marcada, destino))
    for classe, copia in existentes.items():
        if classe not in decisao:
            apagar(copia)
    apagar(p.marcada)
    pasta = VAZIA if decisao == [VAZIA] else ORIGINAIS
    ops.append(('movido', p.original, mover(p.original, saida / pasta / p.original.name, an)))

    sugestao = p.sugestao()
    arq = saida / REVISOES
    novo = not arq.exists()
    with open(arq, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, CAMPOS_REVISOES)
        if novo:
            w.writeheader()
        w.writerow(dict(quando=time.strftime('%Y-%m-%d %H:%M:%S'), lote=p.lote, arquivo=p.arquivo,
                        sugestao=';'.join(sugestao), decisao=';'.join(decisao),
                        concordou='sim' if set(sugestao) == set(decisao) else 'nao',
                        segundos='' if segundos is None else round(segundos, 1)))
    return Feito(p, decisao, ops)


def reverter(saida, feito):
    """Desfaz uma revisão: a foto volta para revisao_humana/ como estava."""
    saida = Path(saida).resolve()
    an = _Anotador(saida, feito.pendente.lote)
    for op, a, b in reversed(feito.ops):
        if op == 'movido':
            if a.exists():
                raise FileExistsError(f'{a} já existe; não sobrescrevo')
            shutil.move(str(b), str(a))
            an.anotar('movido', b, a)
        elif op == 'criado':
            Path(b).unlink(missing_ok=True)
            an.anotar('apagado', b, '')
        elif op == 'apagado':
            a.parent.mkdir(parents=True, exist_ok=True)
            a.write_bytes(b)
            an.anotar('criado', a, a)
    # tira a última linha desta foto do revisoes.csv
    linhas = _ler_csv(saida / REVISOES)
    for i in range(len(linhas) - 1, -1, -1):
        if linhas[i]['lote'] == feito.pendente.lote and linhas[i]['arquivo'] == feito.pendente.arquivo:
            del linhas[i]
            break
    with open(saida / REVISOES, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, CAMPOS_REVISOES)
        w.writeheader()
        w.writerows(linhas)
