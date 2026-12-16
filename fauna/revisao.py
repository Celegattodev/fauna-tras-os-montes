"""Revisão humana das fotos que a triagem mandou para revisao_humana/ (usado pela interface, gui.py).

Para cada foto pendente, a pessoa escolhe uma ou mais classes (ou 'vazia'). Ao confirmar:
  - a cópia marcada vai para a pasta de cada classe escolhida (as cópias automáticas que já existiam
    são mantidas se a classe foi confirmada e apagadas se não foi);
  - a cópia marcada de revisao_humana/ é apagada;
  - a original sai de revisao_humana/originais/ e vai para originais/ (ou para vazia/, se a decisão for 'vazia').

Tudo fica no log_movimentos.csv com o lote original da foto, então `desfazer` (classificar.py --desfazer
ou o botão da interface) também desfaz as revisões. Cada decisão fica em revisoes.csv: sugestão do modelo,
decisão humana, se concordaram e quanto tempo levou. É o dado de HITL para o artigo.

Amostra das vazias: perder um animal em vazia/ é o pior erro, e essas fotos não passam pela revisão.
`amostra_vazias` sorteia fotos de vazia/ ainda não conferidas; se a pessoa achar um animal, a original
(sem marcação, porque não há caixa) é copiada para a pasta da classe e sai de vazia/ para originais/.
Em revisoes.csv essas linhas têm tipo = amostra_vazia; scripts/analisar_revisoes.py estima dali a taxa de
animais perdidos.
"""
import csv
import random
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from .pipeline import CAMPOS_LOG, LOG, ORIGINAIS, RESULTADOS, REVISAO, VAZIA, _livre, mover

REVISOES = 'revisoes.csv'
DUVIDOSA, AMOSTRA_VAZIA = 'duvidosa', 'amostra_vazia'
CAMPOS_REVISOES = ['quando', 'tipo', 'lote', 'arquivo', 'sugestao', 'decisao', 'concordou', 'segundos',
                   'problema_caixa']
# problemas nas caixas do MegaDetector que a pessoa pode apontar na revisão das duvidosas (código: descrição)
PROBLEMAS_CAIXA = {'duplicada': 'caixa duplicada (um animal, várias caixas)',
                   'cortada': 'caixa cortando o animal ou mal posicionada',
                   'sem_caixa': 'animal sem caixa'}


@dataclass
class Pendente:
    lote: str
    arquivo: str               # caminho relativo na pasta de entrada (coluna "arquivo" do resultados.csv)
    marcada: Path              # cópia com as caixas em revisao_humana/
    original: Path             # original sem marcação em revisao_humana/originais/
    copias: list               # cópias marcadas que a triagem já pôs em pastas de espécie
    deteccoes: list = field(default_factory=list)   # linhas do resultados.csv desta foto
    tipo: str = DUVIDOSA       # ou AMOSTRA_VAZIA (aí marcada == original, em vazia/)

    def sugestao(self):
        """Classes que o modelo viu, da mais para a menos confiante, sem repetir."""
        if self.tipo == AMOSTRA_VAZIA:
            return [VAZIA]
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


def vazias(saida):
    """Todas as fotos que estão em vazia/ (com lote e arquivo de origem) e as já conferidas na amostra."""
    saida = Path(saida).resolve()
    arquivo = {(r['lote'], r['original_em']): r['arquivo'] for r in _ler_csv(saida / RESULTADOS)}
    fotos = {}
    for o in _ler_csv(saida / LOG):
        d = Path(o['destino'])
        # só as que o detector mandou para vazia/ (vindas da entrada), não as que um humano pôs lá
        if o['operacao'] == 'movido' and d.parent == saida / VAZIA and saida not in Path(o['origem']).parents:
            fotos[d] = o['lote']
    lista = [Pendente(lote, arquivo.get((lote, f'{VAZIA}/{d.name}'), d.name), d, d, [], [], AMOSTRA_VAZIA)
             for d, lote in fotos.items() if d.exists()]
    conferidas = {(r['lote'], r['arquivo']) for r in _ler_csv(saida / REVISOES) if r.get('tipo') == AMOSTRA_VAZIA}
    return sorted(lista, key=lambda p: (p.lote, p.marcada.name)), conferidas


def amostra_vazias(saida, n, semente=None):
    """Sorteia até `n` fotos de vazia/ que ainda não foram conferidas. Sortear em várias sessões continua
    sendo uma amostra aleatória simples (sem reposição) do total de vazias."""
    lista, conferidas = vazias(saida)
    resto = [p for p in lista if (p.lote, p.arquivo) not in conferidas]
    return random.Random(semente).sample(resto, min(n, len(resto)))


def aplicar(saida, p, decisao, segundos=None, problemas=()):
    """Executa a decisão humana sobre a foto pendente `p`. `problemas`: códigos de PROBLEMAS_CAIXA que a pessoa
    marcou (só registrados, não mudam nada nos arquivos). Devolve um Feito (para `reverter`)."""
    saida = Path(saida).resolve()
    decisao = list(dict.fromkeys(decisao))
    if not decisao:
        raise ValueError('Escolha pelo menos uma classe.')
    if VAZIA in decisao and len(decisao) > 1:
        raise ValueError('"vazia" não combina com outras classes.')
    desconhecidos = set(problemas) - set(PROBLEMAS_CAIXA)
    if desconhecidos:
        raise ValueError(f'Problema de caixa desconhecido: {desconhecidos}')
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
    if p.tipo == DUVIDOSA:
        apagar(p.marcada)
        pasta = VAZIA if decisao == [VAZIA] else ORIGINAIS
        ops.append(('movido', p.original, mover(p.original, saida / pasta / p.original.name, an)))
    elif decisao != [VAZIA]:   # a vazia tinha animal (ou pessoa): a original sai de vazia/
        ops.append(('movido', p.original, mover(p.original, saida / ORIGINAIS / p.original.name, an)))

    sugestao = p.sugestao()
    _gravar_revisoes(saida, _ler_csv(saida / REVISOES) + [dict(
        quando=time.strftime('%Y-%m-%d %H:%M:%S'), tipo=p.tipo, lote=p.lote, arquivo=p.arquivo,
        sugestao=';'.join(sugestao), decisao=';'.join(decisao),
        concordou='sim' if set(sugestao) == set(decisao) else 'nao',
        segundos='' if segundos is None else round(segundos, 1),
        problema_caixa=';'.join(c for c in PROBLEMAS_CAIXA if c in problemas))])
    return Feito(p, decisao, ops)


def _gravar_revisoes(saida, linhas):
    """Regrava o revisoes.csv inteiro (é pequeno); linhas antigas sem 'tipo' são revisões de duvidosas."""
    tmp = Path(saida) / (REVISOES + '.tmp')
    with open(tmp, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, CAMPOS_REVISOES, extrasaction='ignore')
        w.writeheader()
        w.writerows({**r, 'tipo': r.get('tipo') or DUVIDOSA} for r in linhas)
    tmp.replace(Path(saida) / REVISOES)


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
    _gravar_revisoes(saida, linhas)


def descartar_lote(saida, lote=None):
    """Depois de `desfazer` um lote: as revisões dele saem de revisoes.csv para revisoes_desfeito_<data>.csv."""
    saida = Path(saida)
    linhas = _ler_csv(saida / REVISOES)
    sai = [r for r in linhas if lote is None or r['lote'] == lote]
    if not sai:
        return 0
    carimbo = time.strftime('%Y-%m-%d_%H%M%S')
    with open(saida / f'revisoes_desfeito_{carimbo}.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, CAMPOS_REVISOES, extrasaction='ignore')
        w.writeheader()
        w.writerows(sai)
    fica = [r for r in linhas if r not in sai]
    if fica:
        _gravar_revisoes(saida, fica)
    else:
        (saida / REVISOES).unlink()
    return len(sai)
