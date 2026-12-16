"""Números de human-in-the-loop para o artigo, a partir das pastas de resultado da ferramenta de triagem.

Lê resultados.csv (o que a triagem decidiu) e revisoes.csv (o que a pessoa decidiu na interface) e mostra:
  1. Triagem: quantas fotos foram para cada pasta e quantas foram decididas sem humano.
  2. Duvidosas revisadas: quantas vezes o modelo acertou, onde errou (sugestão x decisão) e o tempo gasto.
  3. Esforço: tempo de revisar só as duvidosas x tempo estimado de olhar todas as fotos.
  4. Vazias: animais perdidos pelo detector na amostra de vazia/, com intervalo de confiança de 95% (Wilson)
     e a estimativa para o total de vazias.
  5. Problemas na caixa do detector apontados na revisão das duvidosas, e o acerto do modelo com e sem eles.

    python scripts/analisar_revisoes.py RESULTADO [RESULTADO2 ...] [--markdown resumo.md]

Com várias pastas, os números são somados. A saída é em Markdown, para colar nas notas do artigo.
"""
import argparse
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fauna.pipeline import RESULTADOS, REVISAO, VAZIA  # noqa: E402
from fauna.revisao import (AMOSTRA_VAZIA, DUVIDOSA, PROBLEMAS_CAIXA, REVISOES, _ler_csv,  # noqa: E402
                           carregar_pendentes, vazias)


def wilson(k, n, z=1.96):
    """Intervalo de Wilson para uma proporção k/n (bom mesmo com k = 0 ou n pequeno)."""
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def pct(a, b):
    return f'{100 * a / b:.1f}%' if b else '—'


def tabela(cab, linhas):
    out = ['| ' + ' | '.join(cab) + ' |', '|' + '|'.join('---' for _ in cab) + '|']
    out += ['| ' + ' | '.join(str(x) for x in ln) + ' |' for ln in linhas]
    return '\n'.join(out)


def segundos(rows):
    return [float(r['segundos']) for r in rows if r.get('segundos')]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('saidas', nargs='+', help='pasta(s) de resultado da triagem')
    ap.add_argument('--markdown', help='também grava o relatório neste arquivo')
    args = ap.parse_args()
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding='utf-8')   # acentos certos ao redirecionar para arquivo

    fotos, revs, n_vazias, pendentes = {}, [], 0, 0
    for s in map(Path, args.saidas):
        if not (s / RESULTADOS).exists():
            sys.exit(f'Sem {RESULTADOS} em {s}')
        for r in _ler_csv(s / RESULTADOS):
            if not r.get('erro'):
                fotos[(str(s), r['lote'], r['arquivo'])] = r     # uma linha por foto (as outras são animais extra)
        # revisões de lotes desfeitos (classificar.py --desfazer não mexe no revisoes.csv) ficam de fora
        lotes = {k[1] for k in fotos if k[0] == str(s)}
        rv = [r for r in _ler_csv(s / REVISOES) if r['lote'] in lotes]
        # classes em ordem alfabética, para 'lobo;javali' e 'javali;lobo' caírem na mesma célula
        revs += [{**r, 'tipo': r.get('tipo') or DUVIDOSA,
                  'sugestao': ';'.join(sorted(filter(None, r['sugestao'].split(';')))),
                  'decisao': ';'.join(sorted(r['decisao'].split(';')))} for r in rv]
        lista, _ = vazias(s)
        # vazias do detector = as que ainda estão em vazia/ + as que a amostra achou com animal (já saíram)
        n_vazias += len(lista) + sum(1 for r in rv if r.get('tipo') == AMOSTRA_VAZIA and r['decisao'] != VAZIA)
        pendentes += len(carregar_pendentes(s))

    out = [f'# Revisão humana — {", ".join(Path(s).name for s in args.saidas)}', '']

    # 1. triagem
    n = len(fotos)
    destinos = Counter(d for r in fotos.values() for d in r['destinos'].split(';'))
    auto = sum(1 for r in fotos.values() if r['automatica'] == 'sim')
    out += ['## 1. Triagem automática', '',
            f'{n} fotos; {auto} ({pct(auto, n)}) decididas sem humano e {n - auto} ({pct(n - auto, n)}) '
            'mandadas para revisão. Uma foto com duas espécies conta nas duas pastas.', '',
            tabela(['pasta', 'fotos', '% das fotos'], [(d, c, pct(c, n)) for d, c in destinos.most_common()]), '']

    # 2. duvidosas
    dv = [r for r in revs if r['tipo'] == DUVIDOSA]
    out += ['## 2. Fotos duvidosas revisadas', '']
    if dv:
        ok = sum(1 for r in dv if r['concordou'] == 'sim')
        lo, hi = wilson(ok, len(dv))
        seg = segundos(dv)
        out += [f'{len(dv)} revisadas ({pendentes} ainda pendentes em {REVISAO}/). O modelo acertou {ok} '
                f'({pct(ok, len(dv))}; IC95% {100 * lo:.1f}–{100 * hi:.1f}%).',
                f'Tempo por foto: média {statistics.mean(seg):.1f} s, mediana {statistics.median(seg):.1f} s.'
                if seg else '', '',
                'Sugestão do modelo × decisão humana (linhas = sugestão):', '']
        sug = sorted({r['sugestao'] or '(nada)' for r in dv})
        dec = sorted({r['decisao'] for r in dv})
        cont = Counter((r['sugestao'] or '(nada)', r['decisao']) for r in dv)
        out += [tabela(['sugestão \\ decisão'] + dec + ['acerto'],
                       [[s] + [cont[(s, d)] or '' for d in dec] + [pct(cont[(s, s)], sum(cont[(s, d)] for d in dec))]
                        for s in sug]), '']
    else:
        out += [f'Nenhuma revisão ainda ({pendentes} pendentes).', '']

    # 3. esforço
    out += ['## 3. Esforço humano', '']
    seg = segundos(dv)
    if seg and n:
        t = statistics.mean(seg)
        a_revisar = n - auto
        out += [f'Com {t:.1f} s por foto: revisar só as duvidosas ({a_revisar} fotos) leva ~{a_revisar * t / 60:.1f} min; '
                f'olhar todas as {n} fotos levaria ~{n * t / 60:.1f} min. Economia estimada: '
                f'{pct(auto, n)} do tempo.',
                '(Estimativa: supõe que olhar uma foto fácil leva o mesmo que uma duvidosa. Isso superestima o '
                'cenário manual, porque as fáceis tendem a ser mais rápidas; a economia real pode ser menor.)', '']
    else:
        out += ['Sem tempos de revisão ainda.', '']

    # 4. vazias
    va = [r for r in revs if r['tipo'] == AMOSTRA_VAZIA]
    out += ['## 4. Animais perdidos em vazia/ (amostra aleatória)', '']
    if va:
        k = sum(1 for r in va if r['decisao'] != VAZIA)
        lo, hi = wilson(k, len(va))
        achados = Counter(c for r in va if r['decisao'] != VAZIA for c in r['decisao'].split(';'))
        out += [f'{len(va)} de {n_vazias} vazias conferidas ({pct(len(va), n_vazias)}); com animal ou pessoa: {k}, '
                f'{pct(k, len(va))} (IC95% {100 * lo:.1f}–{100 * hi:.1f}%).',
                f'Estimativa para todas as vazias: ~{round(n_vazias * k / len(va))} fotos com animal ou pessoa '
                f'(entre {math.floor(n_vazias * lo)} e {math.ceil(n_vazias * hi)}).']
        if achados:
            out += ['Encontrados: ' + ', '.join(f'{c} {q}' for c, q in achados.most_common()) + '.']
        out += ['']
    else:
        out += [f'Nenhuma vazia conferida ainda ({n_vazias} em vazia/). Use "Amostra das vazias" na interface.', '']

    # 5. problemas na caixa (só nas duvidosas: as decididas sozinhas não passam por ninguém)
    out += ['## 5. Problemas na caixa do detector (fotos duvidosas)', '']
    if dv:
        com = [r for r in dv if r.get('problema_caixa')]
        sem = [r for r in dv if not r.get('problema_caixa')]
        cont = Counter(c for r in com for c in r['problema_caixa'].split(';'))
        out += [f'{len(com)} de {len(dv)} duvidosas revisadas ({pct(len(com), len(dv))}) tinham algum problema na caixa. '
                'Uma foto pode ter mais de um problema. A taxa vale só para as duvidosas, não para todas as fotos.', '',
                tabela(['problema', 'fotos', '% das duvidosas'],
                       [(desc, cont[c], pct(cont[c], len(dv))) for c, desc in PROBLEMAS_CAIXA.items()]), '',
                tabela(['caixa', 'fotos', 'modelo acertou'],
                       [(rot, len(rs), pct(sum(1 for r in rs if r['concordou'] == 'sim'), len(rs)))
                        for rot, rs in (('com problema', com), ('sem problema', sem))]), '']
    else:
        out += ['Nenhuma duvidosa revisada ainda.', '']

    texto = '\n'.join(out)
    print(texto)
    if args.markdown:
        Path(args.markdown).write_text(texto, encoding='utf-8')


if __name__ == '__main__':
    main()
