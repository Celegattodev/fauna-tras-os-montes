"""Avaliação do MegaDetector para a ferramenta (Fase 2): modelo, limiar (deteccao.conf_pipeline) e cascata.

Usa detecções já gravadas, sem rodar o detector: baixo_<modelo>.jsonl (scripts/detectar_baixo.py, todas as caixas
>= 0,01) quando existir, senão progresso_<modelo>.jsonl do notebook 01 (só caixas >= 0,20). O gabarito "há animal
visível?" vem de fauna/gabarito.py. O detector não foi treinado com estes dados, mas os limiares são ESCOLHIDOS
fora do teste e só MEDIDOS no teste congelado, como os do classificador.

Na ferramenta, uma foto vai para vazia/ quando nenhuma caixa (de qualquer categoria) passa do limiar. Por isso:
  recall         = fotos com animal que NÃO vão para vazia/ (o erro mais grave é perder um animal)
  recall_animal  = fotos com animal em que há uma caixa "animal" acima do limiar (senão vão para outros/)
  falso positivo = fotos sem animal que saem de vazia/ (custo: vão para classificação e, quase sempre, revisão)

Cascata: o -c roda em todas as fotos; com confiança máxima >= alto a foto segue, < baixo vai para vazia/, e no
meio (zona cinzenta) o -e decide com o seu limiar.

    .venv-md\\Scripts\\python scripts/avaliar_detector.py [--alvo 0.99] [--markdown detector.md]
"""
import argparse
import math
import statistics
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fauna.config import carregar  # noqa: E402
from fauna.gabarito import GABARITO, deteccoes, gabarito, imagens, tempos  # noqa: E402

C, E = 'MDV6-yolov10-c', 'MDV6-yolov10-e'
LIMIARES = [0.05, 0.10, 0.15] + [round(0.20 + 0.05 * k, 2) for k in range(11)]   # 0,05 a 0,70
# os limiares são escolhidos na validação: no treino, as fotos sem recorte não foram conferidas (viés otimista)
SELECAO, TESTE = ('val',), ('test', 'test_camtrap')
VAL = SELECAO
# só fotoarmadilha: close-ups do Roboflow e do iNaturalist (animal ocupando o quadro) e paisagens do Commons não
# são o que a ferramenta vai ver, e o MegaDetector falha de propósito em boa parte deles
FONTES_FOTOARMADILHA = ('gbif', 'lila', 'camtrap')
CASCATA = list(product([0.02, 0.05, 0.10, 0.15, 0.20], [0.30, 0.40, 0.50, 0.60, 0.70], [0.20, 0.30, 0.40, 0.50]))


def wilson(k, n, z=1.96):
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - m), min(1.0, c + m)


def fmt(k, n):
    if n == 0:
        return '—'
    lo, hi = wilson(k, n)
    return f'{100 * k / n:.1f}% ({k}/{n}; IC95% {100 * lo:.1f}–{100 * hi:.1f})'


def pct(k, n):
    return f'{100 * k / n:.1f}%' if n else '—'


def tabela(cab, linhas):
    out = ['| ' + ' | '.join(cab) + ' |', '|' + '---|' * len(cab)]
    out += ['| ' + ' | '.join(str(c) for c in l) + ' |' for l in linhas]
    return '\n'.join(out)


def maximos(dets):
    """(maior confiança de qualquer caixa, maior confiança de caixa 'animal')."""
    qualquer = max((d['conf'] for d in dets), default=0.0)
    animal = max((d['conf'] for d in dets if d['rotulo'] == 'animal'), default=0.0)
    return qualquer, animal


def contar(itens, t):
    """itens: [(tem_animal, conf_qualquer, conf_animal, imagem)] -> (tp, pos, tp_animal, fp, neg)."""
    pos = [i for i in itens if i[0]]
    neg = [i for i in itens if not i[0]]
    return (sum(i[1] >= t for i in pos), len(pos), sum(i[2] >= t for i in pos),
            sum(i[1] >= t for i in neg), len(neg))


def maior_limiar(itens, alvo):
    """O maior limiar com recall >= alvo (None se nenhum chega)."""
    ok = [t for t in LIMIARES if (c := contar(itens, t))[1] and c[0] / c[1] >= alvo]
    return max(ok) if ok else None


def cascata(itens, baixo, alto, lim_e):
    """itens: [(tem_animal, max_c, max_e, imagem)] -> (tp, pos, fp, neg, n_para_e)."""
    tp = fp = n_e = 0
    for g, mc, me, _ in itens:
        if mc >= alto:
            segue = True
        elif mc < baixo:
            segue = False
        else:
            n_e += 1
            segue = me >= lim_e
        tp += g and segue
        fp += (not g) and segue
    pos = sum(1 for i in itens if i[0])
    return tp, pos, fp, len(itens) - pos, n_e


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--base', type=Path, help='pasta fotoarmadilhas (padrão: do config.yaml)')
    ap.add_argument('--alvo', type=float, default=0.99, help='recall mínimo na seleção (padrão 0,99)')
    ap.add_argument('--markdown', type=Path, help='grava o relatório também neste arquivo')
    ap.add_argument('--todas-fontes', action='store_true',
                    help='inclui Roboflow, iNaturalist e Commons (padrão: só fotoarmadilha)')
    a = ap.parse_args()
    if not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding='utf-8')

    cfg = carregar(Path(__file__).resolve().parent.parent / 'config.yaml')
    base = a.base or cfg['caminhos']['base']
    atual = cfg['deteccao']['conf_pipeline']
    imgs = imagens(base)
    fora = Counter()
    if not a.todas_fontes:
        fora = Counter(l['fonte'] or '(solta)' for l in imgs.values() if not l['fonte'].startswith(FONTES_FOTOARMADILHA))
        imgs = {im: l for im, l in imgs.items() if l['fonte'].startswith(FONTES_FOTOARMADILHA)}
    gab = gabarito(base, imgs)
    # detecções: as de limiar baixo substituem as do notebook 01 onde existirem
    det, baixo = {}, {}
    for m in (C, E):
        baixo[m] = deteccoes(base, m, baixo=True)
        det[m] = {**deteccoes(base, m), **baixo[m]}
    seg = {m: statistics.median(t.values()) if (t := tempos(base, m)) else None for m in (C, E)}
    R = []
    p = R.append

    p('# Avaliação do detector (MegaDetector V6)\n')
    if fora:
        p(f'Só fontes de fotoarmadilha; fora: {sum(fora.values())} imagens (' +
          ', '.join(f'{f} {n}' for f, n in fora.most_common()) + '). Use --todas-fontes para incluí-las.\n')
    sem = [im for im, g in gab.items() if g is None]
    por_split = Counter(imgs[im]['split'] for im in sem)
    p(f'{len(imgs)} imagens; com gabarito: {sum(g is True for g in gab.values())} com animal e '
      f'{sum(g is False for g in gab.values())} sem animal. **{len(sem)} sem gabarito** '
      + (f'({", ".join(f"{s} {n}" for s, n in sorted(por_split.items()))}): ficam fora das contas. '
         f'Para conferi-las: `scripts/gabarito_detector.py` (grava {GABARITO}).' if sem else '') + '\n')
    neg_fontes = Counter(imgs[im]['fonte'] or '(solta)' for im, g in gab.items() if g is False)
    p('Fotos sem animal por fonte: ' + ', '.join(f'{f} {n}' for f, n in neg_fontes.most_common()) +
      '. Não há fotos só com pessoas ou veículos: o destino outros/ não é avaliado aqui.\n')
    p('Detecções com limiar baixo (0,01): ' + ', '.join(
        f'{m[-1]} {sum(im in baixo[m] for im in imgs)} imagens' for m in (C, E)) +
      '. Sem elas, só existem caixas ≥ 0,20 e os limiares menores ficam otimistas para a foto.\n')
    if any(seg.values()):
        p('Tempo de detecção na CPU (mediana, sem ler o arquivo): ' + ', '.join(
            f'`{m}` {s:.2f} s/foto' for m, s in seg.items() if s) + '.\n')

    def itens(modelo, splits):
        return [(g, *maximos(det[modelo][im]), im) for im, g in gab.items()
                if g is not None and imgs[im]['split'] in splits and im in det[modelo]]

    # ---- 1. curva do -c
    sel, tst = itens(C, SELECAO), itens(C, TESTE)
    sem_sel, sem_tst = ([maximos(det[C][im])[0] for im, g in gab.items()
                         if g is None and imgs[im]['split'] in splits and im in det[C]]
                        for splits in (SELECAO, TESTE))
    linhas = []
    for t in LIMIARES:
        s, te = contar(sel, t), contar(tst, t)
        pior_s = s[1] + sum(c < t for c in sem_sel)
        pior_t = te[1] + sum(c < t for c in sem_tst)
        linhas.append([f'{t:.2f}' + (' (atual)' if abs(t - atual) < 1e-9 else ''),
                       fmt(s[0], s[1]), pct(s[0], pior_s), fmt(s[3], s[4]),
                       fmt(te[0], te[1]), pct(te[0], pior_t), fmt(te[2], te[1]), fmt(te[3], te[4])])
    p(f'## 1. `{C}` sozinho: recall e falsos positivos por limiar\n')
    p(tabela(['limiar', 'recall seleção', 'pior caso', 'FP seleção', 'recall teste', 'pior caso',
              'recall teste (caixa animal)', 'FP teste'], linhas) + '\n')
    p(f'Seleção = validação ({sum(i[0] for i in sel)} com animal, {sum(not i[0] for i in sel)} sem); '
      f'teste = test + test_camtrap ({sum(i[0] for i in tst)} com animal, {sum(not i[0] for i in tst)} sem).')
    if sem_sel or sem_tst:
        p(f'"Pior caso" conta as fotos sem gabarito ({len(sem_sel)} na seleção, {len(sem_tst)} no teste) abaixo '
          'do limiar como animais perdidos. Enquanto houver fotos sem gabarito, o recall observado é **otimista**: '
          'as fotos "com animal" conferidas vieram quase todas da conferência do notebook 01, que só mostrava '
          'fotos com caixa ≥ conf_recorte (0,50).')
    t = maior_limiar(sel, a.alvo)
    if t is None:
        p(f'\n**Nenhum limiar chega a recall {a.alvo:.0%} na seleção com o `-c` sozinho.**\n')
        t = atual
    else:
        p(f'\n**Limiar do `-c` sozinho: {t:.2f}**, o maior com recall ≥ {a.alvo:.0%} na seleção '
          f'(no config.yaml está {atual:.2f}).' + (' **Provisório** (seleção sem gabarito completo).'
                                                    if sem_sel else '') + '\n')

    # ---- 2. detalhes no teste com esse limiar
    p(f'## 2. Teste com o `-c` a {t:.2f}, por espécie e por fonte\n')
    for nome, chave in (('espécie', 'especie'), ('fonte', 'fonte')):
        grupos = defaultdict(list)
        for i in tst:
            grupos[imgs[i[3]][chave] or '(solta)'].append(i)
        linhas = [[g, fmt((c := contar(its, t))[0], c[1]), fmt(c[2], c[1]), fmt(c[3], c[4])]
                  for g, its in sorted(grupos.items())]
        p(tabela([nome, 'recall', 'recall (caixa animal)', 'FP'], linhas) + '\n')
    perdidas = sorted(i[3] for i in tst if i[0] and i[1] < t)
    p(f'Fotos com animal perdidas no teste ({len(perdidas)}):\n')
    p('\n'.join(f'- `{im}` (-c {maximos(det[C][im])[0]:.2f}'
                + (f', -e {maximos(det[E][im])[0]:.2f}' if im in det[E] else '') + ')' for im in perdidas)
      or '- nenhuma')
    fps = sorted(i[3] for i in tst if not i[0] and i[1] >= t)
    if fps:
        p(f'\nFotos sem animal que sairiam de vazia/ no teste ({len(fps)}):\n')
        p('\n'.join(f'- `{im}` ({maximos(det[C][im])[0]:.2f})' for im in fps))
    p('')

    # ---- 3. -c, -e e cascata nas mesmas imagens (validação escolhe, teste mede)
    p('## 3. `-c` sozinho, `-e` sozinho e cascata, nas mesmas imagens\n')
    ambos = {im for im in imgs if im in baixo[C] and im in baixo[E]}
    if not ambos:
        p('Ainda não há imagens com detecção de limiar baixo dos dois modelos (scripts/detectar_baixo.py).\n')
    else:
        def par(splits):
            return [(gab[im], maximos(det[C][im])[0], maximos(det[E][im])[0], im) for im in ambos
                    if gab[im] is not None and imgs[im]['split'] in splits]
        pv, pt = par(VAL), par(TESTE)
        sem_val = sum(1 for im in ambos if gab[im] is None and imgs[im]['split'] in VAL)
        p(f'Validação: {sum(i[0] for i in pv)} com animal, {sum(not i[0] for i in pv)} sem'
          + (f' ({sem_val} sem gabarito, fora)' if sem_val else '') +
          f'; teste: {sum(i[0] for i in pt)} com animal, {sum(not i[0] for i in pt)} sem. '
          f'Limiares escolhidos na validação (recall ≥ {a.alvo:.0%}, depois o menor FP, depois o mais rápido) '
          'e medidos no teste.\n')
        sc, se = seg[C] or 0.0, seg[E] or 0.0
        linhas = []
        for m, k in ((C, 1), (E, 2)):
            iv = [(i[0], i[k], i[k], i[3]) for i in pv]
            it = [(i[0], i[k], i[k], i[3]) for i in pt]
            lm = maior_limiar(iv, a.alvo)
            if lm is None:
                linhas.append([f'`{m}` sozinho', '—', 'não chega ao alvo na validação', '', '', ''])
                continue
            v, te = contar(iv, lm), contar(it, lm)
            linhas.append([f'`{m}` sozinho', f'{lm:.2f}', fmt(v[0], v[1]), fmt(te[0], te[1]), fmt(te[3], te[4]),
                           f'{1000 * (sc if m == C else se) / 60:.0f} min'])
        boas = []
        for b, al, le in CASCATA:
            if b >= al:
                continue
            tp, pos, fp, neg, n_e = cascata(pv, b, al, le)
            if pos and tp / pos >= a.alvo:
                boas.append((fp / max(neg, 1), n_e / len(pv), (b, al, le)))
        if boas:
            fp_v, frac_v, (b, al, le) = min(boas)
            v, te = cascata(pv, b, al, le), cascata(pt, b, al, le)
            frac_t = te[4] / len(pt)
            linhas.append([f'cascata (-c < {b:.2f} vazia; ≥ {al:.2f} segue; meio: -e ≥ {le:.2f})', '—',
                           fmt(v[0], v[1]), fmt(te[0], te[1]), fmt(te[2], te[3]),
                           f'{1000 * (sc + frac_t * se) / 60:.0f} min ({100 * frac_t:.0f}% vão ao -e)'])
        else:
            linhas.append(['cascata', '—', 'nenhuma combinação chega ao alvo na validação', '', '', ''])
        p(tabela(['estratégia', 'limiar', 'recall validação', 'recall teste', 'FP teste', 'tempo / 1000 fotos'],
                 linhas) + '\n')
        p('O tempo é só o do detector (mediana por foto); a leitura do arquivo e o classificador vêm por cima. A '
          'fração que vai ao `-e` depende de quantas vazias o lote tem: aqui é a do teste.\n')
        # as combinações da cascata, para a discussão
        linhas = []
        for b, al, le in CASCATA:
            if b >= al:
                continue
            v, te = cascata(pv, b, al, le), cascata(pt, b, al, le)
            linhas.append([f'{b:.2f}', f'{al:.2f}', f'{le:.2f}', pct(v[0], v[1]), pct(v[2], v[3]),
                           pct(v[4], len(pv)), pct(te[0], te[1]), pct(te[2], te[3]), pct(te[4], len(pt))])
        linhas.sort(key=lambda l: (-float(l[3][:-1]), float(l[4][:-1]), float(l[5][:-1])))
        p('<details><summary>Todas as combinações da cascata (ordenadas pela validação)</summary>\n')
        p(tabela(['baixo', 'alto', 'limiar -e', 'recall val', 'FP val', '% ao -e val', 'recall teste', 'FP teste',
                  '% ao -e teste'], linhas[:30]) + '\n')
        p('</details>\n')

    texto = '\n'.join(R)
    print(texto)
    if a.markdown:
        a.markdown.write_text(texto, encoding='utf-8')


if __name__ == '__main__':
    main()
