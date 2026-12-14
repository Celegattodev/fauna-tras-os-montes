"""Previsão do classificador em pastas de recortes, métricas, matriz de confusão e curva do limiar."""
from pathlib import Path

import numpy as np
import pandas as pd

from .config import IMG_EXTS

TINTA, TINTA_2, GRADE = '#191919', '#666666', '#e5e5e5'
SERIE_1, SERIE_2 = '#257de0', '#f47230'


def estilo_graficos():
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.edgecolor': TINTA_2, 'axes.labelcolor': TINTA, 'xtick.color': TINTA_2,
                         'ytick.color': TINTA_2, 'text.color': TINTA, 'axes.spines.top': False,
                         'axes.spines.right': False, 'font.size': 11})


def prever(peso, pasta_split, imgsz=224):
    """Classifica todos os recortes de <pasta_split>/<classe>/*.jpg. Devolve recorte, real, previsto, confianca."""
    from ultralytics import YOLO
    pasta = Path(pasta_split)
    if not pasta.is_dir():
        return pd.DataFrame(columns=['recorte', 'real', 'previsto', 'confianca'])
    modelo = YOLO(str(peso))
    caminhos = [p for c in sorted(pasta.iterdir()) if c.is_dir()
                for p in sorted(c.iterdir()) if p.suffix.lower() in IMG_EXTS]
    linhas = []
    for p, res in zip(caminhos, modelo.predict([str(p) for p in caminhos], imgsz=imgsz,
                                               stream=True, verbose=False)):
        linhas.append(dict(recorte=str(p), real=p.parent.name,
                           previsto=modelo.names[int(res.probs.top1)],
                           confianca=float(res.probs.top1conf)))
    return pd.DataFrame(linhas)


def metricas(df):
    """Acurácia, F1 macro e fração de previsões 'lobo' (o sintoma do atalho "noturno = lobo")."""
    from sklearn.metrics import accuracy_score, f1_score
    if not len(df):
        return {}
    return dict(n=len(df), acuracia=round(float(accuracy_score(df['real'], df['previsto'])), 3),
                f1_macro=round(float(f1_score(df['real'], df['previsto'], average='macro')), 3),
                previsto_lobo=round(float((df['previsto'] == 'lobo').mean()), 3))


def matriz(df, titulo, arquivo=None):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix
    classes = sorted(set(df['real']) | set(df['previsto']))
    cm = confusion_matrix(df['real'], df['previsto'], labels=classes)
    fig, ax = plt.subplots(figsize=(1.3 * len(classes) + 2, 1.1 * len(classes) + 1.5))
    ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(classes)), classes, rotation=30, ha='right')
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel('Previsto')
    ax.set_ylabel('Real')
    lim = cm.max() / 2 if cm.size else 0
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > lim else TINTA)
    ax.spines[:].set_visible(False)
    ax.set_title(titulo, loc='left')
    fig.tight_layout()
    if arquivo:
        fig.savefig(arquivo, dpi=200)
    plt.show()


def curva_hitl(df):
    """Para cada limiar t: fração aceita automaticamente (confiança >= t) e acurácia dessas decisões."""
    linhas = []
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
        aceito = df['confianca'] >= t
        acc = (df.loc[aceito, 'real'] == df.loc[aceito, 'previsto']).mean() if aceito.any() else np.nan
        linhas.append(dict(limiar=t, automatico=aceito.mean(), acuracia_automatico=acc))
    return pd.DataFrame(linhas)


def escolher_limiar(curva, alvo):
    """Menor limiar cuja acurácia automática atinge o alvo (0,99 se nenhum atingir)."""
    ok = curva[curva['acuracia_automatico'] >= alvo]
    return float(ok['limiar'].min()) if len(ok) else 0.99


def aplicar_limiar(df, limiar):
    auto = df['confianca'] >= limiar
    certo = df['real'] == df['previsto']
    return dict(automatico=round(float(auto.mean()), 3),
                acuracia_automatico=round(float(certo[auto].mean()), 3) if auto.any() else np.nan,
                lobo_falso_automatico=int((auto & (df['previsto'] == 'lobo') & (df['real'] != 'lobo')).sum()))
