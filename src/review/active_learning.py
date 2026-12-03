import numpy as np
import pandas as pd


def calcular_entropia(probs: np.ndarray) -> np.ndarray:
    """Calcula a entropia de Shannon para medir a incerteza das previsões."""
    eps = 1e-12
    probs_clip = np.clip(probs, eps, 1.0)
    return -np.sum(probs_clip * np.log(probs_clip), axis=1)


def filtrar_para_revisao_humana(df_predicoes: pd.DataFrame, alpha: float = 0.80) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Separa previsões aceites automaticamente (confiança >= alpha)
    das previsões incertas encaminhadas para Human-in-the-Loop (< alpha).
    """
    auto_aceites = df_predicoes[df_predicoes["confianca_top1"] >= alpha].copy()
    revisao_humana = df_predicoes[df_predicoes["confianca_top1"] < alpha].copy()
    return auto_aceites, revisao_humana
