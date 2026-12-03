import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix


def avaliar_desempenho(y_true: list, y_pred: list, labels: list[str]) -> dict:
    """Gera relatório de Precision, Recall, F1-Score e matriz de confusão."""
    relatorio = classification_report(y_true, y_pred, target_names=labels, output_dict=True, zero_division=0)
    matriz = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    return {
        "report_df": pd.DataFrame(relatorio).transpose(),
        "confusion_matrix": matriz
    }
