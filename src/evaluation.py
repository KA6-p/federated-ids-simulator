"""
evaluation.py
Metrics for the report. Attack (+1) is the positive class.
"""
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)


def compute_metrics(y_true, y_pred):
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", pos_label=1, zero_division=0)
    return {"Accuracy": accuracy_score(y_true, y_pred),
            "Precision": p, "Recall": r, "F1": f1}


def conf_matrix(y_true, y_pred):
    """Rows = true class, columns = predicted. Order: Benign (-1), Attack (+1)."""
    return confusion_matrix(y_true, y_pred, labels=[-1, 1])