"""Model evaluation.

Owner: Muhammad Khuzaim
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def no_show_proba(model, X) -> np.ndarray:
    """The predicted probability of a no-show for every row."""
    return model.predict_proba(X)[:, 1]


def evaluate(model, X_test, y_test, threshold: float = 0.5) -> dict:
    """Score a model at one decision threshold, from the no-show side."""
    y_test = np.asarray(y_test)
    proba = no_show_proba(model, X_test)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_test)) == 2

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)) if both_classes else float("nan"),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def compare(models: dict, X_test, y_test, threshold: float = 0.5) -> pd.DataFrame:
    """One row of metrics per model, best F1 first."""
    scores = {
        name: evaluate(model, X_test, y_test, threshold) for name, model in models.items()
    }
    table = pd.DataFrame(scores).T[METRICS].astype(float)
    return table.sort_values("f1", ascending=False)
