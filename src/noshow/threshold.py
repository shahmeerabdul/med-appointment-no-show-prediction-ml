"""Decision-threshold selection.

Owner: Muhammad Khuzaim
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from noshow.evaluate import no_show_proba

DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def threshold_curve(model, X, y, thresholds=None) -> pd.DataFrame:
    """Precision, recall, F1 and the share of appointments flagged, per threshold."""
    y = np.asarray(y)
    proba = no_show_proba(model, X)
    thresholds = DEFAULT_THRESHOLDS if thresholds is None else thresholds

    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "flagged_share": float(pred.mean()),
            }
        )
    return pd.DataFrame(rows)


def best_threshold(model, X, y, thresholds=None) -> float:
    """The threshold with the highest F1 for the no-show class."""
    curve = threshold_curve(model, X, y, thresholds)
    return float(curve.loc[curve["f1"].idxmax(), "threshold"])


def threshold_for_recall(model, X, y, target_recall: float = 0.6, thresholds=None) -> float:
    """The strictest threshold that still catches target_recall of the no-shows."""
    curve = threshold_curve(model, X, y, thresholds)
    reached = curve[curve["recall"] >= target_recall]
    if reached.empty:
        return float(curve["threshold"].min())
    return float(reached["threshold"].max())
