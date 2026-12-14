"""Simple baselines with a scikit-learn-style interface (fit / predict / predict_proba).

Owner: Shahmeer Abdullah

Both baselines take the same X as the real models (the output of
``build_features``) so ``evaluate()`` can score them the same way. They are
deterministic rules, so ``predict_proba`` returns hard 0/1 scores: predictions
agree with ``predict`` at any threshold between 0 and 1, and ROC-AUC reflects a
single operating point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

CLASSES = np.array([0, 1])


def _hard_proba(pred: np.ndarray) -> np.ndarray:
    """Turn 0/1 predictions into an (n, 2) array of [P(attend), P(no-show)]."""
    pred = pred.astype(float)
    return np.column_stack([1.0 - pred, pred])


class MajorityBaseline(ClassifierMixin, BaseEstimator):
    """Always predicts 0 ('will attend'), the majority class (~80%).

    Its accuracy (~80%) is the number every real model has to beat, and its
    recall for no-shows is 0: it never flags anyone.
    """

    def fit(self, X, y=None):
        self.classes_ = CLASSES
        if y is not None:
            self.no_show_rate_ = float(np.mean(y))  # for reference only
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype="int64")

    def predict_proba(self, X):
        return _hard_proba(self.predict(X))


class RuleBaseline(ClassifierMixin, BaseEstimator):
    """Predicts 1 (no-show) if lead_days > n_days and sms_received == 0.

    Parameters
    ----------
    n_days : int or None
        If None (default), ``fit`` picks the n_days that maximises F1 for the
        no-show class on the training data. If given, that value is used as is.

    Attributes after ``fit``
    ------------------------
    n_days_ : int
        The threshold in use.
    search_scores_ : pd.Series
        Training F1 for every candidate n_days (index), when n_days was searched.
    """

    required_columns = ("lead_days", "sms_received")

    def __init__(self, n_days: int | None = None):
        self.n_days = n_days

    def _columns(self, X) -> tuple[np.ndarray, np.ndarray]:
        missing = [c for c in self.required_columns if c not in getattr(X, "columns", [])]
        if missing:
            raise ValueError(
                f"RuleBaseline needs a DataFrame with columns {list(self.required_columns)}; "
                f"missing {missing}. Pass X from build_features()."
            )
        return X["lead_days"].to_numpy(), X["sms_received"].to_numpy()

    def fit(self, X, y):
        lead, sms = self._columns(X)
        y = np.asarray(y).astype(bool)
        self.classes_ = CLASSES

        if self.n_days is not None:
            self.n_days_ = int(self.n_days)
            return self

        # F1 only changes when n_days crosses an observed lead time, so the
        # observed values are the only candidates worth trying.
        candidates = np.unique(lead)
        no_sms = sms == 0
        scores = []
        for n in candidates:
            pred = no_sms & (lead > n)
            tp = np.sum(pred & y)
            fp = np.sum(pred & ~y)
            fn = np.sum(~pred & y)
            scores.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)

        self.search_scores_ = pd.Series(scores, index=candidates, name="train_f1")
        self.search_scores_.index.name = "n_days"
        self.n_days_ = int(self.search_scores_.idxmax())  # smallest n_days on ties
        return self

    def predict(self, X):
        lead, sms = self._columns(X)
        return ((lead > self.n_days_) & (sms == 0)).astype("int64")

    def predict_proba(self, X):
        return _hard_proba(self.predict(X))
