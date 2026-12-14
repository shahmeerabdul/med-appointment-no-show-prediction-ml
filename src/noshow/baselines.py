"""Simple baselines with a scikit-learn-style interface (fit / predict / predict_proba).

Owner: Shahmeer Abdullah
"""

from __future__ import annotations


class MajorityBaseline:
    """Always predicts 0 ('will attend')."""

    def fit(self, X, y=None):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError


class RuleBaseline:
    """Predicts 1 (no-show) if lead_days > n_days and sms_received == 0."""

    def __init__(self, n_days: int | None = None):
        self.n_days = n_days

    def fit(self, X, y):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError

    def predict_proba(self, X):
        raise NotImplementedError
