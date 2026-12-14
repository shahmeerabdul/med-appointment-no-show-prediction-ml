"""Model training and persistence.

Owner: Muhammad Khuzaim (stub created by Shahmeer; to be implemented by Khuzaim)
"""

from __future__ import annotations


def train(name: str, X, y):
    """Fit and return a pipeline. `name` is "logreg" or "rf"."""
    raise NotImplementedError


def save(model, path) -> None:
    """Save a fitted model to `path` (joblib)."""
    raise NotImplementedError


def load(path):
    """Load a model saved with `save`."""
    raise NotImplementedError
