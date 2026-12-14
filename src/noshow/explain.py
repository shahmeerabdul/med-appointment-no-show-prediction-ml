"""SHAP explanations for individual predictions.

Owner: Zuhaib Akhtar (stub created by Shahmeer; to be implemented by Zuhaib)
"""

from __future__ import annotations


def explain(model, X_row) -> list[tuple[str, float]]:
    """Return (feature_name, shap_value) pairs for one row, most important first."""
    raise NotImplementedError
