"""Model training and persistence.

Owner: Muhammad Khuzaim
"""

from __future__ import annotations

from pathlib import Path

import joblib
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
MODEL_NAMES = ("logreg", "rf")
IMBALANCE_OPTIONS = ("class_weight", "smote", "none")

BEST_SETTINGS = {
    "logreg": {"imbalance": "class_weight"},
    "rf": {"imbalance": "class_weight"},
}


def build_pipeline(name: str, imbalance: str = "class_weight", **params) -> Pipeline:
    """Scaling (logreg only), optional SMOTE, then the classifier."""
    if name not in MODEL_NAMES:
        raise ValueError(f"name must be one of {list(MODEL_NAMES)}, got {name!r}")
    if imbalance not in IMBALANCE_OPTIONS:
        raise ValueError(
            f"imbalance must be one of {list(IMBALANCE_OPTIONS)}, got {imbalance!r}"
        )

    class_weight = "balanced" if imbalance == "class_weight" else None
    steps = []

    if name == "logreg":
        steps.append(("scale", StandardScaler()))
        options = {
            "max_iter": 2000,
            "class_weight": class_weight,
            "random_state": RANDOM_STATE,
        }
        options.update(params)
        clf = LogisticRegression(**options)
    else:
        options = {
            "n_estimators": 300,
            "min_samples_leaf": 30,
            "class_weight": class_weight,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }
        options.update(params)
        clf = RandomForestClassifier(**options)

    if imbalance == "smote":
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))

    steps.append(("clf", clf))
    return Pipeline(steps)


def train(name: str, X, y) -> Pipeline:
    """Fit the model we settled on in 02_modelling. name is "logreg" or "rf"."""
    if name not in BEST_SETTINGS:
        raise ValueError(f"name must be one of {list(MODEL_NAMES)}, got {name!r}")
    return build_pipeline(name, **BEST_SETTINGS[name]).fit(X, y)


def save(model, path) -> None:
    """Save a fitted model to path (joblib)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)


def load(path):
    """Load a model saved with save."""
    return joblib.load(path)
