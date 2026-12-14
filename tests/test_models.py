"""Tests for noshow.models, noshow.evaluate and noshow.threshold.

Owner: Muhammad Khuzaim
"""

import numpy as np
import pandas as pd
import pytest

from noshow.baselines import MajorityBaseline
from noshow.evaluate import compare, evaluate
from noshow.models import build_pipeline, load, save, train, tune
from noshow.threshold import best_threshold, threshold_curve, threshold_for_recall


def toy_xy(n: int = 400):
    """A small imbalanced dataset where long lead times cause no-shows."""
    rng = np.random.default_rng(0)
    lead_days = rng.integers(0, 30, n)
    risk = 1 / (1 + np.exp(-(lead_days - 22) / 3))
    X = pd.DataFrame(
        {
            "lead_days": lead_days,
            "sms_received": rng.integers(0, 2, n),
            "age": rng.integers(5, 80, n),
        }
    )
    y = pd.Series((rng.random(n) < risk).astype(int), name="no_show")
    return X, y


@pytest.mark.parametrize("name", ["logreg", "rf"])
def test_predict_proba_is_one_valid_row_per_appointment(name):
    X, y = toy_xy()
    model = train(name, X, y)
    proba = model.predict_proba(X)

    assert proba.shape == (len(X), 2)
    assert ((proba >= 0) & (proba <= 1)).all()
    assert np.allclose(proba.sum(axis=1), 1.0)


@pytest.mark.parametrize("imbalance", ["class_weight", "smote", "none"])
def test_every_imbalance_option_trains(imbalance):
    X, y = toy_xy()
    model = build_pipeline("logreg", imbalance).fit(X, y)

    assert model.predict(X).shape == (len(X),)


def test_smote_is_a_pipeline_step_so_it_only_sees_training_folds():
    assert "smote" in build_pipeline("rf", imbalance="smote").named_steps
    assert "smote" not in build_pipeline("rf", imbalance="class_weight").named_steps


def test_build_pipeline_rejects_unknown_options():
    with pytest.raises(ValueError):
        build_pipeline("xgboost")
    with pytest.raises(ValueError):
        build_pipeline("rf", imbalance="undersample")


def test_saved_and_loaded_models_predict_the_same(tmp_path):
    X, y = toy_xy()
    model = train("rf", X, y)
    path = tmp_path / "models" / "rf.joblib"

    save(model, path)
    reloaded = load(path)

    assert path.exists()
    assert np.array_equal(model.predict(X), reloaded.predict(X))


def test_tuning_searches_the_grid_and_refits_the_best_model():
    X, y = toy_xy()
    search = tune("logreg", X, y, folds=3)

    assert "clf__C" in search.best_params_
    assert len(search.cv_results_["params"]) == 4
    assert search.best_estimator_.predict(X).shape == (len(X),)


class FixedProbaModel:
    """A stand-in model that returns probabilities decided by the test."""

    def __init__(self, proba):
        self.proba = np.asarray(proba, dtype=float)

    def predict_proba(self, X):
        return np.column_stack([1 - self.proba, self.proba])


def test_evaluate_returns_the_five_metrics_with_known_values():
    y = pd.Series([1, 1, 0, 0])
    X = pd.DataFrame(index=range(4))
    model = FixedProbaModel([0.9, 0.4, 0.6, 0.1])

    scores = evaluate(model, X, y, threshold=0.5)

    assert scores["accuracy"] == 0.5
    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5
    assert scores["f1"] == 0.5
    assert scores["roc_auc"] == 0.75
    assert scores["confusion_matrix"] == [[1, 1], [1, 1]]


def test_a_lower_threshold_flags_more_appointments():
    y = pd.Series([1, 1, 0, 0])
    X = pd.DataFrame(index=range(4))
    model = FixedProbaModel([0.9, 0.4, 0.6, 0.1])

    strict = evaluate(model, X, y, threshold=0.95)
    loose = evaluate(model, X, y, threshold=0.2)

    assert strict["recall"] == 0.0
    assert loose["recall"] == 1.0
    assert loose["false_positives"] > strict["false_positives"]


@pytest.mark.parametrize("name", ["logreg", "rf"])
def test_models_beat_the_majority_baseline_on_recall(name):
    X, y = toy_xy()
    model = train(name, X, y)
    baseline = MajorityBaseline().fit(X, y)

    assert evaluate(model, X, y)["recall"] > evaluate(baseline, X, y)["recall"]


def test_compare_scores_every_model_on_the_same_metrics():
    X, y = toy_xy()
    models = {"majority": MajorityBaseline().fit(X, y), "logreg": train("logreg", X, y)}

    table = compare(models, X, y)

    assert sorted(table.index) == ["logreg", "majority"]
    assert list(table.columns) == ["accuracy", "precision", "recall", "f1", "roc_auc"]
    assert table.loc["logreg", "f1"] > table.loc["majority", "f1"]


def test_threshold_curve_trades_recall_for_precision():
    X, y = toy_xy()
    model = train("logreg", X, y)

    curve = threshold_curve(model, X, y)

    assert list(curve.columns) == [
        "threshold",
        "precision",
        "recall",
        "f1",
        "flagged_share",
    ]
    assert curve["recall"].is_monotonic_decreasing
    assert curve["flagged_share"].is_monotonic_decreasing


def test_best_threshold_beats_the_default_on_training_f1():
    X, y = toy_xy()
    model = train("logreg", X, y)

    chosen = best_threshold(model, X, y)

    assert 0 < chosen < 1
    assert evaluate(model, X, y, chosen)["f1"] >= evaluate(model, X, y, 0.5)["f1"]


def test_threshold_for_recall_reaches_the_target():
    X, y = toy_xy()
    model = train("logreg", X, y)

    chosen = threshold_for_recall(model, X, y, target_recall=0.8)

    assert evaluate(model, X, y, chosen)["recall"] >= 0.8
