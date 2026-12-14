"""Tests for noshow.models.

Owner: Muhammad Khuzaim
"""

import numpy as np
import pandas as pd
import pytest

from noshow.models import build_pipeline, load, save, train, tune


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
