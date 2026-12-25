"""Tests for noshow.explain, noshow.demo and the Streamlit app.

Owner: Zuhaib Akhtar

Like the rest of the suite these use small hand-made data, never the Kaggle CSV.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from noshow.demo import make_demo_appointments
from noshow.explain import (
    describe,
    explain,
    explain_row,
    factor_table,
    global_importance,
    group_contributions,
    model_importance,
    plot_explanation,
    shap_values,
)
from noshow.features import build_features, feature_names, make_train_test
from noshow.models import train

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def toy_xy(n: int = 400):
    """Small imbalanced data where long lead times and no SMS cause no-shows."""
    rng = np.random.default_rng(1)
    lead_days = rng.integers(0, 40, n)
    sms = rng.integers(0, 2, n)
    X = pd.DataFrame({
        "lead_days": lead_days,
        "sms_received": sms,
        "age": rng.integers(5, 80, n),
        "neighbourhood_CENTRO": rng.integers(0, 2, n),
    })
    X["neighbourhood_BONFIM"] = 1 - X["neighbourhood_CENTRO"]
    risk = 1 / (1 + np.exp(-(lead_days - 20) / 4 + 0.8 * sms))
    y = pd.Series((rng.random(n) < risk).astype(int), name="no_show")
    return X, y


@pytest.fixture(scope="module")
def models():
    X, y = toy_xy()
    return X, {"logreg": train("logreg", X, y), "rf": train("rf", X, y)}


# ------------------------------------------------------------------ additivity


@pytest.mark.parametrize("name", ["logreg", "rf"])
def test_contributions_plus_base_equal_model_output(models, name):
    X, fitted = models
    model = fitted[name]
    for i in [0, 7, 123]:
        row = X.iloc[[i]]
        exp = explain_row(model, row)
        total = exp.base_value + sum(value for _, value in exp.contributions)

        if name == "logreg":  # log-odds
            expected = model.decision_function(row)[0]
        else:  # probability
            expected = model.predict_proba(row)[0, 1]
        assert total == pytest.approx(expected, abs=1e-6)
        assert exp.output_value == pytest.approx(expected, abs=1e-6)
        # Either way, .risk is the model's no-show probability.
        assert exp.risk == pytest.approx(model.predict_proba(row)[0, 1], abs=1e-6)


def test_logreg_base_value_is_the_mean_of_a_given_background(models):
    X, fitted = models
    model = fitted["logreg"]
    background = X.iloc[:50]
    exp = explain_row(model, X.iloc[[3]], background=background)

    assert exp.base_value == pytest.approx(model.decision_function(background).mean(), abs=1e-6)
    total = exp.base_value + sum(v for _, v in exp.contributions)
    assert total == pytest.approx(model.decision_function(X.iloc[[3]])[0], abs=1e-6)


# ------------------------------------------------------------------ explain()


@pytest.mark.parametrize("name", ["logreg", "rf"])
def test_explain_is_sorted_by_absolute_contribution(models, name):
    X, fitted = models
    result = explain(fitted[name], X.iloc[[5]])

    sizes = [abs(value) for _, value in result]
    assert sizes == sorted(sizes, reverse=True)
    assert sorted(f for f, _ in result) == sorted(X.columns)
    assert all(isinstance(f, str) and isinstance(v, float) for f, v in result)


def test_explain_accepts_a_series_and_reorders_columns(models):
    X, fitted = models
    model = fitted["rf"]
    from_frame = dict(explain(model, X.iloc[[2]]))
    from_series = dict(explain(model, X.iloc[2]))
    shuffled = dict(explain(model, X.iloc[[2]][X.columns[::-1]]))

    for f in X.columns:
        assert from_series[f] == pytest.approx(from_frame[f])
        assert shuffled[f] == pytest.approx(from_frame[f])


def test_explain_rejects_several_rows_and_missing_columns(models):
    X, fitted = models
    with pytest.raises(ValueError):
        explain(fitted["logreg"], X.iloc[:2])
    with pytest.raises(ValueError):
        explain(fitted["logreg"], X.iloc[[0]].drop(columns="lead_days"))


def test_lead_time_matters_most_on_toy_data(models):
    X, fitted = models
    importance = global_importance(shap_values(fitted["logreg"], X.iloc[:100]))
    assert importance.index[0] == "lead_days"


# ------------------------------------------------------------------ grouping and words


def test_group_contributions_adds_one_hot_columns():
    pairs = [("lead_days", 0.3), ("neighbourhood_A", -0.1), ("neighbourhood_B", 0.05)]
    grouped = dict(group_contributions(pairs))

    assert grouped["neighbourhood"] == pytest.approx(-0.05)
    assert sum(grouped.values()) == pytest.approx(sum(v for _, v in pairs))


def test_describe_in_plain_words():
    row = pd.Series({
        "lead_days": 30, "sms_received": 0, "prior_no_shows": 2, "prior_appointments": 4,
        "prior_no_show_rate": 0.5, "scheduled_hour": 9, "weekday_Mon": 0, "weekday_Fri": 1,
        "neighbourhood_JARDIM CAMBURI": 1,
    })
    assert describe("lead_days", row) == "Booked 30 days ahead"
    assert describe("sms_received", row) == "No SMS reminder"
    assert describe("prior_no_shows", row) == "Missed 2 earlier appointments"
    assert describe("prior_no_show_rate", row) == "Missed 50% of earlier appointments"
    assert describe("scheduled_hour", row) == "Booked at 09:00"
    assert describe("weekday", row) == "Appointment on a Friday"
    assert describe("neighbourhood", row) == "Clinic in Jardim Camburi"
    assert describe("lead_days", {"lead_days": 0}) == "Booked for the same day"
    assert describe("lead_days", {"lead_days": 1}) == "Booked 1 day ahead"


def test_factor_table_and_plot(models):
    import matplotlib

    matplotlib.use("Agg")
    X, fitted = models
    exp = explain_row(fitted["rf"], X.iloc[[0]])
    table = factor_table(exp, top_n=3)

    assert len(table) <= 3
    assert list(table.columns) == ["feature", "description", "contribution", "direction"]
    assert (table["contribution"].abs().diff().dropna() <= 1e-12).all()
    assert plot_explanation(table, exp.output) is not None


def test_model_importance_groups_one_hot_columns(models):
    X, fitted = models
    for model in fitted.values():
        importance = model_importance(model, list(X.columns))
        assert "neighbourhood" in importance.index
        assert "neighbourhood_CENTRO" not in importance.index


# ------------------------------------------------------------------ demo data + real features


def test_demo_data_runs_through_the_real_feature_pipeline():
    df = make_demo_appointments(n=800, seed=3)
    X, y = build_features(df)

    assert list(X.columns) == feature_names()
    assert X.notna().all().all()
    assert set(y.unique()) == {0, 1}
    X_train, X_test, _, _ = make_train_test(df)
    assert len(X_train) > 0 and len(X_test) > 0


def test_explain_on_full_feature_set():
    df = make_demo_appointments(n=1500, seed=4)
    X_train, X_test, y_train, _ = make_train_test(df)
    model = train("logreg", X_train, y_train)
    exp = explain_row(model, X_test.iloc[[0]])

    assert len(exp.contributions) == len(feature_names())
    assert exp.risk == pytest.approx(model.predict_proba(X_test.iloc[[0]])[0, 1], abs=1e-6)
    words = factor_table(exp, top_n=5)["description"].tolist()
    assert all(isinstance(w, str) and w for w in words)


# ------------------------------------------------------------------ app smoke tests


def _run_app(monkeypatch, **env):
    from streamlit.testing.v1 import AppTest

    for key, value in env.items():
        monkeypatch.setenv(key, str(value))
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    return at


def test_app_renders_ranked_table_in_demo_mode(monkeypatch):
    at = _run_app(monkeypatch, NOSHOW_DEMO="1")

    assert not at.exception, [e.value for e in at.exception]
    assert len(at.dataframe) >= 1
    table = at.dataframe[0].value
    assert len(table) > 0
    assert table["Risk score"].is_monotonic_decreasing


def test_app_says_clearly_when_the_model_file_is_missing(monkeypatch, tmp_path):
    at = _run_app(
        monkeypatch,
        NOSHOW_MODELS_DIR=tmp_path,            # empty: no .joblib files
        NOSHOW_DATA_PATH=tmp_path / "none.csv",
    )

    assert not at.exception, [e.value for e in at.exception]
    warnings = " ".join(w.value for w in at.warning)
    assert "Model file" in warnings and "not found" in warnings
    assert len(at.dataframe) >= 1  # still usable, on demo data


def test_app_shows_empty_interface_when_model_not_selected(monkeypatch):
    at = _run_app(monkeypatch, NOSHOW_DEMO="1")

    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.radio[0].options == [
        "Random Forest",
        "Logistic Regression",
        "Not selected",
    ]
    at.sidebar.radio[0].set_value("Not selected").run()

    assert not at.exception, [e.value for e in at.exception]
    assert len(at.dataframe) == 0
    assert len(at.metric) == 0
    assert len(at.tabs) == 0
    assert len(at.warning) == 0
    assert any("No model selected" in i.value for i in at.info)
