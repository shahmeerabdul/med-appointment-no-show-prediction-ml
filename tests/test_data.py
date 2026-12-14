"""Tests for data loading, cleaning, features, splitting and baselines.

Owner: Shahmeer Abdullah
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from noshow.baselines import MajorityBaseline, RuleBaseline
from noshow.data import clean, load_raw, time_split
from noshow.features import (
    add_prior_history,
    add_time_features,
    build_features,
    feature_names,
    make_train_test,
)

RAW_CSV = """\
PatientId,AppointmentID,Gender,ScheduledDay,AppointmentDay,Age,Neighbourhood,Scholarship,Hipertension,Diabetes,Alcoholism,Handcap,SMS_received,No-show
29872499824296,5642903,F,2016-04-29T18:38:08Z,2016-04-29T00:00:00Z,62,JARDIM DA PENHA,0,1,0,0,0,0,No
9377952927E-5,5642503,M,2016-04-27T16:08:27Z,2016-05-02T00:00:00Z,56,MATA DA PRAIA,0,0,0,0,0,1,Yes
"""


def test_agreed_interface_exists():
    """The functions teammates depend on exist with the agreed parameter names."""
    from noshow import baselines, data, evaluate, explain, features, models

    assert list(inspect.signature(data.load_raw).parameters) == ["path"]
    assert list(inspect.signature(data.clean).parameters) == ["df"]
    assert list(inspect.signature(features.build_features).parameters) == ["df"]
    assert list(inspect.signature(data.time_split).parameters) == ["df", "test_frac"]
    assert features.time_split is data.time_split
    assert list(inspect.signature(models.train).parameters) == ["name", "X", "y"]
    assert callable(models.save) and callable(models.load)
    assert list(inspect.signature(evaluate.evaluate).parameters) == [
        "model", "X_test", "y_test", "threshold",
    ]
    assert list(inspect.signature(explain.explain).parameters) == ["model", "X_row"]
    for cls in (baselines.MajorityBaseline, baselines.RuleBaseline):
        for method in ("fit", "predict", "predict_proba"):
            assert hasattr(cls, method)


# ---------------------------------------------------------------- load_raw


def test_load_raw_renames_columns_and_parses_dates(tmp_path):
    csv = tmp_path / "raw.csv"
    csv.write_text(RAW_CSV)
    df = load_raw(csv)

    assert list(df.columns) == [
        "patient_id", "appointment_id", "gender", "scheduled_day", "appointment_day",
        "age", "neighbourhood", "scholarship", "hypertension", "diabetes",
        "alcoholism", "handicap", "sms_received", "no_show",
    ]
    assert pd.api.types.is_datetime64_any_dtype(df["scheduled_day"])
    assert pd.api.types.is_datetime64_any_dtype(df["appointment_day"])
    # Scheduled time of day is kept; appointment is a plain date.
    assert df.loc[0, "scheduled_day"] == pd.Timestamp("2016-04-29 18:38:08")
    assert df.loc[1, "appointment_day"] == pd.Timestamp("2016-05-02")
    # Patient IDs are kept exactly as written, including the odd E-5 one.
    assert df["patient_id"].tolist() == ["29872499824296", "9377952927E-5"]


# ---------------------------------------------------------------- clean


def _toy_raw() -> pd.DataFrame:
    """Small frame shaped like load_raw() output, with one row per cleaning rule."""
    return pd.DataFrame({
        "patient_id": ["A", "B", "C", "D", "D"],
        "appointment_id": [1, 2, 3, 4, 5],
        "gender": ["F", "M", "F", "M", "M"],
        "scheduled_day": pd.to_datetime([
            "2016-05-01 09:00",  # A: valid
            "2016-05-01 09:00",  # B: negative age
            "2016-05-03 10:00",  # C: appointment before scheduled date
            "2016-05-04 18:38",  # D: same-day booking, valid
            "2016-05-04 18:38",  # D again: duplicate booking of the row above
        ]),
        "appointment_day": pd.to_datetime([
            "2016-05-05", "2016-05-05", "2016-05-02", "2016-05-04", "2016-05-04",
        ]),
        "age": [30, -1, 40, 50, 50],
        "neighbourhood": ["X"] * 5,
        "scholarship": [0] * 5,
        "hypertension": [0] * 5,
        "diabetes": [0] * 5,
        "alcoholism": [0] * 5,
        "handicap": [0] * 5,
        "sms_received": [0] * 5,
        "no_show": ["No", "Yes", "No", "Yes", "Yes"],
    })


def test_clean_removes_invalid_rows(capsys):
    out = clean(_toy_raw())

    assert (out["age"] >= 0).all()
    assert (out["appointment_day"] >= out["scheduled_day"].dt.normalize()).all()
    assert out["appointment_id"].tolist() == [1, 4]  # same-day booking (4) is kept
    printed = capsys.readouterr().out
    assert "removed     1 rows - negative age" in printed
    assert "removed     1 rows - appointment date before scheduled date" in printed
    assert "removed     1 rows - duplicate booking" in printed


def test_clean_maps_no_show_to_binary():
    out = clean(_toy_raw())
    assert out["no_show"].tolist() == [0, 1]
    assert out["no_show"].dtype == "int64"


def test_clean_rejects_unexpected_labels():
    df = _toy_raw()
    df.loc[0, "no_show"] = "Maybe"
    with pytest.raises(ValueError, match="unexpected"):
        clean(df)


# ---------------------------------------------------------------- time_split


def _toy_days(n_days: int = 10, per_day: int = 10) -> pd.DataFrame:
    """`per_day` appointments on each of `n_days` dates, deliberately shuffled."""
    days = pd.date_range("2016-05-01", periods=n_days, freq="D").repeat(per_day)
    df = pd.DataFrame({
        "appointment_id": range(len(days)),
        "scheduled_day": days - pd.Timedelta(days=3),
        "appointment_day": days,
    })
    return df.sample(frac=1, random_state=0)


def test_time_split_test_is_strictly_after_train():
    train, test = time_split(_toy_days(), test_frac=0.2)

    assert train["appointment_day"].max() < test["appointment_day"].min()
    assert len(train) + len(test) == 100
    assert set(train["appointment_id"]).isdisjoint(test["appointment_id"])
    assert len(test) == 20  # last 2 of 10 equal-sized days


def test_time_split_never_splits_a_day():
    # 3 days of very different sizes: no cut can give exactly 20%,
    # but a day must still land entirely in train or in test.
    df = _toy_days(n_days=3, per_day=1)
    df = pd.concat([df] + [df[df["appointment_day"] == df["appointment_day"].max()]] * 3)
    train, test = time_split(df, test_frac=0.2)

    assert train["appointment_day"].max() < test["appointment_day"].min()
    assert len(train) > 0 and len(test) > 0


def test_time_split_rejects_bad_fraction():
    with pytest.raises(ValueError):
        time_split(_toy_days(), test_frac=1.5)


# ---------------------------------------------------------------- features


def _toy_clean(rows) -> pd.DataFrame:
    """Cleaned-style frame from (patient_id, scheduled_day, appointment_day, no_show) rows."""
    df = pd.DataFrame(rows, columns=["patient_id", "scheduled_day", "appointment_day", "no_show"])
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"])
    df["appointment_day"] = pd.to_datetime(df["appointment_day"])
    n = len(df)
    df["appointment_id"] = range(n)
    df["gender"] = "F"
    df["age"] = 30
    df["neighbourhood"] = "CENTRO"
    for col in ["scholarship", "hypertension", "diabetes", "alcoholism", "handicap", "sms_received"]:
        df[col] = 0
    return df


def test_time_features():
    df = _toy_clean([
        ("A", "2016-05-02 18:38", "2016-05-02", 0),  # booked for the same day
        ("A", "2016-05-01 23:59", "2016-05-02", 0),  # one minute before midnight
        ("A", "2016-04-29 07:00", "2016-05-07", 1),  # Saturday
    ])
    df["age"] = [0, 17, 60]
    out = add_time_features(df)

    assert out["lead_days"].tolist() == [0, 1, 8]
    assert out["appointment_weekday"].tolist() == [0, 0, 5]  # Mon, Mon, Sat
    assert out["scheduled_hour"].tolist() == [18, 23, 7]
    assert out["age_group"].astype(str).tolist() == ["0-12", "13-17", "60+"]


# Patient P: 2 appointments on 1 May, 2 on 3 May, 1 on 5 May. Patient Q: 1 on 3 May.
# Rows are deliberately out of date order.
HISTORY_ROWS = [
    ("P", "2016-04-20", "2016-05-05", 0),  # 0: P, 5 May
    ("P", "2016-04-20", "2016-05-01", 1),  # 1: P, 1 May, no-show
    ("Q", "2016-04-20", "2016-05-03", 1),  # 2: Q, 3 May, other patient
    ("P", "2016-04-20", "2016-05-03", 1),  # 3: P, 3 May, no-show
    ("P", "2016-04-20", "2016-05-01", 0),  # 4: P, 1 May, attended
    ("P", "2016-04-20", "2016-05-03", 1),  # 5: P, 3 May, no-show (same day as row 3)
]


def test_prior_history_counts_only_strictly_earlier_dates():
    out = add_prior_history(_toy_clean(HISTORY_ROWS))

    # Row:                          0     1    2    3    4    5
    assert out["prior_appointments"].tolist() == [4, 0, 0, 2, 0, 2]
    assert out["prior_no_shows"].tolist() == [3, 0, 0, 1, 0, 1]
    assert out["prior_no_show_rate"].tolist() == [0.75, 0.0, 0.0, 0.5, 0.0, 0.5]
    # Rows 3 and 5 share a day: neither sees the other's no-show, nor its own.
    # Row 2 (patient Q) does not see patient P's history.


def test_prior_history_ignores_same_day_and_future_outcomes():
    """Flipping the outcomes of 3 May and later must not change the 3 May features."""
    base = add_prior_history(_toy_clean(HISTORY_ROWS))

    flipped_rows = [
        (p, s, a, 1 - y) if a >= "2016-05-03" else (p, s, a, y) for p, s, a, y in HISTORY_ROWS
    ]
    flipped = add_prior_history(_toy_clean(flipped_rows))

    cols = ["prior_appointments", "prior_no_shows", "prior_no_show_rate"]
    on_or_before_3_may = [1, 2, 3, 4, 5]
    pd.testing.assert_frame_equal(
        base.loc[on_or_before_3_may, cols], flipped.loc[on_or_before_3_may, cols]
    )


def test_build_features_is_model_ready():
    df = _toy_clean(HISTORY_ROWS)
    df.loc[0, "gender"] = "M"
    df.loc[1, "neighbourhood"] = "NOT A REAL PLACE"  # unseen value -> all zeros
    X, y = build_features(df)

    assert list(X.columns) == feature_names()
    assert set(X.dtypes.astype(str)) <= {"int64", "float64"}
    assert not X.isna().any().any()
    assert X.index.equals(df.index) and y.index.equals(df.index)
    assert y.tolist() == [0, 1, 1, 1, 0, 1]
    # No target, ID or raw date columns in X (that would leak or not generalise).
    for col in ["no_show", "patient_id", "appointment_id", "scheduled_day", "appointment_day"]:
        assert col not in X.columns
    # One-hot groups: exactly one 1 per row (except the unseen neighbourhood).
    assert (X.filter(like="weekday_").sum(axis=1) == 1).all()
    assert (X.filter(like="age_group_").sum(axis=1) == 1).all()
    assert X.filter(like="neighbourhood_").sum(axis=1).tolist() == [1, 0, 1, 1, 1, 1]
    assert X["is_female"].tolist() == [0, 1, 1, 1, 1, 1]


def test_build_features_same_columns_for_any_subset():
    df = _toy_clean(HISTORY_ROWS)
    X_all, _ = build_features(df)
    X_one, _ = build_features(df.iloc[[2]])
    assert list(X_all.columns) == list(X_one.columns)


def test_build_features_requires_cleaned_labels():
    df = _toy_clean(HISTORY_ROWS)
    df["no_show"] = df["no_show"].map({0: "No", 1: "Yes"})
    with pytest.raises(ValueError, match="clean"):
        build_features(df)


def test_make_train_test_splits_by_date_and_keeps_history():
    rows = [(p, "2016-04-20", day, y) for day in pd.date_range("2016-05-02", periods=10).astype(str)
            for p, y in [("P", 1), ("Q", 0)]]
    df = _toy_clean(rows)
    X_train, X_test, y_train, y_test = make_train_test(df, test_frac=0.2)

    assert len(X_train) == len(y_train) == 16 and len(X_test) == len(y_test) == 4
    train_days = df.loc[X_train.index, "appointment_day"]
    test_days = df.loc[X_test.index, "appointment_day"]
    assert train_days.max() < test_days.min()
    # Test rows still see the training-period history (8 earlier days for patient P).
    first_test_p = X_test[df.loc[X_test.index, "patient_id"] == "P"].iloc[0]
    assert first_test_p["prior_appointments"] == 8 and first_test_p["prior_no_shows"] == 8


# ---------------------------------------------------------------- baselines


def _toy_rule_data():
    """No-shows happen exactly when lead_days > 5 and no SMS was sent."""
    lead = list(range(11)) * 2                 # 0..10, twice
    sms = [0] * 11 + [1] * 11                  # first half no SMS, second half SMS
    y = [int(d > 5 and s == 0) for d, s in zip(lead, sms)]
    return pd.DataFrame({"lead_days": lead, "sms_received": sms, "age": 30}), pd.Series(y)


def test_majority_baseline_always_predicts_attend():
    X, y = _toy_rule_data()
    model = MajorityBaseline().fit(X, y)

    assert (model.predict(X) == 0).all()
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2) and (proba[:, 1] == 0).all()
    assert list(model.classes_) == [0, 1]


def test_rule_baseline_picks_sensible_n_days():
    X, y = _toy_rule_data()
    model = RuleBaseline().fit(X, y)

    assert model.n_days_ == 5
    assert model.search_scores_.max() == 1.0
    assert (model.predict(X) == y).all()
    assert model.n_days is None  # constructor parameter is not overwritten


def test_rule_baseline_follows_the_rule():
    X = pd.DataFrame({"lead_days": [10, 10, 3, 0], "sms_received": [0, 1, 0, 0]})
    model = RuleBaseline(n_days=2).fit(X, [1, 0, 1, 0])

    assert model.n_days_ == 2  # fixed value is used, no search
    assert model.predict(X).tolist() == [1, 0, 1, 0]
    proba = model.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1) and proba[:, 1].tolist() == [1, 0, 1, 0]


def test_rule_baseline_needs_its_columns():
    with pytest.raises(ValueError, match="lead_days"):
        RuleBaseline().fit(pd.DataFrame({"age": [1, 2]}), [0, 1])


def test_baselines_work_with_sklearn_tools():
    from sklearn.base import clone
    from sklearn.metrics import f1_score

    X, y = _toy_rule_data()
    model = clone(RuleBaseline(n_days=3))
    assert model.get_params() == {"n_days": 3}
    assert f1_score(y, model.fit(X, y).predict(X)) > 0
