"""Tests for data loading, cleaning, features, splitting and baselines.

Owner: Shahmeer Abdullah
"""

import inspect

import pandas as pd

from noshow.data import load_raw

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
