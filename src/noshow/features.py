"""Feature engineering for no-show prediction.

Owner: Shahmeer Abdullah
"""

from __future__ import annotations

import pandas as pd

# time_split lives in data.py; re-exported here so both import paths work.
from noshow.data import time_split  # noqa: F401

# Age groups are half-open intervals: [0, 13), [13, 18), [18, 35), [35, 60), [60, inf).
AGE_BINS = [0, 13, 18, 35, 60, float("inf")]
AGE_GROUPS = ["0-12", "13-17", "18-34", "35-59", "60+"]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lead_days, appointment_weekday, scheduled_hour and age_group.

    - ``lead_days``: whole days between the booking date and the appointment date
      (0 = booked for the same day). The booking *time* is ignored, because the
      appointment has no time.
    - ``appointment_weekday``: 0 = Monday ... 6 = Sunday.
    - ``scheduled_hour``: hour of day the booking was made (0-23).
    - ``age_group``: one of ``AGE_GROUPS``.
    """
    out = df.copy()
    out["lead_days"] = (
        out["appointment_day"].dt.normalize() - out["scheduled_day"].dt.normalize()
    ).dt.days
    out["appointment_weekday"] = out["appointment_day"].dt.day_of_week
    out["scheduled_hour"] = out["scheduled_day"].dt.hour
    out["age_group"] = pd.cut(out["age"], bins=AGE_BINS, labels=AGE_GROUPS, right=False)
    return out


def add_prior_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add prior_appointments, prior_no_shows and prior_no_show_rate per patient.

    Only the patient's appointments on dates **strictly earlier** than the
    current appointment date are counted. The row's own outcome, the patient's
    other appointments on the same day, and all later appointments are
    excluded, so no current or future outcome leaks into the features.
    (Assumption: the prediction is made before the appointment day, when every
    earlier day's attendance is already known.)

    ``prior_no_show_rate`` is 0 when there is no history; models can tell
    "no history" apart from "always attended" via ``prior_appointments == 0``.
    """
    out = df.copy()
    keys = ["patient_id", "appointment_day"]

    # One row per (patient, date): how many appointments, how many no-shows.
    per_day = (
        out.groupby(keys, sort=True)["no_show"]
        .agg(n_appts="size", n_no_shows="sum")
        .reset_index()
    )
    # Running totals in date order, minus the current date's own numbers
    # = totals over strictly earlier dates.
    by_patient = per_day.groupby("patient_id", sort=False)
    per_day["prior_appointments"] = by_patient["n_appts"].cumsum() - per_day["n_appts"]
    per_day["prior_no_shows"] = by_patient["n_no_shows"].cumsum() - per_day["n_no_shows"]

    # Look the values up for every original row (keeps the original index and order).
    lookup = per_day.set_index(keys)[["prior_appointments", "prior_no_shows"]]
    prior = lookup.reindex(pd.MultiIndex.from_frame(out[keys]))
    out["prior_appointments"] = prior["prior_appointments"].to_numpy().astype("int64")
    out["prior_no_shows"] = prior["prior_no_shows"].to_numpy().astype("int64")

    has_history = out["prior_appointments"] > 0
    out["prior_no_show_rate"] = 0.0
    out.loc[has_history, "prior_no_show_rate"] = (
        out.loc[has_history, "prior_no_shows"] / out.loc[has_history, "prior_appointments"]
    )
    return out


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn a cleaned DataFrame into model-ready (X, y), with y = 1 for no-show."""
    raise NotImplementedError
