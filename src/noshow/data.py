"""Loading, cleaning and splitting the Kaggle 'Medical Appointment No Shows' data.

Owner: Shahmeer Abdullah
"""

from __future__ import annotations

import pandas as pd

# Original Kaggle column names (typos included) -> snake_case names used everywhere else.
COLUMN_NAMES = {
    "PatientId": "patient_id",
    "AppointmentID": "appointment_id",
    "Gender": "gender",
    "ScheduledDay": "scheduled_day",
    "AppointmentDay": "appointment_day",
    "Age": "age",
    "Neighbourhood": "neighbourhood",
    "Scholarship": "scholarship",
    "Hipertension": "hypertension",
    "Diabetes": "diabetes",
    "Alcoholism": "alcoholism",
    "Handcap": "handicap",
    "SMS_received": "sms_received",
    "No-show": "no_show",
}


def _to_naive_datetime(s: pd.Series) -> pd.Series:
    """Parse ISO timestamps like '2016-04-29T18:38:08Z' and drop the UTC marker."""
    return pd.to_datetime(s, utc=True).dt.tz_localize(None)


def load_raw(path) -> pd.DataFrame:
    """Read the raw CSV, rename columns to snake_case and parse dates.

    - ``patient_id`` is kept as text: a few IDs in the CSV are written like
      ``9377952927E-5`` and long IDs lose digits if read as floats.
    - ``scheduled_day`` keeps its time of day; ``appointment_day`` is a date at 00:00.
    """
    df = pd.read_csv(path, dtype={"PatientId": str})
    missing = set(COLUMN_NAMES) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing expected columns: {sorted(missing)}")

    df = df.rename(columns=COLUMN_NAMES)[list(COLUMN_NAMES.values())]
    df["scheduled_day"] = _to_naive_datetime(df["scheduled_day"])
    df["appointment_day"] = _to_naive_datetime(df["appointment_day"]).dt.normalize()
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid rows and map no_show 'Yes'/'No' to 1/0."""
    raise NotImplementedError


def time_split(df: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: the latest `test_frac` of appointments become the test set."""
    raise NotImplementedError
