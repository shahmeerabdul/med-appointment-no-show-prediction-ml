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
    """Remove invalid rows and map no_show 'Yes'/'No' to 1/0.

    Rules, applied in order (each prints how many rows it removed):

    1. Negative age.
    2. Appointment date before the scheduled date. Compared by *date*: an
       appointment booked at 18:38 for the same day (stored as 00:00) is valid.
    3. Duplicate bookings: rows identical in every column except
       ``appointment_id`` (same patient, same booking second, same day, same
       outcome). ``appointment_id`` is unique per row, so a plain
       ``drop_duplicates()`` would never find them.

    Finally ``no_show`` becomes 1 (did NOT attend) / 0 (attended).
    """
    df = df.copy()
    n_start = len(df)

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal df
        print(f"clean: removed {int(mask.sum()):>5} rows - {reason}")
        df = df[~mask]

    drop(df["age"] < 0, "negative age")
    drop(
        df["appointment_day"].dt.normalize() < df["scheduled_day"].dt.normalize(),
        "appointment date before scheduled date",
    )
    drop(
        df.drop(columns="appointment_id").duplicated(keep="first"),
        "duplicate booking (identical apart from appointment_id)",
    )

    if df["no_show"].dtype == object or pd.api.types.is_string_dtype(df["no_show"]):
        unexpected = set(df["no_show"].unique()) - {"Yes", "No"}
        if unexpected:
            raise ValueError(f"no_show has unexpected values: {sorted(unexpected)}")
        df["no_show"] = (df["no_show"] == "Yes").astype("int64")

    print(f"clean: {n_start} -> {len(df)} rows ({n_start - len(df)} removed)")
    return df.reset_index(drop=True)


def time_split(df: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: the latest `test_frac` of appointments become the test set."""
    raise NotImplementedError
