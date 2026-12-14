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
    """Chronological split: the latest `test_frac` of appointments become the test set.

    The cut is made between two appointment *dates*, never inside one, so every
    test appointment is strictly later than every training appointment. With
    only ~27 distinct dates the test share is therefore approximately
    ``test_frac``: the date boundary closest to it is chosen.
    """
    if not 0 < test_frac < 1:
        raise ValueError(f"test_frac must be between 0 and 1, got {test_frac}")

    df = df.sort_values(["appointment_day", "scheduled_day"], kind="stable")
    counts = df["appointment_day"].value_counts().sort_index()
    if len(counts) < 2:
        raise ValueError("need at least two distinct appointment dates to split by time")

    # Test share if the test set started at each date (the first date is excluded,
    # so the training set is never empty).
    test_share = counts[::-1].cumsum()[::-1] / len(df)
    cutoff = (test_share.iloc[1:] - test_frac).abs().idxmin()

    is_test = df["appointment_day"] >= cutoff
    return df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
