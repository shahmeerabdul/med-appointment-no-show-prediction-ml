"""Synthetic appointments for running the dashboard without the Kaggle CSV.

Owner: Zuhaib Akhtar

``make_demo_appointments`` returns a DataFrame shaped exactly like the output
of ``noshow.data.clean`` (same columns, same dtypes, ``no_show`` already 0/1),
so the real ``build_features`` / ``make_train_test`` / ``train`` pipeline runs
on it unchanged. The dashboard falls back to it when the dataset or a saved
model is missing, and the app's smoke test uses it so it never needs the CSV.

The numbers are made up. The no-show probability is a hand-written logistic
function of lead time, SMS, age, welfare enrolment and a hidden per-patient
tendency, chosen only so that the demo model has something to learn and its
explanations look sensible. Nothing here should be quoted as a result.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from noshow.features import NEIGHBOURHOODS

DEMO_START = "2016-04-29"
DEMO_END = "2016-06-08"


def make_demo_appointments(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """``n`` fake appointments between 29 Apr and 8 Jun 2016, like ``clean()`` output."""
    rng = np.random.default_rng(seed)

    # --- patients: some book several times, so prior_* history is not all zero
    n_patients = max(1, int(n * 0.6))
    hood_weights = rng.dirichlet(np.full(len(NEIGHBOURHOODS), 0.6))
    p_age = rng.integers(0, 96, n_patients)
    patients = pd.DataFrame({
        "patient_id": [f"DEMO{i:06d}" for i in range(n_patients)],
        "gender": np.where(rng.random(n_patients) < 0.65, "F", "M"),
        "age": p_age,
        "neighbourhood": rng.choice(NEIGHBOURHOODS, size=n_patients, p=hood_weights),
        "scholarship": (rng.random(n_patients) < 0.10).astype("int64"),
        "hypertension": (rng.random(n_patients) < np.clip(p_age / 160, 0, 0.6)).astype("int64"),
        "diabetes": (rng.random(n_patients) < np.clip(p_age / 450, 0, 0.2)).astype("int64"),
        "alcoholism": (rng.random(n_patients) < 0.03).astype("int64"),
        "handicap": rng.choice([0, 1, 2], size=n_patients, p=[0.97, 0.025, 0.005]).astype("int64"),
        "tendency": rng.normal(0.0, 0.8, n_patients),  # hidden, never shown to the model
    })

    # --- appointments
    who = rng.integers(0, n_patients, n)
    df = patients.iloc[who].reset_index(drop=True)

    days = pd.bdate_range(DEMO_START, DEMO_END).values  # weekdays only
    appointment_day = pd.to_datetime(days[rng.integers(0, len(days), n)])
    same_day = rng.random(n) < 0.35
    lead = np.where(same_day, 0, np.minimum(np.round(rng.exponential(12, n)) + 1, 120)).astype("int64")
    booked_at = pd.to_timedelta(rng.integers(7, 18, n), unit="h") + pd.to_timedelta(
        rng.integers(0, 60, n), unit="min"
    )
    scheduled_day = appointment_day - pd.to_timedelta(lead, unit="D") + booked_at
    sms = ((lead >= 3) & (rng.random(n) < 0.55)).astype("int64")

    age = df["age"].to_numpy()
    logit = (
        -2.6
        + 0.045 * np.minimum(lead, 45)
        - 0.35 * sms
        + 0.50 * ((age >= 13) & (age < 18))
        + 0.25 * ((age >= 18) & (age < 35))
        - 0.35 * (age >= 60)
        + 0.25 * df["scholarship"].to_numpy()
        + 0.30 * df["alcoholism"].to_numpy()
        + df["tendency"].to_numpy()
    )
    no_show = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype("int64")

    out = pd.DataFrame({
        "patient_id": df["patient_id"],
        "appointment_id": np.arange(5_600_000, 5_600_000 + n, dtype="int64"),
        "gender": df["gender"],
        "scheduled_day": scheduled_day,
        "appointment_day": appointment_day,
        "age": df["age"].astype("int64"),
        "neighbourhood": df["neighbourhood"],
        "scholarship": df["scholarship"],
        "hypertension": df["hypertension"],
        "diabetes": df["diabetes"],
        "alcoholism": df["alcoholism"],
        "handicap": df["handicap"],
        "sms_received": sms,
        "no_show": no_show,
    })
    out = out.sort_values(["appointment_day", "scheduled_day"], kind="stable")
    return out.reset_index(drop=True)
