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


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn a cleaned DataFrame into model-ready (X, y), with y = 1 for no-show."""
    raise NotImplementedError
