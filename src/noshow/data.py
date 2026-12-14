"""Loading, cleaning and splitting the Kaggle 'Medical Appointment No Shows' data.

Owner: Shahmeer Abdullah
"""

from __future__ import annotations

import pandas as pd


def load_raw(path) -> pd.DataFrame:
    """Read the raw CSV, rename columns to snake_case and parse dates."""
    raise NotImplementedError


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove invalid rows and map no_show 'Yes'/'No' to 1/0."""
    raise NotImplementedError


def time_split(df: pd.DataFrame, test_frac: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: the latest `test_frac` of appointments become the test set."""
    raise NotImplementedError
