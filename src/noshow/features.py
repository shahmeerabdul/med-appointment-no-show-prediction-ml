"""Feature engineering for no-show prediction.

Owner: Shahmeer Abdullah
"""

from __future__ import annotations

import pandas as pd

# time_split lives in data.py; re-exported here so both import paths work.
from noshow.data import time_split  # noqa: F401


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn a cleaned DataFrame into model-ready (X, y), with y = 1 for no-show."""
    raise NotImplementedError
