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

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

NUMERIC_COLUMNS = [
    "age", "handicap", "lead_days", "scheduled_hour",
    "prior_appointments", "prior_no_shows", "prior_no_show_rate",
]
BINARY_COLUMNS = ["scholarship", "hypertension", "diabetes", "alcoholism", "sms_received"]

# All 81 neighbourhoods in the Kaggle data (sorted). Fixed so that every call to
# build_features produces the same columns.
NEIGHBOURHOODS = [
    'AEROPORTO', 'ANDORINHAS', 'ANTÔNIO HONÓRIO', 'ARIOVALDO FAVALESSA',
    'BARRO VERMELHO', 'BELA VISTA', 'BENTO FERREIRA', 'BOA VISTA', 'BONFIM',
    'CARATOÍRA', 'CENTRO', 'COMDUSA', 'CONQUISTA', 'CONSOLAÇÃO', 'CRUZAMENTO',
    'DA PENHA', 'DE LOURDES', 'DO CABRAL', 'DO MOSCOSO', 'DO QUADRO', 'ENSEADA DO SUÁ',
    'ESTRELINHA', 'FONTE GRANDE', 'FORTE SÃO JOÃO', 'FRADINHOS', 'GOIABEIRAS',
    'GRANDE VITÓRIA', 'GURIGICA', 'HORTO', 'ILHA DAS CAIEIRAS', 'ILHA DE SANTA MARIA',
    'ILHA DO BOI', 'ILHA DO FRADE', 'ILHA DO PRÍNCIPE', 'ILHAS OCEÂNICAS DE TRINDADE',
    'INHANGUETÁ', 'ITARARÉ', 'JABOUR', 'JARDIM CAMBURI', 'JARDIM DA PENHA',
    'JESUS DE NAZARETH', 'JOANA D´ARC', 'JUCUTUQUARA', 'MARIA ORTIZ', 'MARUÍPE',
    'MATA DA PRAIA', 'MONTE BELO', 'MORADA DE CAMBURI', 'MÁRIO CYPRESTE', 'NAZARETH',
    'NOVA PALESTINA', 'PARQUE INDUSTRIAL', 'PARQUE MOSCOSO', 'PIEDADE',
    'PONTAL DE CAMBURI', 'PRAIA DO CANTO', 'PRAIA DO SUÁ', 'REDENÇÃO', 'REPÚBLICA',
    'RESISTÊNCIA', 'ROMÃO', 'SANTA CECÍLIA', 'SANTA CLARA', 'SANTA HELENA',
    'SANTA LUÍZA', 'SANTA LÚCIA', 'SANTA MARTHA', 'SANTA TEREZA', 'SANTO ANDRÉ',
    'SANTO ANTÔNIO', 'SANTOS DUMONT', 'SANTOS REIS', 'SEGURANÇA DO LAR', 'SOLON BORGES',
    'SÃO BENEDITO', 'SÃO CRISTÓVÃO', 'SÃO JOSÉ', 'SÃO PEDRO', 'TABUAZEIRO',
    'UNIVERSITÁRIO', 'VILA RUBIM',
]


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
    out["scheduled_hour"] = out["scheduled_day"].dt.hour.astype("int64")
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


def _one_hot(values: pd.Series, categories: list[str], prefix: str) -> pd.DataFrame:
    """One 0/1 column per category, always in the same order.

    Using a fixed category list means train, test and single rows (dashboard)
    always get identical columns. A value not in the list gets all zeros.
    """
    known = values.where(values.isin(categories))  # unseen values -> missing
    cat = pd.Categorical(known, categories=categories)
    dummies = pd.get_dummies(cat, prefix=prefix, prefix_sep="_", dtype="int64")
    dummies.index = values.index
    return dummies


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn a cleaned DataFrame into model-ready (X, y), with y = 1 for no-show.

    ``df`` must come from ``clean()``. Every column of X is numeric (int or
    float), there are no missing values, and the column set and order are
    fixed (see ``feature_names()``). X and y keep ``df``'s index.

    Columns of X:

    - numeric: age, handicap (0-4), lead_days, scheduled_hour,
      prior_appointments, prior_no_shows, prior_no_show_rate
    - 0/1: is_female, scholarship, hypertension, diabetes, alcoholism, sms_received
    - one-hot: weekday_<Mon..Sun>, age_group_<group>, neighbourhood_<name>

    Neighbourhood is high-cardinality: 81 values, some with only 1-10
    appointments, so it adds 81 sparse columns (81 of the 106 columns of X). Tree models
    handle this fine; for logistic regression keep regularisation on. It is kept
    because location can proxy distance to the clinic and socio-economic status.

    The prior_* features look at the patient's earlier appointments *in df*,
    so call this on the full cleaned data and split afterwards
    (``make_train_test`` does that). Calling it on the test period alone would
    hide the patient's training-period history.
    """
    if not pd.api.types.is_integer_dtype(df["no_show"]):
        raise ValueError("no_show must be 0/1 integers: pass the output of clean()")

    f = add_prior_history(add_time_features(df))
    weekday_names = f["appointment_weekday"].map(dict(enumerate(WEEKDAYS)))

    X = pd.concat(
        [
            f[NUMERIC_COLUMNS],
            (f["gender"] == "F").astype("int64").rename("is_female"),
            f[BINARY_COLUMNS],
            _one_hot(weekday_names, WEEKDAYS, "weekday"),
            _one_hot(f["age_group"], AGE_GROUPS, "age_group"),
            _one_hot(f["neighbourhood"], NEIGHBOURHOODS, "neighbourhood"),
        ],
        axis=1,
    )
    y = f["no_show"].astype("int64").rename("no_show")
    return X, y


def feature_names() -> list[str]:
    """The exact columns of X, in order."""
    return (
        NUMERIC_COLUMNS
        + ["is_female"]
        + BINARY_COLUMNS
        + [f"weekday_{d}" for d in WEEKDAYS]
        + [f"age_group_{g}" for g in AGE_GROUPS]
        + [f"neighbourhood_{n}" for n in NEIGHBOURHOODS]
    )


def make_train_test(df: pd.DataFrame, test_frac: float = 0.2):
    """Build features on the full cleaned data, then split chronologically.

    Returns ``X_train, X_test, y_train, y_test``. Every test appointment is on a
    later date than every training appointment (same cut as ``time_split``).
    """
    _, test_df = time_split(df, test_frac)
    is_test = df["appointment_day"] >= test_df["appointment_day"].min()

    X, y = build_features(df)
    return X[~is_test], X[is_test], y[~is_test], y[is_test]
