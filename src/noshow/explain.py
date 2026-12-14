"""SHAP explanations for individual predictions and for the model as a whole.

Owner: Zuhaib Akhtar

Local (one appointment)
    explain(model, X_row)          the agreed interface: every (feature, contribution)
                                   pair for one row, largest absolute contribution first
    explain_row(model, X_row)      the same, plus the base value, the model output and
                                   the row itself (what the dashboard and tests use)
    factor_table(explanation)      the top factors in plain words ("Booked 30 days ahead")

Global (many appointments)
    shap_values(model, X)          SHAP matrix for many rows
    global_importance(result)      mean |SHAP| per feature (or per one-hot group)
    model_importance(model)        the model's own importance (RF impurity, LR |coef|)
    plot_importance / plot_summary / plot_explanation   matplotlib figures

How it works
------------
Models from ``noshow.models`` are imblearn pipelines: an optional
``StandardScaler`` (logistic regression only), an optional ``SMOTE`` step and
the classifier. SMOTE only acts while fitting, so to explain a prediction the
row is passed through the remaining transformers and the classifier is
explained on the transformed values:

- Logistic regression -> ``shap.LinearExplainer``. Contributions are on the
  **log-odds** scale and add up to ``decision_function``. The background is
  the training mean, which after ``StandardScaler`` is the zero vector, so no
  training data is needed at prediction time.
- Random forest (or any sklearn tree model) -> ``shap.TreeExplainer`` with the
  path-dependent algorithm, which uses the trees' own record of the training
  data. For forests the contributions are in **probability** units and add up
  to ``predict_proba(...)[:, 1]``.

In both cases ``base_value + sum(contributions) == model output`` for the row,
which ``tests/test_explain.py`` checks.

The features keep their original names and values (``lead_days``, not its
standardised value), so explanations read in the units staff know.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass

import numpy as np
import pandas as pd

# One-hot prefixes produced by noshow.features.build_features, and the name of
# the original variable they encode. SHAP values add up, so a group's
# contribution is the sum over its columns.
ONE_HOT_GROUPS = {
    "weekday_": "weekday",
    "age_group_": "age_group",
    "neighbourhood_": "neighbourhood",
}
GROUP_PREFIX = {group: prefix for prefix, group in ONE_HOT_GROUPS.items()}

WEEKDAY_NAMES = {
    "Mon": "Monday", "Tue": "Tuesday", "Wed": "Wednesday", "Thu": "Thursday",
    "Fri": "Friday", "Sat": "Saturday", "Sun": "Sunday",
}

OUTPUT_UNITS = {
    "probability": "change in risk score (percentage points)",
    "log-odds": "change in log-odds of a no-show",
    "raw": "change in model output",
}

RAISES_COLOUR = "#c0392b"  # red: pushes towards a no-show
LOWERS_COLOUR = "#2471a3"  # blue: pushes towards attending


# --------------------------------------------------------------------------- results


@dataclass
class ShapResult:
    """SHAP values for many rows of one model."""

    values: np.ndarray          # (n_rows, n_features), positive class (no-show)
    base_value: float           # model output for an "average" appointment
    data: pd.DataFrame          # the rows, original (untransformed) feature values
    feature_names: list[str]
    output: str                 # "probability", "log-odds" or "raw"


@dataclass
class RowExplanation:
    """SHAP explanation of one appointment."""

    base_value: float
    contributions: list[tuple[str, float]]  # every feature, largest |value| first
    output_value: float                     # base_value + sum of contributions
    output: str                             # "probability", "log-odds" or "raw"
    row: pd.Series                          # the appointment's feature values

    @property
    def risk(self) -> float:
        """The no-show score as a probability-like number between 0 and 1."""
        if self.output == "log-odds":
            return float(1 / (1 + np.exp(-self.output_value)))
        return float(self.output_value)


# --------------------------------------------------------------------------- internals


def _split_pipeline(model):
    """(transformers before the classifier, classifier). A bare estimator has none."""
    steps = getattr(model, "steps", None)
    if not steps:
        return [], model
    return [step for _, step in steps[:-1]], steps[-1][1]


def _transform(pre_steps, X: pd.DataFrame) -> np.ndarray:
    """Apply the pipeline's transformers as they act at prediction time."""
    out = X
    for step in pre_steps:
        if step is None or (isinstance(step, str) and step == "passthrough"):
            continue
        if hasattr(step, "fit_resample"):  # SMOTE and other samplers: fit-time only
            continue
        out = step.transform(out)
    return np.asarray(out, dtype=float)


def _feature_names_in(model):
    try:
        names = model.feature_names_in_
    except AttributeError:
        return None
    return [str(n) for n in names]


def _as_frame(X, model=None) -> pd.DataFrame:
    """Accept a DataFrame, a Series (one row), a dict or an array; return a DataFrame
    with the columns in the order the model was trained on."""
    names = _feature_names_in(model) if model is not None else None

    if isinstance(X, pd.Series):
        X = X.to_frame().T.infer_objects()
    elif isinstance(X, dict):
        X = pd.DataFrame([X])
    elif not isinstance(X, pd.DataFrame):
        arr = np.atleast_2d(np.asarray(X, dtype=float))
        if names is None:
            raise ValueError("pass a DataFrame or Series so the feature names are known")
        X = pd.DataFrame(arr, columns=names)

    if names is not None:
        missing = [c for c in names if c not in X.columns]
        if missing:
            raise ValueError(
                f"X_row is missing {len(missing)} feature(s) the model was trained on, "
                f"e.g. {missing[:3]}. Build it with noshow.features.build_features."
            )
        X = X[names]
    return X


def _kind(clf) -> str:
    from sklearn.linear_model import LogisticRegression

    if isinstance(clf, LogisticRegression) or (
        hasattr(clf, "coef_") and hasattr(clf, "intercept_") and not hasattr(clf, "estimators_")
    ):
        return "linear"
    if hasattr(clf, "estimators_") or hasattr(clf, "tree_"):
        return "tree"
    raise TypeError(
        f"explain supports logistic regression and tree models, not {type(clf).__name__}"
    )


def _output(clf, kind: str) -> str:
    if kind == "linear":
        return "log-odds"
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    if isinstance(clf, (RandomForestClassifier, ExtraTreesClassifier, DecisionTreeClassifier)):
        return "probability"
    return "raw"  # e.g. gradient boosting explains log-odds


# Building a TreeExplainer for a 300-tree forest takes a moment, so explainers are
# kept for as long as their classifier is alive.
_EXPLAINERS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _explainer(clf, kind: str, n_features: int, background: np.ndarray | None):
    import shap

    if background is None:
        try:
            return _EXPLAINERS[clf]
        except (KeyError, TypeError):
            pass

    if kind == "linear":
        # Zero = the training mean once StandardScaler has run. Two identical rows
        # rather than one keep shap's covariance estimate well defined.
        bg = np.zeros((2, n_features)) if background is None else background
        explainer = shap.LinearExplainer(clf, bg)
    else:
        explainer = shap.TreeExplainer(clf)

    if background is None:
        try:
            _EXPLAINERS[clf] = explainer
        except TypeError:  # object does not support weak references: just don't cache
            pass
    return explainer


def _positive_class(raw_values, expected_value) -> tuple[np.ndarray, float]:
    """shap returns different shapes across versions and model types; keep class 1."""
    if isinstance(raw_values, list):           # old shap: one array per class
        raw_values = raw_values[-1]
    values = np.asarray(raw_values, dtype=float)
    if values.ndim == 3:                       # new shap: (rows, features, classes)
        values = values[..., -1]
    if values.ndim == 1:
        values = values.reshape(1, -1)
    base = np.ravel(np.asarray(expected_value, dtype=float))
    return values, float(base[-1])


# --------------------------------------------------------------------------- SHAP


def shap_values(model, X, background=None) -> ShapResult:
    """SHAP values of the no-show class for every row of ``X``.

    ``background`` (optional, logistic regression only) replaces the default
    reference point, the training mean, with the mean of these rows.
    """
    X = _as_frame(X, model)
    pre_steps, clf = _split_pipeline(model)
    kind = _kind(clf)

    Z = _transform(pre_steps, X)
    bg = None
    if background is not None and kind == "linear":
        bg = _transform(pre_steps, _as_frame(background, model))

    explainer = _explainer(clf, kind, Z.shape[1], bg)
    if kind == "linear":
        raw = explainer.shap_values(Z)
    else:
        raw = explainer.shap_values(Z, check_additivity=False)

    values, base = _positive_class(raw, explainer.expected_value)
    return ShapResult(
        values=values.reshape(len(X), -1),
        base_value=base,
        data=X,
        feature_names=[str(c) for c in X.columns],
        output=_output(clf, kind),
    )


def explain_row(model, X_row, background=None) -> RowExplanation:
    """Full SHAP explanation of one appointment (see ``RowExplanation``)."""
    X = _as_frame(X_row, model)
    if len(X) != 1:
        raise ValueError(f"explain expects one appointment (one row), got {len(X)} rows")

    result = shap_values(model, X, background)
    pairs = zip(result.feature_names, result.values[0].tolist())
    contributions = sorted(
        ((str(name), float(value)) for name, value in pairs),
        key=lambda pair: abs(pair[1]),
        reverse=True,
    )
    return RowExplanation(
        base_value=result.base_value,
        contributions=contributions,
        output_value=result.base_value + float(result.values[0].sum()),
        output=result.output,
        row=X.iloc[0],
    )


def explain(model, X_row) -> list[tuple[str, float]]:
    """(feature, contribution) for one appointment, largest absolute contribution first.

    Positive contributions push the prediction towards a no-show, negative ones
    towards attending. Units: log-odds for logistic regression, probability for
    a random forest. ``explain_row`` also returns the base value they start from.
    """
    return explain_row(model, X_row).contributions


# --------------------------------------------------------------------------- grouping


def feature_group(name: str) -> str:
    """'neighbourhood_CENTRO' -> 'neighbourhood'; non-one-hot features are unchanged."""
    for prefix, group in ONE_HOT_GROUPS.items():
        if name.startswith(prefix):
            return group
    return name


def group_contributions(contributions) -> list[tuple[str, float]]:
    """Add up the one-hot columns of each original variable (SHAP values are additive),
    so 81 neighbourhood columns become one 'neighbourhood' factor. Sorted by |value|."""
    totals: dict[str, float] = {}
    for name, value in contributions:
        group = feature_group(name)
        totals[group] = totals.get(group, 0.0) + float(value)
    return sorted(totals.items(), key=lambda pair: abs(pair[1]), reverse=True)


# --------------------------------------------------------------------------- plain words


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def _active_value(row: pd.Series, prefix: str) -> str | None:
    for col in row.index:
        if str(col).startswith(prefix) and row[col] == 1:
            return str(col)[len(prefix):]
    return None


def _one_hot_phrase(group: str, value: str | None, on: bool = True) -> str:
    if value is None:
        return {
            "weekday": "Weekday not recorded",
            "age_group": "Age group not recorded",
            "neighbourhood": "Neighbourhood not in the training data",
        }[group]
    if group == "weekday":
        day = WEEKDAY_NAMES.get(value, value)
        return f"Appointment on a {day}" if on else f"Not a {day} appointment"
    if group == "age_group":
        return f"In the {value} age group" if on else f"Not in the {value} age group"
    place = value.title()
    return f"Clinic in {place}" if on else f"Clinic not in {place}"


def describe(feature: str, row) -> str:
    """A short plain-language description of ``feature`` for this appointment.

    ``feature`` is a column of X (``lead_days``, ``neighbourhood_CENTRO``) or a
    one-hot group name from ``group_contributions`` (``neighbourhood``).
    ``row`` holds the appointment's original feature values.
    """
    row = row if isinstance(row, pd.Series) else pd.Series(row)

    if feature in GROUP_PREFIX:  # a whole one-hot group
        return _one_hot_phrase(feature, _active_value(row, GROUP_PREFIX[feature]))
    group = feature_group(feature)
    if group != feature:  # a single one-hot column
        value = feature[len(GROUP_PREFIX[group]):]
        return _one_hot_phrase(group, value, on=row.get(feature, 0) == 1)

    if feature not in row.index:
        return feature.replace("_", " ").capitalize()
    v = float(row[feature])
    n = int(round(v))

    if feature == "lead_days":
        if n == 0:
            return "Booked for the same day"
        return f"Booked {_plural(n, 'day')} ahead"
    if feature == "sms_received":
        return "SMS reminder sent" if n else "No SMS reminder"
    if feature == "prior_no_shows":
        if n == 0:
            return "Never missed an earlier appointment"
        return f"Missed {_plural(n, 'earlier appointment')}"
    if feature == "prior_appointments":
        if n == 0:
            return "First recorded appointment"
        return f"{_plural(n, 'earlier appointment')} on record"
    if feature == "prior_no_show_rate":
        if float(row.get("prior_appointments", 0)) == 0:
            return "No attendance history yet"
        return f"Missed {v:.0%} of earlier appointments"
    if feature == "age":
        return f"Age {n}"
    if feature == "scheduled_hour":
        return f"Booked at {n:02d}:00"
    if feature == "is_female":
        return "Female patient" if n else "Male patient"
    if feature == "scholarship":
        return "Enrolled in Bolsa Família (welfare)" if n else "Not enrolled in Bolsa Família"
    if feature in ("hypertension", "diabetes"):
        return f"Has {feature}" if n else f"No {feature}"
    if feature == "alcoholism":
        return "Alcoholism recorded" if n else "No alcoholism recorded"
    if feature == "handicap":
        return f"Handicap level {n}" if n else "No recorded handicap"
    return f"{feature.replace('_', ' ').capitalize()} = {v:g}"


def format_contribution(value: float, output: str) -> str:
    """'+8.2 pts' for probability outputs, '+0.41 log-odds' for logistic regression."""
    if output == "probability":
        return f"{value * 100:+.1f} pts"
    if output == "log-odds":
        return f"{value:+.2f} log-odds"
    return f"{value:+.3f}"


def factor_table(explanation: RowExplanation, top_n: int = 5, grouped: bool = True) -> pd.DataFrame:
    """The ``top_n`` biggest factors of one explanation, in plain words.

    Columns: feature, description, contribution, direction ('raises' / 'lowers').
    Factors with a contribution of exactly zero are left out.
    """
    contributions = explanation.contributions
    if grouped:
        contributions = group_contributions(contributions)
    rows = [
        {
            "feature": name,
            "description": describe(name, explanation.row),
            "contribution": value,
            "direction": "raises" if value > 0 else "lowers",
        }
        for name, value in contributions
        if value != 0
    ][:top_n]
    return pd.DataFrame(rows, columns=["feature", "description", "contribution", "direction"])


# --------------------------------------------------------------------------- global


def global_importance(result: ShapResult, grouped: bool = True) -> pd.Series:
    """Mean |SHAP value| per feature over the rows of ``result``, largest first.

    With ``grouped=True`` the one-hot columns of a variable are summed per row
    first, so 'neighbourhood' is ranked as one variable.
    """
    values = pd.DataFrame(result.values, columns=result.feature_names)
    if grouped:
        values = values.T.groupby(feature_group).sum().T
    return values.abs().mean().sort_values(ascending=False).rename("mean_abs_shap")


def model_importance(model, feature_names=None, grouped: bool = True) -> pd.Series:
    """The model's built-in importance, largest first.

    Random forest: mean decrease in impurity. Logistic regression: |coefficient|,
    which is comparable across features because the pipeline standardises them.
    Groups are summed.
    """
    _, clf = _split_pipeline(model)
    names = list(feature_names) if feature_names is not None else _feature_names_in(model)
    if hasattr(clf, "feature_importances_"):
        importance = np.asarray(clf.feature_importances_, dtype=float)
    elif hasattr(clf, "coef_"):
        importance = np.abs(np.ravel(clf.coef_))
    else:
        raise TypeError(f"{type(clf).__name__} has no built-in feature importance")
    if names is None:
        names = [f"feature_{i}" for i in range(len(importance))]
    series = pd.Series(importance, index=names, name="importance")
    if grouped:
        series = series.groupby(feature_group).sum()
    return series.sort_values(ascending=False)


# --------------------------------------------------------------------------- plots


def plot_explanation(factors: pd.DataFrame, output: str = "probability", title: str | None = None):
    """Horizontal bars for a ``factor_table``: red raises the risk, blue lowers it."""
    from matplotlib.figure import Figure

    scale = 100 if output == "probability" else 1
    f = factors.iloc[::-1]  # largest at the top
    values = f["contribution"].to_numpy(dtype=float) * scale
    positions = np.arange(len(f))

    fig = Figure(figsize=(6.5, 0.5 * max(len(f), 1) + 1.3))
    ax = fig.subplots()
    ax.barh(positions, values, color=[RAISES_COLOUR if v > 0 else LOWERS_COLOUR for v in values])
    ax.set_yticks(positions)
    ax.set_yticklabels(f["description"].tolist())
    ax.axvline(0, color="#555555", linewidth=0.8)
    ax.set_xlabel(OUTPUT_UNITS.get(output, OUTPUT_UNITS["raw"]))
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, loc="left")
    fig.tight_layout()
    return fig


def plot_importance(importance: pd.Series, title: str, xlabel: str, top_n: int = 15):
    """Horizontal bars for a ``global_importance`` or ``model_importance`` series."""
    from matplotlib.figure import Figure

    top = importance.head(top_n).iloc[::-1]
    positions = np.arange(len(top))

    fig = Figure(figsize=(6.5, 0.38 * max(len(top), 1) + 1.3))
    ax = fig.subplots()
    ax.barh(positions, top.to_numpy(dtype=float), color="#5d6d7e")
    ax.set_yticks(positions)
    ax.set_yticklabels([str(i) for i in top.index])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def plot_summary(result: ShapResult, max_display: int = 15, title: str | None = None):
    """shap's beeswarm summary: one dot per appointment and feature, coloured by the
    feature's value. Uses pyplot (shap draws there); returns the figure."""
    import matplotlib.pyplot as plt
    import shap

    plt.figure()
    shap.summary_plot(
        result.values,
        result.data,
        feature_names=result.feature_names,
        max_display=max_display,
        show=False,
    )
    fig = plt.gcf()
    if title:
        fig.axes[0].set_title(title, loc="left")
    fig.tight_layout()
    return fig
