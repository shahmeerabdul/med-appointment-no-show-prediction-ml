"""Streamlit scheduling dashboard: no-show risk ranking with SHAP explanations.

Owner: Zuhaib Akhtar

Run with:  streamlit run app/streamlit_app.py

What it shows
-------------
- The "upcoming" schedule ranked by risk score. With the real data this is the
  held-out test week (2-8 Jun 2016), which no model saw while training.
- Filters by appointment date and neighbourhood.
- A threshold slider that decides which appointments are flagged for a reminder
  call, with the precision / recall that threshold gives (via ``evaluate``).
- For a selected appointment, its top factors in plain words (SHAP).
- A model overview: the precision / recall trade-off and global importance.

Where the data and model come from
----------------------------------
Real mode needs ``data/raw/KaggleV2-May-2016.csv`` (see data/README.md) and
``models/rf.joblib`` / ``models/logreg.joblib`` (run notebooks/02_modelling.ipynb).
If either is missing, the app says exactly what is missing and falls back to
demo mode: synthetic appointments (``noshow.demo``) run through the same
feature pipeline and a model trained on them, so the page still works.

Environment variables (used by the tests; optional otherwise)
    NOSHOW_DEMO=1          always use demo mode
    NOSHOW_DATA_PATH       another path for the Kaggle CSV
    NOSHOW_MODELS_DIR      another folder holding rf.joblib / logreg.joblib
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:  # works even without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

from noshow.evaluate import evaluate, no_show_proba  # noqa: E402
from noshow.explain import (  # noqa: E402
    OUTPUT_UNITS,
    explain_row,
    factor_table,
    format_contribution,
    global_importance,
    model_importance,
    plot_explanation,
    plot_importance,
    shap_values,
)
from noshow.threshold import threshold_curve  # noqa: E402

MODEL_KEYS = {"Random Forest": "rf", "Logistic Regression": "logreg"}
NO_MODEL_LABEL = "Not selected"
DEFAULT_THRESHOLD = 0.55  # recommended in notebooks/02_modelling.ipynb
TOP_FACTORS = 6
FIGURES = ROOT / "reports" / "figures"


# --------------------------------------------------------------------------- paths


def data_path() -> Path:
    default = ROOT / "data" / "raw" / "KaggleV2-May-2016.csv"
    return Path(os.environ.get("NOSHOW_DATA_PATH", default))


def model_path(model_label: str) -> Path:
    folder = Path(os.environ.get("NOSHOW_MODELS_DIR", ROOT / "models"))
    return folder / f"{MODEL_KEYS[model_label]}.joblib"


def shown_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------- loading (cached)


@st.cache_data(show_spinner="Loading appointments and building features…")
def load_real_data(path: str, mtime: float):
    from noshow.data import clean, load_raw
    from noshow.features import make_train_test

    df = clean(load_raw(path))
    _, X_test, _, y_test = make_train_test(df)
    return df.loc[X_test.index], X_test, y_test


@st.cache_data(show_spinner="Generating demo appointments…")
def load_demo_data(seed: int = 0):
    from noshow.demo import make_demo_appointments
    from noshow.features import make_train_test

    df = make_demo_appointments(seed=seed)
    X_train, X_test, y_train, y_test = make_train_test(df)
    return df.loc[X_test.index], X_test, y_test, X_train, y_train


@st.cache_resource(show_spinner="Loading the saved model…")
def load_saved_model(path: str, mtime: float):
    from noshow.models import load

    return load(path)


@st.cache_resource(show_spinner="Training the demo model…")
def train_demo_model(key: str, seed: int = 0):
    from noshow.models import train

    *_, X_train, y_train = load_demo_data(seed)
    return train(key, X_train, y_train)


@st.cache_data(show_spinner="Scoring appointments…")
def score_appointments(_model, _X: pd.DataFrame, cache_key: str) -> pd.Series:
    return pd.Series(no_show_proba(_model, _X), index=_X.index, name="risk")


@st.cache_data(show_spinner="Explaining this appointment…", max_entries=1000)
def explain_appointment(_model, _X_row: pd.DataFrame, cache_key: str, index: int):
    return explain_row(_model, _X_row)


@st.cache_data(show_spinner="Computing SHAP values for a sample…", max_entries=20)
def sample_importance(_model, _X: pd.DataFrame, cache_key: str, size: int) -> pd.Series:
    sample = _X.sample(min(size, len(_X)), random_state=0)
    return global_importance(shap_values(_model, sample))


# --------------------------------------------------------------------------- data source


@dataclass
class Source:
    kind: str                 # "real" or "demo"
    model_label: str
    model: object
    info: pd.DataFrame        # cleaned appointment rows (dates, neighbourhood, ...)
    X: pd.DataFrame           # features, same index as info
    y: pd.Series              # actual outcome, same index
    cache_key: str
    problems: list[str] = field(default_factory=list)
    forced_demo: bool = False


def demo_source(model_label: str, problems: list[str], forced: bool) -> Source:
    info, X, y, _, _ = load_demo_data()
    model = train_demo_model(MODEL_KEYS[model_label])
    return Source("demo", model_label, model, info, X, y,
                  cache_key=f"demo:{model_label}", problems=problems, forced_demo=forced)


def get_source(model_label: str) -> Source:
    if os.environ.get("NOSHOW_DEMO") == "1":
        return demo_source(model_label, [], forced=True)

    mpath, csv = model_path(model_label), data_path()
    problems = []
    if not mpath.exists():
        problems.append(
            f"Model file `{shown_path(mpath)}` not found. Train it by running "
            "`notebooks/02_modelling.ipynb` top to bottom (it writes `models/rf.joblib` "
            "and `models/logreg.joblib`)."
        )
    if not csv.exists():
        problems.append(
            f"Dataset `{shown_path(csv)}` not found. Download it as described in "
            "`data/README.md`."
        )

    model = None
    if not problems:
        try:
            model = load_saved_model(str(mpath), mpath.stat().st_mtime)
        except Exception as exc:  # corrupt file, different sklearn version, ...
            problems.append(
                f"Model file `{shown_path(mpath)}` could not be loaded "
                f"({type(exc).__name__}: {exc}). Retrain it with `notebooks/02_modelling.ipynb`."
            )

    if problems:
        return demo_source(model_label, problems, forced=False)

    info, X, y = load_real_data(str(csv), csv.stat().st_mtime)
    return Source("real", model_label, model, info, X, y,
                  cache_key=f"real:{model_label}:{mpath.stat().st_mtime}")


def show_source_notice(source: Source) -> None:
    if source.problems:
        listed = "\n".join(f"- {p}" for p in source.problems)
        st.warning(
            f"**Running in demo mode.**\n\n{listed}\n\n"
            "Until then the page uses synthetic appointments and a model trained on them "
            "with the team's real pipeline, so every number below is made up."
        )
    elif source.forced_demo:
        st.info(
            "Demo mode (`NOSHOW_DEMO=1`): synthetic appointments and a model trained on "
            "them. The numbers are made up."
        )
    else:
        days = source.info["appointment_day"]
        st.caption(
            f"Model `{shown_path(model_path(source.model_label))}` · "
            f"{len(source.info):,} appointments from {days.min():%d %b} to {days.max():%d %b %Y} "
            "(the held-out test week, used here as the upcoming schedule)."
        )


# --------------------------------------------------------------------------- helpers


class PrecomputedScores:
    """Looks like a fitted model to ``evaluate`` / ``threshold_curve``, but returns
    the scores already computed for these rows, so moving the slider is instant."""

    def __init__(self, risk: pd.Series):
        self.risk = risk

    def predict_proba(self, X):
        p = self.risk.loc[X.index].to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


def build_table(info: pd.DataFrame, X: pd.DataFrame, y: pd.Series, risk: pd.Series) -> pd.DataFrame:
    return pd.DataFrame({
        "appointment_id": info["appointment_id"],
        "date": info["appointment_day"].dt.date,
        "patient_id": info["patient_id"].astype(str),
        "age": info["age"].astype(int),
        "gender": info["gender"],
        "neighbourhood": info["neighbourhood"],
        "lead_days": X["lead_days"].astype(int),
        "sms": X["sms_received"].astype(int),
        "prior_no_shows": X["prior_no_shows"].astype(int),
        "risk": risk,
        "no_show": y.astype(int),
    }, index=X.index)


def date_bounds(picked, days):
    if isinstance(picked, (tuple, list)):
        if len(picked) == 0:
            return days[0], days[-1]
        return picked[0], picked[-1]
    return picked, picked


def to_display(shown: pd.DataFrame, show_outcome: bool) -> pd.DataFrame:
    out = pd.DataFrame({
        "Rank": shown["rank"],
        "Risk score": shown["risk"],
        "Flagged": shown["flagged"],
        "Date": shown["date"],
        "Appointment": shown["appointment_id"].astype(str),
        "Patient": shown["patient_id"],
        "Age": shown["age"],
        "Sex": shown["gender"],
        "Neighbourhood": shown["neighbourhood"].str.title(),
        "Booked ahead (days)": shown["lead_days"],
        "SMS": shown["sms"].map({1: "Yes", 0: "No"}),
        "Earlier no-shows": shown["prior_no_shows"],
    })
    if show_outcome:
        out["Outcome"] = np.where(shown["no_show"] == 1, "No-show", "Attended")
    return out


def threshold_chart(curve: pd.DataFrame, threshold: float):
    import altair as alt

    long = curve.melt(id_vars="threshold", value_vars=["precision", "recall", "f1"],
                      var_name="metric", value_name="score")
    lines = alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("threshold:Q", title="Threshold"),
        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("metric:N", title=None),
        tooltip=["metric", alt.Tooltip("threshold:Q", format=".2f"),
                 alt.Tooltip("score:Q", format=".3f")],
    )
    rule = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(
        color="#444444", strokeDash=[4, 4]
    ).encode(x="threshold:Q")
    return (lines + rule).properties(height=300)


def appointment_label(r: pd.Series) -> str:
    return (f"#{r['rank']} · risk {r['risk']:.2f} · {r['date']:%a %d %b} · "
            f"{str(r['neighbourhood']).title()} · age {r['age']}")


# --------------------------------------------------------------------------- panels


def detail_panel(source: Source, view: pd.DataFrame, index, threshold: float) -> None:
    r = view.loc[index]
    exp = explain_appointment(source.model, source.X.loc[[index]], source.cache_key, int(index))

    a, b = st.columns(2)
    a.metric("Risk score", f"{r['risk']:.2f}")
    b.metric("Rank", f"#{r['rank']} of {len(view):,}")
    if r["flagged"]:
        st.error(f"Flagged at threshold {threshold:.2f}: a candidate for a reminder call.")
    else:
        st.success(f"Not flagged at threshold {threshold:.2f}.")

    sex = "Female" if r["gender"] == "F" else "Male"
    st.markdown(
        f"**{r['date']:%A %d %B %Y}** · {str(r['neighbourhood']).title()} · {sex}, age {r['age']}  \n"
        f"Booked {r['lead_days']} days ahead · SMS: {'yes' if r['sms'] else 'no'} · "
        f"earlier no-shows: {r['prior_no_shows']}"
    )

    st.markdown("**Top factors**")
    factors = factor_table(exp, top_n=TOP_FACTORS, grouped=True)
    for f in factors.itertuples():
        arrow = ":red[▲ raises risk]" if f.contribution > 0 else ":blue[▼ lowers risk]"
        st.markdown(f"- **{f.description}**: {arrow} ({format_contribution(f.contribution, exp.output)})")

    st.pyplot(plot_explanation(factors, exp.output))

    if exp.output == "log-odds":
        start = 1 / (1 + np.exp(-exp.base_value))
        st.caption(
            "Logistic regression adds factors on the log-odds scale. An appointment with "
            f"average feature values scores {start:.2f}; all the factors together (these and "
            f"the smaller ones not shown) take this one to {exp.risk:.2f}."
        )
    else:
        st.caption(
            f"The average appointment scores {exp.base_value:.2f}. All the factors together "
            f"(these and the smaller ones not shown) take this one to {exp.risk:.2f}. "
            f"Bars show the {OUTPUT_UNITS[exp.output]}."
        )


def model_overview(source: Source, view: pd.DataFrame, risk: pd.Series, threshold: float) -> None:
    st.subheader("Precision and recall across thresholds")
    curve = threshold_curve(
        PrecomputedScores(risk), source.X.loc[view.index], source.y.loc[view.index],
        thresholds=np.round(np.arange(0.05, 0.96, 0.05), 2),
    )
    st.altair_chart(threshold_chart(curve, threshold))
    st.caption(
        "For the filtered appointments. A lower threshold catches more no-shows (recall) "
        "but more of the calls go to patients who would have come anyway (precision drops). "
        "The dashed line is the slider's current value."
    )

    st.subheader("What the model relies on overall")
    key = MODEL_KEYS[source.model_label]
    left, right = st.columns(2)
    with left:
        if key == "rf":
            title, xlabel = "Random forest: built-in importance", "mean decrease in impurity"
        else:
            title, xlabel = "Logistic regression: coefficient size", "|coefficient| (standardised features)"
        st.pyplot(plot_importance(model_importance(source.model, list(source.X.columns)), title, xlabel))
        st.caption("One-hot columns (weekday, age group, neighbourhood) are added up per variable.")

    with right:
        saved = FIGURES / f"shap_importance_{key}.png"
        if source.kind == "real" and saved.exists():
            st.image(str(saved), caption="Mean |SHAP| on the test week (notebooks/03_explainability.ipynb)")
        size = st.select_slider("SHAP sample size", options=[50, 100, 200, 500], value=100)
        if st.button("Compute SHAP importance on a sample of the filtered appointments"):
            importance = sample_importance(source.model, source.X.loc[view.index],
                                           f"{source.cache_key}:{len(view)}", size)
            st.pyplot(plot_importance(importance, f"Mean |SHAP|, {size} appointments",
                                      "mean |SHAP value|"))
        if key == "rf":
            st.caption("The random forest takes about a second per appointment.")

    summary = FIGURES / f"shap_summary_{key}.png"
    if source.kind == "real" and summary.exists():
        st.image(str(summary), caption="SHAP summary: each dot is one appointment, coloured by the feature's value")


# --------------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="No-show risk", layout="wide")
    st.title("Appointment no-show risk")
    st.caption(
        "Upcoming appointments ranked by how likely the patient is to miss them, with the "
        "reasons for each score, so reminder calls go where they are most likely to help."
    )

    with st.sidebar:
        st.header("Model")
        model_label = st.radio(
            "Model", [*MODEL_KEYS, NO_MODEL_LABEL], label_visibility="collapsed"
        )

    if model_label == NO_MODEL_LABEL:
        st.info("No model selected. Choose a model in the sidebar to view predictions and charts.")
        return

    source = get_source(model_label)
    show_source_notice(source)

    risk = score_appointments(source.model, source.X, source.cache_key)
    table = build_table(source.info, source.X, source.y, risk)

    with st.sidebar:
        st.header("Filters")
        days = sorted(table["date"].unique())
        picked = st.date_input("Appointment dates", value=(days[0], days[-1]),
                               min_value=days[0], max_value=days[-1])
        start, end = date_bounds(picked, days)
        hoods = st.multiselect("Neighbourhood", sorted(table["neighbourhood"].unique()),
                               format_func=str.title, placeholder="All neighbourhoods")

        st.header("Flagging")
        threshold = st.slider(
            "Flag when the risk score is at least", min_value=0.05, max_value=0.95,
            value=DEFAULT_THRESHOLD, step=0.01,
            help="0.55 is the team's recommended default: same F1 as 0.5 with fewer "
                 "wasted calls (see the README).",
        )

    mask = (table["date"] >= start) & (table["date"] <= end)
    if hoods:
        mask &= table["neighbourhood"].isin(hoods)
    view = table[mask].sort_values("risk", ascending=False, kind="stable").copy()
    if view.empty:
        st.warning("No appointments match these filters.")
        st.stop()
    view["rank"] = np.arange(1, len(view) + 1)
    view["flagged"] = view["risk"] >= threshold

    scores = evaluate(PrecomputedScores(risk), source.X.loc[view.index],
                      source.y.loc[view.index], threshold)
    n_flagged = int(view["flagged"].sum())
    k = st.columns(5)
    k[0].metric("Appointments", f"{len(view):,}")
    k[1].metric("Flagged", f"{n_flagged:,}", f"{n_flagged / len(view):.0%} of schedule", delta_color="off")
    k[2].metric("Precision", f"{scores['precision']:.0%}")
    k[3].metric("Recall", f"{scores['recall']:.0%}")
    k[4].metric("False alarms", f"{scores['false_positives']:,}")
    st.caption(
        f"At {threshold:.2f}, {scores['precision']:.0%} of the flagged appointments were real "
        f"no-shows (precision) and {scores['recall']:.0%} of all no-shows were flagged (recall); "
        f"F1 = {scores['f1']:.3f}. These dates are in the past, so flags can be checked against "
        "what actually happened."
    )

    tab_schedule, tab_model = st.tabs(["Schedule", "Model overview"])

    with tab_schedule:
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.subheader("Ranked appointments")
            a, b, c = st.columns(3)
            top_n = int(a.number_input("Rows to show", min_value=10, max_value=1000, value=50, step=10))
            only_flagged = b.checkbox("Only flagged")
            show_outcome = c.checkbox("Show actual outcome")
            shown = (view[view["flagged"]] if only_flagged else view).head(top_n)
            st.dataframe(
                to_display(shown, show_outcome),
                hide_index=True,
                column_config={
                    "Risk score": st.column_config.ProgressColumn(
                        "Risk score", min_value=0.0, max_value=1.0, format="%.2f"),
                    "Flagged": st.column_config.CheckboxColumn("Flagged"),
                },
            )
        with right:
            st.subheader("Why this score?")
            if shown.empty:
                st.info("No appointments are flagged at this threshold.")
            else:
                index = st.selectbox("Appointment", shown.index.tolist(),
                                     format_func=lambda i: appointment_label(shown.loc[i]))
                detail_panel(source, view, index, threshold)

    with tab_model:
        model_overview(source, view, risk, threshold)


main()
