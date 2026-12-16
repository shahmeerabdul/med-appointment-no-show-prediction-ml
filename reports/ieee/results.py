"""Compute every number and figure the IEEE report uses, from the real data.

Run from the repository root after the models are trained:
    python reports/ieee/results.py

Writes reports/ieee/build/results.json and figures in reports/ieee/build/figures/.
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from noshow.baselines import MajorityBaseline, RuleBaseline  # noqa: E402
from noshow.data import clean, load_raw  # noqa: E402
from noshow.evaluate import evaluate, no_show_proba  # noqa: E402
from noshow.explain import (  # noqa: E402
    describe, explain_row, factor_table, feature_group, global_importance,
    model_importance, plot_explanation, plot_importance, plot_summary, shap_values,
)
from noshow.features import make_train_test  # noqa: E402
from noshow.models import load  # noqa: E402
from noshow.threshold import threshold_curve  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "KaggleV2-May-2016.csv"
OUT = ROOT / "reports" / "ieee" / "build"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SAMPLE = 500


def save(fig, name):
    fig.savefig(FIG / name, dpi=200, bbox_inches="tight")
    plt.close("all")


res: dict = {}

# ------------------------------------------------------------------ data
raw = load_raw(RAW)
log = io.StringIO()
with contextlib.redirect_stdout(log):
    df = clean(raw)
res["clean_log"] = log.getvalue().strip().splitlines()
res["raw_rows"] = len(raw)
res["clean_rows"] = len(df)
res["raw_no_show_rate"] = float((raw["no_show"] == "Yes").mean())
res["patients"] = int(df["patient_id"].nunique())
res["date_range"] = [str(df["appointment_day"].min().date()), str(df["appointment_day"].max().date())]

X_train, X_test, y_train, y_test = make_train_test(df)
test_info = df.loc[X_test.index]
train_info = df.loc[X_train.index]
res["train_rows"], res["test_rows"] = len(X_train), len(X_test)
res["train_dates"] = [str(train_info["appointment_day"].min().date()), str(train_info["appointment_day"].max().date())]
res["test_dates"] = [str(test_info["appointment_day"].min().date()), str(test_info["appointment_day"].max().date())]
res["train_no_show_rate"] = float(y_train.mean())
res["test_no_show_rate"] = float(y_test.mean())
res["n_features"] = X_train.shape[1]

# simple facts for the data section (training period only)
lead = X_train["lead_days"]
bins = pd.cut(lead, [-1, 0, 3, 7, 14, 30, 1000], labels=["same day", "1-3", "4-7", "8-14", "15-30", "30+"])
res["noshow_by_lead"] = y_train.groupby(bins, observed=True).mean().round(4).to_dict()
res["share_by_lead"] = (bins.value_counts(normalize=True).sort_index().round(4)).to_dict()
res["noshow_by_sms"] = y_train.groupby(X_train["sms_received"]).mean().round(4).to_dict()
hist = np.minimum(X_train["prior_no_shows"], 2)
res["noshow_by_prior"] = y_train.groupby(hist).mean().round(4).to_dict()

# ------------------------------------------------------------------ models
models = {"logreg": load(ROOT / "models" / "logreg.joblib"), "rf": load(ROOT / "models" / "rf.joblib")}
majority = MajorityBaseline().fit(X_train, y_train)
rule = RuleBaseline().fit(X_train, y_train)
res["rule_n_days"] = rule.n_days_
all_models = {"majority": majority, "rule": rule, **models}
res["results_050"] = {k: evaluate(m, X_test, y_test, 0.5) for k, m in all_models.items()}

rf = models["rf"]
res["rf_thresholds"] = {f"{t:.2f}": evaluate(rf, X_test, y_test, t) for t in [0.45, 0.50, 0.55, 0.60, 0.65]}
curve = threshold_curve(rf, X_test, y_test)
res["rf_curve_test"] = curve.round(4).to_dict(orient="records")

# figure: model comparison
names = {"majority": "Always \"attend\"", "rule": "Simple rule", "logreg": "Logistic regression", "rf": "Random forest"}
fig, ax = plt.subplots(figsize=(6.4, 3.0))
w = 0.26
x = np.arange(4)
for i, (metric, colour) in enumerate([("precision", "#5d6d7e"), ("recall", "#1f6f8b"), ("f1", "#d9822b")]):
    ax.bar(x + (i - 1) * w, [res["results_050"][k][metric] for k in names], w, label=metric.capitalize() if metric != "f1" else "F1", color=colour)
ax.set_xticks(x, list(names.values()))
ax.set_ylim(0, 1)
ax.set_ylabel("score (test week)")
ax.legend(frameon=False, ncol=3, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
save(fig, "model_comparison.png")

# figure: threshold curve on the test week
fig, ax = plt.subplots(figsize=(6.4, 3.0))
for metric, colour in [("precision", "#5d6d7e"), ("recall", "#1f6f8b"), ("f1", "#d9822b"), ("flagged_share", "#999999")]:
    ax.plot(curve["threshold"], curve[metric], marker="o", ms=3, color=colour,
            label={"f1": "F1", "flagged_share": "share flagged"}.get(metric, metric.capitalize()),
            linestyle="--" if metric == "flagged_share" else "-")
ax.axvline(0.55, color="#333333", linestyle=":", linewidth=1)
ax.text(0.56, 0.93, "0.55", fontsize=8)
ax.set_xlabel("threshold")
ax.set_ylabel("score (test week)")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8, ncol=2)
ax.spines[["top", "right"]].set_visible(False)
save(fig, "threshold_curve.png")

# figure: no-show rate by lead time
fig, ax = plt.subplots(figsize=(6.4, 2.6))
labels = list(res["noshow_by_lead"].keys())
ax.bar(labels, [v * 100 for v in res["noshow_by_lead"].values()], color="#1f6f8b")
ax.set_xlabel("days between booking and appointment")
ax.set_ylabel("no-show rate (%)")
ax.spines[["top", "right"]].set_visible(False)
save(fig, "noshow_by_lead.png")

# recall by lead time at 0.55
pred = no_show_proba(rf, X_test) >= 0.55
tbins = pd.cut(X_test["lead_days"], [-1, 0, 3, 7, 14, 30, 1000], labels=["same day", "1-3", "4-7", "8-14", "15-30", "30+"])
rec = []
for b in tbins.cat.categories:
    m = (tbins == b) & (y_test == 1)
    rec.append({"lead": b, "no_shows": int(m.sum()), "caught": int(pred[m.to_numpy()].sum())})
res["recall_by_lead_055"] = rec

# ------------------------------------------------------------------ SHAP
sample = X_test.sample(SAMPLE, random_state=0)
timings, shap_res = {}, {}
for name, model in models.items():
    t0 = time.perf_counter()
    shap_res[name] = shap_values(model, sample)
    timings[name] = (time.perf_counter() - t0) / SAMPLE
res["shap_seconds_per_row"] = timings
res["shap_base"] = {k: v.base_value for k, v in shap_res.items()}

for name, r in shap_res.items():
    imp = global_importance(r)
    res[f"shap_importance_{name}"] = imp.round(5).head(15).to_dict()
    builtin = model_importance(models[name], list(X_test.columns))
    res[f"builtin_importance_{name}"] = builtin.round(5).head(15).to_dict()

# additivity on the sample
add = {}
for name, r in shap_res.items():
    total = r.base_value + r.values.sum(axis=1)
    out = models[name].decision_function(sample) if name == "logreg" else models[name].predict_proba(sample)[:, 1]
    add[name] = float(np.max(np.abs(total - out)))
res["additivity_max_error"] = add

# direction of the main effects (RF, probability points)
rfv = pd.DataFrame(shap_res["rf"].values, columns=shap_res["rf"].feature_names, index=sample.index)
sb = pd.cut(sample["lead_days"], [-1, 0, 3, 14, 1000], labels=["same day", "1-3", "4-14", "15+"])
res["rf_lead_effect"] = rfv["lead_days"].groupby(sb, observed=True).mean().round(4).to_dict()
res["rf_sms_effect"] = rfv["sms_received"].groupby(sample["sms_received"]).mean().round(4).to_dict()
res["rf_prior_effect"] = rfv["prior_no_shows"].groupby(np.minimum(sample["prior_no_shows"], 2)).mean().round(4).to_dict()
res["rf_age_effect"] = rfv["age"].groupby(pd.cut(sample["age"], [-1, 12, 17, 34, 59, 200], labels=["0-12", "13-17", "18-34", "35-59", "60+"]), observed=True).mean().round(4).to_dict()

pretty = {
    "lead_days": "days booked ahead", "prior_no_shows": "earlier no-shows", "prior_no_show_rate": "share of earlier visits missed",
    "prior_appointments": "earlier appointments", "sms_received": "SMS reminder", "scheduled_hour": "hour of booking",
    "neighbourhood": "neighbourhood", "age": "age", "age_group": "age group", "weekday": "weekday",
    "scholarship": "welfare enrolment", "is_female": "sex", "hypertension": "hypertension", "diabetes": "diabetes",
    "alcoholism": "alcoholism", "handicap": "handicap",
}
for name, title, unit in [("rf", "Random forest", "average size of effect on risk score"), ("logreg", "Logistic regression", "average size of effect (log-odds)")]:
    imp = global_importance(shap_res[name]).rename(index=lambda s: pretty.get(s, s))
    save(plot_importance(imp, title, unit, top_n=10), f"shap_importance_{name}.png")
def plain(col):
    for prefix, label in [("neighbourhood_", "clinic in "), ("weekday_", "weekday: "), ("age_group_", "age group ")]:
        if col.startswith(prefix):
            return label + col[len(prefix):].title()
    return pretty.get(col, col)


rf_plain = shap_res["rf"]
rf_plain = type(rf_plain)(values=rf_plain.values, base_value=rf_plain.base_value,
                          data=rf_plain.data.rename(columns=plain),
                          feature_names=[plain(c) for c in rf_plain.feature_names], output=rf_plain.output)
fig = plot_summary(rf_plain, max_display=10)
save(fig, "shap_summary_rf.png")

# ------------------------------------------------------------------ example appointments
risk = pd.Series(no_show_proba(rf, X_test), index=X_test.index)
examples = {"high": risk.idxmax(), "borderline": risk[risk >= 0.55].idxmin(), "low": risk.idxmin()}
res["examples"] = {}
for label, idx in examples.items():
    exp = explain_row(rf, X_test.loc[[idx]])
    ft = factor_table(exp, top_n=5)
    res["examples"][label] = {
        "risk": exp.risk, "base": exp.base_value, "actual": int(y_test.loc[idx]),
        "age": int(test_info.loc[idx, "age"]), "lead_days": int(X_test.loc[idx, "lead_days"]),
        "factors": [{"text": r.description, "points": round(r.contribution * 100, 1)} for r in ft.itertuples()],
    }
    save(plot_explanation(ft, exp.output), f"explanation_{label}.png")

# time to explain one appointment (as the dashboard does)
t0 = time.perf_counter()
for idx in risk.sort_values(ascending=False).index[:5]:
    explain_row(rf, X_test.loc[[idx]])
res["rf_explain_one_seconds"] = (time.perf_counter() - t0) / 5

(OUT / "results.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: res[k] for k in ["raw_rows", "clean_rows", "train_rows", "test_rows"]}))
print("rf @0.5", res["results_050"]["rf"])
