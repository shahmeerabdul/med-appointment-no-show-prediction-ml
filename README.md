## The Problem

Clinics run on fixed-capacity schedules, but roughly **1 in 5 appointments end in a no-show**. Every miss is a dead slot: idle clinician time, longer queues for patients who actually need care, and lost revenue.

The core issue is that **no-show risk is invisible at scheduling time**. Without a per-appointment signal, clinics fall back to uniform strategies: everyone gets the same reminder, and overbooking is guesswork. Resources get spread evenly instead of targeted where risk is highest.

this ml model treats this as a supervised binary classification problem. Given patient and scheduling features (lead time, age, SMS status, chronic conditions, prior no-show history), it outputs a calibrated **no-show probability** for each appointment, ranks the schedule by risk, and uses **SHAP** to explain what drove each score, so staff can act on predictions instead of guessing.
                                       <img width="666" height="866" alt="image" src="https://github.com/user-attachments/assets/caa0465e-e451-4f03-a98e-3ba6aebdb57c" />

---

## Setup

Requires Python 3.10+.

```bash
git clone https://github.com/shahmeerabdul/med-appointment-no-show-prediction-ml.git
cd med-appointment-no-show-prediction-ml
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # makes `import noshow` work everywhere (notebooks, app)
```

Then download the dataset into `data/raw/KaggleV2-May-2016.csv`.
See [data/README.md](data/README.md). The data is never committed to this repo.

## Running the tests

```bash
pytest
```

`pyproject.toml` puts `src/` on the test path, so `pytest` works even before
`pip install -e .`. The tests use small hand-made DataFrames and do not need the Kaggle CSV.

## Project layout

```
app/streamlit_app.py           Streamlit dashboard (risk score + SHAP explanation)
data/README.md                 How to download the dataset
data/raw/                      Kaggle CSV goes here (gitignored)
models/                        Saved models, *.joblib (gitignored)
notebooks/01_eda.ipynb         Exploratory data analysis
notebooks/02_modelling.ipynb   Model training and comparison
notebooks/03_explainability.ipynb  SHAP analysis
reports/figures/               PNG figures saved by the notebooks
src/noshow/
    data.py                    load_raw, clean, time_split
    features.py                build_features -> (X, y)
    baselines.py               MajorityBaseline, RuleBaseline
    models.py                  train, save, load
    evaluate.py                evaluate
    threshold.py               decision-threshold tuning
    explain.py                 explain (SHAP), plain-word factors, importance plots
    demo.py                    synthetic appointments for the dashboard's demo mode
tests/                         pytest tests
```

### Shared interface

All three team members code against these signatures:

```python
load_raw(path) -> pd.DataFrame
clean(df) -> pd.DataFrame
build_features(df) -> tuple[pd.DataFrame, pd.Series]   # X, y (y = 1 for no-show)
time_split(df, test_frac=0.2) -> tuple[train_df, test_df]
train(name, X, y) -> fitted_pipeline                    # name: "logreg" | "rf"
save(model, path) / load(path)
evaluate(model, X_test, y_test, threshold=0.5) -> dict
explain(model, X_row) -> list[tuple[str, float]]
```

## Getting model-ready data

```python
from noshow.data import load_raw, clean
from noshow.features import make_train_test

df = clean(load_raw("data/raw/KaggleV2-May-2016.csv"))
X_train, X_test, y_train, y_test = make_train_test(df, test_frac=0.2)
```

- `clean` removes negative ages, appointments dated before they were booked, and
  duplicate bookings (rows identical apart from `appointment_id`), and prints how many
  rows each rule removed (110,527 -> 109,903).
- The split is chronological: train = 29 Apr - 1 Jun 2016, test = 2 - 8 Jun 2016
  (20%). Every test appointment is later than every training appointment.
- `X` has 106 numeric columns and no missing values; `y` is 1 for a no-show.
  `noshow.features.feature_names()` lists the columns in order.

| Feature | Meaning |
|---|---|
| `lead_days` | Days between booking and appointment (0 = same day) |
| `scheduled_hour` | Hour of day the booking was made |
| `weekday_*` | Appointment weekday (one-hot) |
| `age`, `age_group_*` | Age, and age group 0-12 / 13-17 / 18-34 / 35-59 / 60+ (one-hot) |
| `prior_appointments`, `prior_no_shows`, `prior_no_show_rate` | The patient's history on **strictly earlier dates** only, never the current day or later, so no outcome leaks |
| `is_female`, `scholarship`, `hypertension`, `diabetes`, `alcoholism`, `handicap`, `sms_received` | Patient and reminder attributes |
| `neighbourhood_*` | Clinic neighbourhood (one-hot, 81 columns) |

**Notes**
- Use `make_train_test` rather than calling `build_features` on the train and
  test sets separately. It builds the history features on the full data first, so
  test appointments can still see a patient's earlier (training-period) visits.
- Neighbourhood has high cardinality: 81 values, some with fewer than 10
  appointments, making up 81 of the 106 columns. Keep regularisation on for
  logistic regression; random forests handle it directly.

## Exploratory data analysis

Full analysis: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). Only the training
period is explored; figures are in [reports/figures/](reports/figures/).

- **Lead time is the strongest single signal.** Same-day bookings are missed 4.8% of
  the time; appointments booked 15+ days ahead about 33%.
- **SMS reminders show Simpson's paradox.** Overall, patients who got an SMS miss *more*
  (28.0% vs 17.4%), because SMS is never sent for bookings made less than 3 days ahead.
  At the same lead time, SMS **lowers** the no-show rate by 3-8 points.
- **History matters.** No-show rate is 19.6% with no earlier no-shows, 25.8% with one,
  34.2% with two or more.
- Teenagers (26.8%) miss the most, over-60s (15.7%) the fewest; the weekday barely matters.

<img src="reports/figures/noshow_by_lead_time.png" width="49%" alt="No-show rate by lead time"> <img src="reports/figures/noshow_by_sms_within_lead_time.png" width="49%" alt="No-show rate by lead time and SMS">

## Baselines

`noshow.baselines` has two simple models with the same `fit` / `predict` /
`predict_proba` interface as the real models, so they are scored the same way.

| Test set (2 - 8 Jun 2016) | Accuracy | Precision | Recall | F1 (no-show) |
|---|---|---|---|---|
| `MajorityBaseline`: always "will attend" | 0.815 | 0.000 | 0.000 | 0.000 |
| `RuleBaseline`: no-show if `lead_days > n_days` and no SMS (`n_days = 0`, chosen on training F1) | 0.711 | 0.257 | 0.298 | 0.276 |

The majority baseline is the most *accurate* and catches no one, which is why models are
compared on no-show precision, recall and F1. A real model has to beat **F1 = 0.276**.

## Models

Full run: [notebooks/02_modelling.ipynb](notebooks/02_modelling.ipynb). Both models are
scikit-learn pipelines, so scaling, resampling and the classifier are one object that
cross-validates and saves in one piece.

```python
from noshow.models import train, save
from noshow.evaluate import evaluate

model = train("rf", X_train, y_train)
save(model, "models/rf.joblib")
evaluate(model, X_test, y_test, threshold=0.55)
```

### Class imbalance

One appointment in five is a no-show, so a model left alone learns to answer "will
attend" every time. Three options, compared with 3-fold stratified CV on the training
set and scored on no-show F1:

| CV F1 (training) | nothing | `class_weight="balanced"` | SMOTE |
|---|---|---|---|
| Logistic Regression | 0.062 | 0.420 | **0.423** |
| Random Forest | 0.000 | **0.457** | 0.378 |

Doing nothing is not an option: the forest scores 0.0002, meaning it almost never
predicts a no-show at all. Weighting and SMOTE land within 0.003 of each other for
logistic regression; for the forest, weighting wins clearly.

SMOTE is a step **inside** the pipeline, so it only ever resamples the training part of
each fold. Oversampling before the split would put synthetic variations of the same
patient on both sides and inflate every score.

### Tuning

Grid search over the same stratified folds, scored on no-show F1 so the search cannot
win by predicting that everyone turns up:

| Model | Grid | Chosen | CV F1 |
|---|---|---|---|
| Logistic Regression | `C` in 0.01 - 10 | `C=0.1` with SMOTE | 0.423 |
| Random Forest | `max_depth`, `min_samples_leaf` | `max_depth=None`, `min_samples_leaf=10`, weighted | 0.461 |

The chosen settings are stored in `models.BEST_SETTINGS`, so `train(name, X, y)`
reproduces them without taking extra arguments.

## Results

Test set = 2 - 8 Jun 2016, 21,926 appointments, 18.5% no-shows, untouched during
training and tuning. Decision threshold 0.5.

| Model | Accuracy | Precision | Recall | F1 (no-show) | ROC-AUC |
|---|---|---|---|---|---|
| `MajorityBaseline` | **0.815** | 0.000 | 0.000 | 0.000 | 0.500 |
| `RuleBaseline` | 0.711 | 0.257 | 0.298 | 0.276 | 0.552 |
| Logistic Regression | 0.636 | 0.288 | 0.658 | 0.401 | 0.684 |
| **Random Forest** | 0.603 | 0.290 | **0.792** | **0.424** | **0.737** |

The forest clears the F1 = 0.276 bar set by the rule baseline and catches 79% of the
no-shows where the rule catches 30%. The two best models are also the two least
*accurate* ones, which is the whole point: accuracy rewards the model that flags nobody.

| Confusion matrix (test week) | TN | FP | FN | TP |
|---|---|---|---|---|
| `MajorityBaseline` | 17,871 | 0 | 4,055 | 0 |
| `RuleBaseline` | 14,380 | 3,491 | 2,845 | 1,210 |
| Logistic Regression | 11,284 | 6,587 | 1,388 | 2,667 |
| Random Forest | 10,005 | 7,866 | 844 | 3,211 |

<img src="reports/figures/model_comparison.png" width="60%" alt="Precision, recall and F1 for all four models">

## Threshold

0.5 is not a decision anybody made, it is just where a classifier splits by default. A
clinic ringing round the flagged patients has a fixed number of calls, so the useful
output is the trade-off, not one number. `noshow.threshold` produces it, and the curve
is read off the **training** set: picking a threshold on the test week and then
reporting test numbers at it would be scoring the model on data it was tuned against.

| Random Forest, test week | Precision | Recall | F1 | Flagged | False alarms |
|---|---|---|---|---|---|
| 0.50 (classifier default) | 0.290 | 0.792 | 0.424 | 11,077 | 7,866 |
| **0.55 (recommended)** | 0.313 | 0.657 | 0.424 | 8,525 | 5,859 |
| 0.60 (`threshold_for_recall(0.6)`) | 0.341 | 0.488 | 0.401 | 5,811 | 3,832 |

**0.55 is the default the dashboard slider starts at.** It scores the same F1 as 0.5
while making 2,007 fewer pointless calls.

The last row is worth reading carefully: `threshold_for_recall(..., 0.6)` returns 0.60
because that threshold reaches 60% recall *on the training set*. On the test week it
delivers 48.8%. The gap is not a bug, it is the usual drop from the data a threshold was
chosen on to data it has not seen, and the test week also has a lower no-show rate
(18.5% against 20.5% in training).

<img src="reports/figures/threshold_curve.png" width="60%" alt="Precision, recall and F1 across decision thresholds">

## Error analysis

At the recommended 0.55 the forest flags 8,525 of the 21,926 test appointments. It
catches 2,666 of the 4,055 no-shows and misses 1,389.

| Lead time | No-shows | Caught | Recall |
|---|---|---|---|
| same day | 302 | 57 | 0.189 |
| 1-3 days | 700 | 317 | 0.453 |
| 4-7 days | 714 | 416 | 0.583 |
| 8-14 days | 538 | 400 | 0.743 |
| 15-30 days | 1,117 | 922 | 0.825 |
| 30+ days | 684 | 554 | 0.810 |

**Same-day no-shows are nearly invisible to the model.** Only 4.8% of same-day
appointments are missed in the first place, and nothing else in the data separates the
few that are, so they stay below any threshold worth using. That is a limit of the
dataset rather than of the model: whatever makes someone miss an appointment they booked
this morning is not recorded here.

| Average of the test-week no-shows | Missed | Caught |
|---|---|---|
| `lead_days` | 10.5 | 19.7 |
| `age` | 49.5 | 26.7 |
| `sms_received` | 0.49 | 0.70 |
| `prior_no_shows` | 0.20 | 0.62 |

The misses are the no-shows that look like attenders: booked recently, older, and with a
clean history. The model leans on lead time and past no-shows, so a first-time patient
who misses a short-notice appointment has nothing in their record to give them away.

The price of catching two-thirds of the no-shows is 5,859 false alarms, patients flagged
who turned up anyway. At one reminder call each, that is the budget a clinic has to be
willing to spend, and it is the number the threshold slider really controls.

<img src="reports/figures/recall_by_lead_time.png" width="60%" alt="Share of no-shows caught, by lead time">

### Regenerating the models

`models/` is gitignored, so nothing is committed. With the Kaggle CSV in `data/raw/`,
run [notebooks/02_modelling.ipynb](notebooks/02_modelling.ipynb) top to bottom; it
writes `models/logreg.joblib` and `models/rf.joblib`. The short version:

```python
from noshow.data import load_raw, clean
from noshow.features import make_train_test
from noshow.models import train, save

df = clean(load_raw("data/raw/KaggleV2-May-2016.csv"))
X_train, X_test, y_train, y_test = make_train_test(df)
save(train("rf", X_train, y_train), "models/rf.joblib")
```

## Explainability

Full analysis: [notebooks/03_explainability.ipynb](notebooks/03_explainability.ipynb).
`noshow.explain` explains each prediction with SHAP: `LinearExplainer` for logistic
regression (contributions in log-odds), `TreeExplainer` for the random forest
(contributions in probability). For every appointment, base value + contributions = the
model's output.

```python
from noshow.explain import explain, explain_row, factor_table

explain(model, X_test.iloc[[0]])        # [(feature, contribution), ...], largest |value| first
exp = explain_row(model, X_test.iloc[[0]])
factor_table(exp, top_n=5)              # top factors in plain words, one-hot groups summed
```

`factor_table` sums the one-hot columns of a variable (SHAP values are additive), so
the 81 neighbourhood columns become one factor, and describes each factor in words staff
can act on: "Booked 30 days ahead", "No SMS reminder", "Missed 2 earlier appointments".

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

- Upcoming appointments (the held-out test week) ranked by risk score, filtered by date
  and neighbourhood.
- A threshold slider (starting at the recommended 0.55) that decides which appointments
  are flagged, with the resulting precision, recall and false alarms from `evaluate()`.
- An explanation panel: the selected appointment's top factors in plain words.
- A model-overview tab: the precision/recall trade-off curve and global importance.

It needs `data/raw/KaggleV2-May-2016.csv` and `models/rf.joblib` / `models/logreg.joblib`.
If either is missing, the page says which file and how to create it, then runs in
**demo mode** on synthetic appointments (`noshow.demo`) so it still works. Set
`NOSHOW_DEMO=1` to force demo mode.

## Team

CS351 Artificial Intelligence, GIK Institute.

| Member | Responsibilities |
|---|---|
| Shahmeer Abdullah (2024576) | Data cleaning, feature engineering, train/test split, baselines, EDA, repo setup, README |
| Muhammad Khuzaim | Logistic Regression and Random Forest, class imbalance (SMOTE / class weights), evaluation |
| Zuhaib Akhtar (2024691) | SHAP explanations, Streamlit dashboard, integration, demo |

## Workflow

`main` is protected. Work happens on `<name>/<topic>` branches, and changes reach
`main` only through a reviewed Pull Request. Run `pytest` before every push.
