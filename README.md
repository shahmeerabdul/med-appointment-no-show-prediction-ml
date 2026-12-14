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
    explain.py                 explain (SHAP)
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

## Team

CS351 Artificial Intelligence, GIK Institute.

| Member | Responsibilities |
|---|---|
| Shahmeer Abdullah (2024576) | Data cleaning, feature engineering, train/test split, baselines, EDA, repo setup, README |
| Muhammad Khuzaim | Logistic Regression and Random Forest, class imbalance (SMOTE / class weights), evaluation |
| Zuhaib Akhtar | SHAP explanations, Streamlit dashboard |

## Workflow

`main` is protected. Work happens on `<name>/<topic>` branches, and changes reach
`main` only through a reviewed Pull Request. Run `pytest` before every push.
