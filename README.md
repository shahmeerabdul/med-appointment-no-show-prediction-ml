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
