# Intelligent Medical Appointment No-Show Prediction System

**Report sections by Zuhaib Akhtar (2024691), Explanations and Dashboard**
CS351 Artificial Intelligence, Ghulam Ishaq Khan Institute of Engineering Sciences and Technology

*For the team: these are my sections for the assembled report: system architecture,
explainability, the dashboard and software-engineering practices, plus my half of the
Conclusion (Khuzaim drafted the Introduction). Placeholders in square brackets are filled in
once `notebooks/03_explainability.ipynb` has been run on the full data and the screenshots have
been taken. Figures go in `reports/figures/`.*

---

## System architecture

The system follows the three layers in the proposal, and each layer is one person's code. The
layers meet only through the shared interface agreed in Week 10, so each could be built and
tested on placeholder data before the others existed.

```mermaid
flowchart LR
    CSV[(Kaggle CSV<br/>data/raw/)] --> LR[load_raw]
    subgraph Data layer: Shahmeer
        LR --> CL[clean] --> BF[build_features /<br/>make_train_test]
        BF -.-> BL[baselines]
    end
    subgraph Model layer: Khuzaim
        TR[train: logreg / rf<br/>imblearn Pipeline] --> SV[(models/*.joblib)]
        EV[evaluate] ; TH[threshold]
    end
    subgraph Presentation layer: Zuhaib
        EX[explain<br/>SHAP] --> APP[Streamlit dashboard]
    end
    BF -- "X, y" --> TR
    SV -- "load" --> APP
    BF -- "X_test" --> APP
    EV -- "precision / recall<br/>at the slider's threshold" --> APP
    TH -- "trade-off curve" --> APP
    SV --> EX
```

| Layer | Modules | Produces |
|---|---|---|
| Data | `data.py`, `features.py`, `baselines.py` | Cleaned appointments; a 106-column numeric `X` and `y` (1 = no-show); a chronological train/test split |
| Model | `models.py`, `evaluate.py`, `threshold.py` | Fitted scikit-learn/imblearn pipelines saved with joblib; metrics at any threshold |
| Presentation | `explain.py`, `app/streamlit_app.py` | Per-appointment SHAP explanations; the scheduling dashboard |

Two decisions keep the layers loosely coupled. First, `build_features` always returns the same
columns in the same order (fixed category lists for the one-hot encodings), so a single
appointment in the dashboard is encoded exactly as the training data was. Second, a model is one
pipeline object, so scaling and the classifier travel together in a single `.joblib` file and the
dashboard never has to repeat a preprocessing step.

A drawn version for the PDF is `reports/figures/architecture.svg`.

---

## Explainability

### Why explanations are needed

A risk score on its own asks staff to trust a number. A receptionist deciding whom to call
needs to know *why* an appointment is flagged: a patient booked six weeks ahead with no SMS
reminder calls for a different action from a patient who has missed their last three visits.
Explanations also let the team check that the model has learned sensible patterns rather than
artefacts of the data.

### SHAP

SHAP (SHapley Additive exPlanations) assigns each feature a contribution to one prediction,
based on Shapley values from cooperative game theory: a feature's contribution is its average
marginal effect on the output over all orders in which features could be added. The
contributions have the property the dashboard relies on, *local accuracy*:

> base value + sum of feature contributions = the model's output for that appointment,

where the base value is the output for an average appointment. Every bar in an explanation is
therefore a real part of the score, not an approximation of it.

Computing exact Shapley values is exponential in the number of features in general, but both of
our models have fast exact algorithms:

| Model | Explainer | Units | Base value |
|---|---|---|---|
| Logistic regression | `shap.LinearExplainer` | log-odds | intercept at the training mean |
| Random forest | `shap.TreeExplainer` (path-dependent TreeSHAP) | probability | mean prediction over the training data |

For a linear model the contribution of feature *i* is simply *wᵢ (xᵢ − E[xᵢ])*. Because Khuzaim's
pipeline standardises the features first, the training mean is the zero vector, so the
explainer needs no training data at prediction time. TreeSHAP walks each tree once per
appointment, using the number of training samples that reached each node, and averages across
the 300 trees. It is exact but slower: about [1] second per appointment for the forest.

### Implementation (`src/noshow/explain.py`)

- `explain(model, X_row)` is the agreed interface: every `(feature, contribution)` pair for one
  appointment, sorted by absolute contribution.
- `explain_row` also returns the base value and model output; the tests use it to check local
  accuracy for both models to within 10⁻⁶.
- The pipeline is unpacked automatically: the scaler is applied, SMOTE is skipped (it only acts
  during training), and the classifier is explained. Features keep their original names and
  values, so an explanation says "booked 30 days ahead", not "lead_days = 1.73 standard deviations".
- **One-hot grouping.** Weekday, age group and neighbourhood are one-hot encoded (81 columns for
  neighbourhood alone). Because SHAP values are additive, the contributions of a variable's
  columns can be summed into one factor, which is what the dashboard shows.
- **Plain words.** `describe` turns each factor into a phrase a receptionist can act on:
  "Booked 30 days ahead", "No SMS reminder", "Missed 2 earlier appointments", "Clinic in Jardim
  Camburi".

### Global results

[Insert `shap_importance_rf.png` and `shap_summary_rf.png`, and the logistic-regression
versions if space allows.]

[Fill in from notebook 03, section 2: the top features for each model, and whether their
direction matches the EDA. Expected checks: longer lead time and earlier no-shows raise risk;
at the same lead time an SMS lowers it; teenagers and young adults score higher than over-60s.
Note any feature the model relies on that the EDA did not flag.]

[Fill in: does the SHAP ranking agree with the forest's impurity importance? Impurity importance
is known to favour features with many distinct values, such as age and booking hour, so
disagreement there is expected and worth one sentence.]

### Individual explanations

[Insert `explanation_high_risk.png`, `explanation_borderline.png` and
`explanation_low_risk.png`, each with one or two sentences: what drove the score, and whether
the patient actually came.]

### Limitations

- SHAP explains the *model*, not the world. "No SMS reminder raises risk" means the model
  learned that association; it does not prove that sending an SMS would change the outcome.
  The EDA's Simpson's paradox (SMS looks harmful overall because it is never sent for short
  lead times) is a reminder of how easily associations mislead.
- Path-dependent TreeSHAP can assign some credit to features that are correlated with an
  influential one (for example `prior_no_shows` and `prior_no_show_rate`).
- Forest scores are not calibrated probabilities (see Khuzaim's section), so "the average
  appointment scores 0.45" describes the model's scale, not a 45% no-show rate.

---

## The dashboard

`streamlit run app/streamlit_app.py`

The dashboard is written for clinic staff planning reminder calls. It treats the held-out test
week (2-8 June 2016) as the upcoming schedule: none of the models saw it during training or
tuning, and because the outcomes are known, every flag can be checked against what actually
happened.

[Screenshot 1: full page, Random Forest, threshold 0.55.]

**Ranked schedule.** Appointments sorted by risk score, with date, patient, age, sex,
neighbourhood, days booked ahead, SMS status and earlier no-shows. The risk score is drawn as a
bar so the ranking can be read at a glance. Sidebar filters restrict the list by date range and
neighbourhood; "Only flagged" shows just the call list.

**Threshold slider.** Moving the slider changes which appointments are flagged. The metrics row
above the table updates from Khuzaim's `evaluate()`: number flagged, precision (share of
flagged appointments that really were no-shows), recall (share of no-shows that were flagged)
and false alarms. The slider starts at 0.55, the default recommended in the modelling section.
Scores are computed once and cached, so the slider responds instantly.

[Screenshot 2: the same filter at threshold 0.45 and 0.65 side by side, showing the trade-off.]

**Explanation panel.** Selecting an appointment shows its score, rank and whether it is
flagged, then its top six factors in plain words with a red ▲ (raises risk) or blue ▼ (lowers
risk) and their size, plus a bar chart. A caption ties the bars back to the score: "The average
appointment scores 0.45. All the factors together take this one to 0.81."

[Screenshot 3: explanation panel for a high-risk appointment.]

**Model overview tab.** The precision / recall / F1 curve across thresholds for the filtered
appointments, with the slider's position marked, and global feature importance (the model's
built-in importance, the saved SHAP figures, and an on-demand SHAP importance for a sample of
the current filter).

**Integration and failure handling.** The app loads Shahmeer's pipeline (`load_raw`, `clean`,
`make_train_test`) and Khuzaim's saved model (`models/rf.joblib` or `models/logreg.joblib`). If
the dataset or model file is missing, or the model cannot be loaded (for example after a
scikit-learn upgrade), the page says exactly which file is missing and how to create it, then
falls back to demo mode: synthetic appointments from `noshow.demo` run through the same feature
pipeline and a model trained on them, clearly labelled as made-up numbers. This is the "fake
DataFrame and dummy model with the same interface" from the plan; it let the dashboard be built
before the real model existed and lets the smoke test run without the dataset.

---

## Software-engineering practices

**Repository and branches.** One GitHub repository, created by Shahmeer with the other two as
collaborators. `main` is protected: nobody pushes to it directly. Each piece of work happens on
a `<name>/<topic>` branch (`shahmeer/features`, `khuzaim/evaluation`, `zuhaib/dashboard`, ...)
and reaches `main` through a Pull Request reviewed by a teammate. Everyone pulls `main` before
starting a session, which kept merge conflicts rare because each person owns separate files.

**Small, frequent commits.** Commits are scoped to one change with a message saying what it
does ("Add threshold curves and a recommended default threshold"), across Weeks 10-14, so the
history shows how the work progressed and who did it.

**Agreed interface first.** The function signatures were fixed in Week 10 and are checked by a
test (`test_agreed_interface_exists`), so a change that would break a teammate's code fails CI
rather than surfacing at integration.

**Continuous integration.** A GitHub Actions workflow (`.github/workflows/tests.yml`) installs
the requirements and runs the whole suite on every push and pull request, so a broken change
is visible on the pull request before anyone reviews it.

**Code review.** Every pull request is reviewed by a teammate before it is merged; the reviews
check the code from the side of the layer that consumes it (for example, the dashboard's use of
`build_features` and `evaluate`).

**What is not committed.** The Kaggle CSV (`data/raw/`) and trained models (`models/*.joblib`)
are in `.gitignore`; `data/README.md` explains how to download the data, and the modelling
notebook regenerates the models. Secrets files are ignored too.

**Testing.** `pytest` runs 53 tests on small hand-made data, so the suite needs neither the
dataset nor a trained model and runs in about 11 seconds:

| File | Owner | What it checks |
|---|---|---|
| `tests/test_data.py` | Shahmeer | Loading, cleaning rules, leakage-free history features, chronological split, baselines, the shared interface |
| `tests/test_models.py` | Khuzaim | Pipelines and imbalance options, save/load, `evaluate` on a hand-made case, threshold helpers |
| `tests/test_explain.py` | Zuhaib | SHAP local accuracy for both models; sorting by absolute contribution; grouping; plain-word descriptions; demo data through the real pipeline; Streamlit smoke tests |

The two dashboard smoke tests use Streamlit's `AppTest` to run the whole page headlessly: one
checks that the ranked table renders and is sorted by risk, the other points the app at an
empty models folder and checks that the "Model file … not found" message appears while the page
still works.

---

## Conclusion (my half)

The system turns a raw appointment log into something a clinic can act on: a ranked list of
upcoming appointments, a threshold matched to the number of reminder calls staff can make, and
a plain-language reason for every flag. The explanations matter as much as the scores. They
let staff choose the right action for each patient, and they let the team check that the model
relies on lead time, reminders and attendance history, the same patterns the EDA found, rather
than on artefacts of the data.

The main limits are those of the dataset: the model cannot see why a patient misses an
appointment they booked that morning, and its scores rank risk rather than state calibrated
probabilities. Natural next steps are calibrating the scores, testing on data from another
period or city, and measuring in practice whether calling the flagged patients actually reduces
no-shows, since SHAP shows what the model associates with risk, not what would change it.
