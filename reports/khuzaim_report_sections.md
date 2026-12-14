# Intelligent Medical Appointment No-Show Prediction System

**Report sections by Muhammad Khuzaim (2024421) — Models and Evaluation**
CS351 Artificial Intelligence, Ghulam Ishaq Khan Institute of Engineering Sciences and Technology

*For the team: these are my sections for the assembled report. Section 1 and Section 7 are the
shared Introduction and Conclusion (about half a page together, as agreed). Sections 2-6 are my
own: AI methods, experimental setup, results, threshold analysis and error analysis. Figures are
in `reports/figures/`; every number here comes from `notebooks/02_modelling.ipynb`.*

---

## 1. Introduction

Outpatient clinics schedule against a fixed capacity, but roughly one appointment in five is never
kept. Each missed appointment is a slot that cannot be resold at short notice: a clinician sits
idle, a patient who needed that slot waits longer, and the clinic absorbs the cost. The usual
responses are blunt. Reminders are sent to everybody or to nobody, and overbooking is set by
instinct rather than by evidence.

The underlying problem is that no-show risk is invisible at the moment it matters, which is when
the appointment is booked. Nothing in a scheduling system distinguishes the patient who will
certainly attend from the one who will not, so clinics cannot concentrate their limited reminder
effort where it would change an outcome.

This project treats the question as a supervised binary classification problem. Using 110,527
appointments recorded in Vitória, Brazil between April and June 2016, the system learns from
scheduling and patient attributes available before the appointment — lead time, age, reminder
status, chronic conditions and prior attendance — and returns a no-show probability for each
booking. The schedule can then be ranked by risk, a decision threshold chosen to match the
clinic's reminder budget, and each individual prediction explained with SHAP so that staff can
judge whether to act on it. The work divides into three layers: data preparation and baselines,
modelling and evaluation, and explanation and presentation.

---

## 2. AI methods

### 2.1 Problem formulation

The task is supervised binary classification. Each appointment is one example, described by a
feature vector built only from information available at booking time, with label `y = 1` when the
patient did not attend and `y = 0` when they did. Models output a probability score rather than a
hard label, because the quantity a clinic needs is a ranking of risk together with a threshold it
can choose, not a yes-or-no verdict fixed at training time. No calibration step was applied, so
these scores should be read as a risk ordering rather than as literal probabilities; Section 7
notes calibration as future work.

### 2.2 Choice of models

Two classifiers were trained, chosen because they sit at opposite ends of the flexibility and
interpretability trade-off.

**Logistic Regression** models the log-odds of a no-show as a linear combination of the features.
It is the natural reference point: its coefficients are directly readable, it is cheap to fit and
to regularise, and it establishes how much of the signal in this dataset is linearly separable.
Because L2 regularisation penalises coefficients of differently-scaled features unevenly,
the pipeline standardises all features before fitting.

**Random Forest** is an ensemble of decision trees, each grown on a bootstrap sample with a random
subset of features considered at every split, with predictions averaged across the ensemble
(Breiman, 2001). It was chosen for three reasons. It captures interactions between features — the
effect of a reminder depends on how far ahead the appointment was booked, which a linear model
cannot represent without an explicit interaction term. It requires no feature scaling. And it
copes directly with the 81 sparse one-hot neighbourhood columns that make up most of the feature
matrix. A further practical advantage is that tree ensembles admit the exact and fast TreeSHAP
algorithm, which supports the explanation layer of the system.

### 2.3 Handling class imbalance

Only 20.5% of training appointments are no-shows. Trained without correction, both classifiers
converge on the degenerate but locally optimal strategy of predicting attendance for everyone:
this is 80% accurate and identifies not a single no-show. Two standard corrections were compared.

**Cost-sensitive learning** (`class_weight="balanced"`) leaves the data untouched and instead
reweights the training loss in inverse proportion to class frequency, so that each of the fewer
no-show examples contributes proportionally more to the objective.

**SMOTE**, the Synthetic Minority Over-sampling Technique (Chawla et al., 2002), balances the
classes by generating new minority examples, each interpolated along the line segment joining a
minority point to one of its *k* nearest minority neighbours. Unlike naive duplication, this
places genuinely new points in the minority region rather than reinforcing existing ones.

The methodological point here matters more than the choice between the two. SMOTE is implemented
as a step *inside* the model pipeline, not as a preprocessing step applied to the dataset. When
the pipeline is refitted on each cross-validation fold, SMOTE therefore resamples only that
fold's training portion and never the portion being scored. Oversampling before splitting is a
common and serious error: synthetic points interpolated from a given patient's record would be
distributed across both sides of the split, so the validation set would contain near-copies of
training examples and every score would be optimistically biased.

### 2.4 Pipelines

Each model is assembled as a single `imblearn` pipeline object chaining preprocessing, optional
resampling and the classifier. This is not merely an organisational convenience: it is what makes
cross-validation and hyperparameter search honest, since the entire chain is refitted from scratch
inside every fold. It also means the fitted artefact saved for the dashboard carries its own
preprocessing, so a single appointment can be scored without reproducing any transformation by
hand.

---

## 3. Experimental setup

### 3.1 Data and preparation

The dataset is *Medical Appointment No Shows* (Hoppen, 2016), 110,527 appointments at public
clinics in Vitória, Brazil, scheduled between 29 April and 8 June 2016. Cleaning removed one
record with a negative age, five appointments dated before they were booked, and 618 duplicate
bookings identical in every field except the appointment identifier, leaving **109,903
appointments** of which 20.19% are no-shows.

Feature engineering produced **106 numeric columns** with no missing values: lead time in days,
hour of booking, age and age group, appointment weekday, sex, welfare enrolment, four chronic
condition flags, reminder status, 81 one-hot neighbourhood columns, and three patient history
features (prior appointments, prior no-shows and prior no-show rate). The history features are
computed over the patient's appointments on *strictly earlier dates only*, so that neither the
current outcome nor any later one can leak into the prediction.

### 3.2 Train and test split

The data is split **chronologically**, not at random: training covers 29 April to 1 June 2016
(**87,977 appointments**, 20.5% no-shows) and testing covers 2 to 8 June 2016 (**21,926
appointments**, 18.5% no-shows), approximately an 80/20 division. The cut falls on a date
boundary, so every test appointment is strictly later than every training appointment.

This mirrors the way the system would be deployed, where a model fitted on past appointments
scores future ones. A random split would be both easier and dishonest: it would allow the model to
learn from appointments occurring after the ones it predicts, and it would scatter a single
patient's visit history across the two sets. The modest difference in base rate between the two
periods (20.5% against 18.5%) is a genuine property of the data and is one reason test performance
should not be expected to match cross-validation performance exactly.

### 3.3 Model selection protocol

All model selection used **3-fold stratified cross-validation on the training set only**, scored
on F1 for the no-show class. The test week was not consulted at any point during imbalance
comparison, hyperparameter search or threshold selection.

Scoring the search on F1 rather than accuracy is essential. An accuracy-driven search would select
whichever configuration most closely approximates the majority-class rule, since that is already
80% correct. Grid search covered the regularisation strength `C` over {0.01, 0.1, 1, 10} for
Logistic Regression, and `max_depth` over {8, 16, unlimited} crossed with `min_samples_leaf` over
{10, 50} for the Random Forest. The forest was searched with 150 trees for tractability and
refitted with 300 at the chosen settings.

### 3.4 Evaluation metrics

Because the positive class is the minority and the costly one, **recall and F1 for the no-show
class are the primary metrics**. Precision is reported alongside them, since it determines how
many reminder calls are wasted. ROC-AUC is reported as a threshold-independent measure of how well
each model ranks appointments by risk. Accuracy is reported only to demonstrate how misleading it
is here.

### 3.5 Reproducibility

All random state is fixed at 42, the feature column set and order are fixed in code, and the
cleaning and splitting steps are deterministic. Experiments ran under Python 3.13 with
scikit-learn 1.10 (Pedregosa et al., 2011), imbalanced-learn 0.14 (Lemaître et al., 2017) and
pandas 3.1. The full run is reproducible end to end from `notebooks/02_modelling.ipynb`.

---

## 4. Results

### 4.1 Class imbalance comparison

Cross-validated F1 on the training set for each combination of model and imbalance strategy:

| CV F1 (training, 3-fold) | No correction | `class_weight="balanced"` | SMOTE |
|---|---|---|---|
| Logistic Regression | 0.062 | 0.420 | **0.423** |
| Random Forest | 0.000 | **0.457** | 0.378 |

The uncorrected column confirms the concern in Section 2.3 rather than merely illustrating it. The
uncorrected Random Forest scores an F1 of 0.0002, meaning that across nearly 88,000 training
appointments it almost never predicts a no-show at all, while remaining about 80% accurate.
Correcting for imbalance is therefore not a refinement but a precondition for the task.

The two corrections behave differently across the two models. For Logistic Regression they are
within 0.003 of each other, which is inside the fold-to-fold variation and effectively a tie. For
the Random Forest, cost-sensitive weighting is clearly better than SMOTE (0.457 against 0.378).
A plausible explanation is that interpolating synthetic points across 81 sparse binary
neighbourhood columns produces examples in regions of feature space that no real patient occupies,
which the trees then partition on; reweighting the loss introduces no such artefacts.

### 4.2 Hyperparameter selection

| Model | Grid searched | Selected | CV F1 |
|---|---|---|---|
| Logistic Regression | `C` ∈ {0.01, 0.1, 1, 10} | `C = 0.1`, SMOTE | 0.423 |
| Random Forest | `max_depth` × `min_samples_leaf` | unlimited depth, `min_samples_leaf = 10`, weighted | 0.461 |

The selected `C = 0.1` indicates fairly strong regularisation, which is consistent with a feature
matrix dominated by 81 sparse neighbourhood indicators, many of them carrying only a handful of
appointments. The forest preferred unlimited depth with a minimum leaf size of 10, relying on leaf
size rather than a depth cap to control overfitting.

### 4.3 Final results on the held-out test week

All four models, scored on 2–8 June 2016 at the default threshold of 0.5:

| Model | Accuracy | Precision | Recall | F1 (no-show) | ROC-AUC |
|---|---|---|---|---|---|
| `MajorityBaseline` | **0.815** | 0.000 | 0.000 | 0.000 | 0.500 |
| `RuleBaseline` (lead time and SMS) | 0.711 | 0.257 | 0.298 | 0.276 | 0.552 |
| Logistic Regression | 0.636 | 0.288 | 0.658 | 0.401 | 0.684 |
| **Random Forest** | 0.603 | 0.290 | **0.792** | **0.424** | **0.737** |

Corresponding confusion matrices:

| Model | True negatives | False positives | False negatives | True positives |
|---|---|---|---|---|
| `MajorityBaseline` | 17,871 | 0 | 4,055 | 0 |
| `RuleBaseline` | 14,380 | 3,491 | 2,845 | 1,210 |
| Logistic Regression | 11,284 | 6,587 | 1,388 | 2,667 |
| Random Forest | 10,005 | 7,866 | 844 | 3,211 |

The Random Forest is the better model on every metric that matters here. It clears the F1 = 0.276
set by the rule baseline, and the gap in recall is the substantive result: it identifies 3,211 of
the 4,055 no-shows (79.2%) where the rule baseline finds 1,210 (29.8%). Its ROC-AUC of 0.737
confirms that the ranking itself is informative and not an artefact of threshold placement. The
margin over Logistic Regression (F1 0.424 against 0.401, recall 0.792 against 0.658) indicates
that a meaningful part of the signal is non-linear or interaction-driven, though the linear model
remains a respectable second.

The single most instructive feature of the table is the inversion of the accuracy column. **The two
best models are the two least accurate.** The majority baseline achieves the highest accuracy in
the study, 0.815, by never flagging anyone, and is worthless. This is the clearest possible
justification for having selected recall and F1 on the minority class as the primary metrics
before any model was trained.

![Precision, recall and F1 for all four models](figures/model_comparison.png)

---

## 5. Threshold analysis

A probability of 0.5 is not a clinical decision; it is simply where a classifier's output is
conventionally cut. The operationally meaningful question is different: given that a clinic can
make a limited number of reminder calls, how many no-shows does each threshold catch, and how many
patients who would have attended anyway are called needlessly?

The precision-recall trade-off was therefore computed across thresholds from 0.05 to 0.95. The
curve was computed **on the training set**. Selecting a threshold by inspecting the test week and
then reporting test performance at that threshold would be a form of evaluating the model on data
used to tune it.

![Precision, recall and F1 across decision thresholds](figures/threshold_curve.png)

Training F1 peaks at **0.55** (F1 = 0.520, against 0.498 at 0.5), and this is the recommended
default for the dashboard slider. Carried over to the unseen test week:

| Random Forest, test week | Precision | Recall | F1 | Appointments flagged | False alarms |
|---|---|---|---|---|---|
| 0.50 (classifier default) | 0.290 | 0.792 | 0.424 | 11,077 | 7,866 |
| **0.55 (recommended)** | 0.313 | 0.657 | 0.424 | 8,525 | 5,859 |
| 0.60 | 0.341 | 0.488 | 0.401 | 5,811 | 3,832 |

The recommendation of 0.55 rests on the first two rows. The two thresholds achieve an identical F1
of 0.424, but 0.55 flags 2,552 fewer appointments and issues 2,007 fewer false alarms. Where two
operating points are equivalent on the summary metric, the one that consumes less of the clinic's
reminder capacity is strictly preferable. The choice remains a policy decision rather than a
statistical one: a clinic with spare capacity could lower the threshold to recover recall, while
one under pressure could raise it and accept fewer catches for cleaner calls. Exposing the slider
makes that trade-off explicit instead of hiding it inside a default.

One discrepancy should be reported rather than smoothed over. The helper
`threshold_for_recall(0.6)` returns 0.60, because 0.60 is the strictest threshold that still
reaches 60% recall *on the training set*. On the test week that same threshold delivers 48.8%.
This is the ordinary degradation from data a parameter was chosen on to data it has not seen,
compounded by the lower no-show base rate in the test period (18.5% against 20.5%). It is a
property of honest threshold selection, not an error: a threshold tuned directly on the test week
would have matched its target exactly and would have meant nothing.

---

## 6. Error analysis

At the recommended threshold of 0.55 the model flags 8,525 of 21,926 test appointments, correctly
identifying 2,666 no-shows and missing 1,389.

Recall broken down by lead time shows where the model's competence ends:

| Lead time | No-shows | Caught | Recall |
|---|---|---|---|
| Same day | 302 | 57 | 0.189 |
| 1–3 days | 700 | 317 | 0.453 |
| 4–7 days | 714 | 416 | 0.583 |
| 8–14 days | 538 | 400 | 0.743 |
| 15–30 days | 1,117 | 922 | 0.825 |
| 30+ days | 684 | 554 | 0.810 |

![Share of no-shows caught, by lead time](figures/recall_by_lead_time.png)

**Performance is almost entirely a function of lead time.** Recall rises monotonically from 18.9%
on same-day bookings to above 80% beyond a fortnight. The failure at the short end is
interpretable rather than mysterious. Only 4.8% of same-day appointments are missed at all, so the
prior is strongly against a no-show; a same-day booking carries no accumulated waiting period for
circumstances to change; and no reminder is sent, removing another discriminating signal. The
model has little to work with and correctly declines to flag these appointments at any useful
threshold.

Comparing the average profile of the no-shows the model missed against those it caught:

| Mean over test-week no-shows | Missed (n = 1,389) | Caught (n = 2,666) |
|---|---|---|
| Lead time (days) | 10.5 | 19.7 |
| Age (years) | 49.5 | 26.7 |
| SMS received | 0.49 | 0.70 |
| Prior no-shows | 0.20 | 0.62 |
| Predicted probability | 0.443 | 0.643 |

The missed cases are coherent as a group: **they are the no-shows that look like attenders.**
Booked at shorter notice, substantially older, and with a markedly cleaner attendance record
(0.20 prior no-shows against 0.62). The model leans heavily on lead time and prior history, so an
older patient with no record of missing appointments who fails to attend one booked last week
presents nothing that distinguishes them in advance. Their mean predicted probability of 0.443
sits just below the 0.55 cut, indicating that the model is not confidently wrong about them so
much as appropriately uncertain.

Two limitations follow. First, the asymmetry is in the data, not the algorithm: whatever causes
someone to miss an appointment booked that morning — transport, a shift change, symptoms
resolving — is simply not recorded in this dataset, and no model fitted to these features will
recover it. Second, the cost of the recall achieved is 5,859 false alarms, patients flagged who
attended regardless. At one reminder call each, this is the operating expense a clinic must be
willing to accept to catch roughly two-thirds of its no-shows, and it is precisely the quantity
the threshold slider governs.

A practical consequence for deployment is that the system is most valuable for appointments booked
more than a week ahead, where recall exceeds 74% and targeted reminders have time to take effect.
For same-day bookings the honest recommendation is not to rely on the model at all.

---

## 7. Conclusion

The system turns an invisible risk into a usable per-appointment signal. The Random Forest reaches
an F1 of 0.424 and a recall of 0.792 for no-shows on a held-out week that was strictly later than
all training data, against 0.276 and 0.298 for a sensible rule-of-thumb baseline and 0.000 for the
majority-class rule. Its ROC-AUC of 0.737 confirms that the ranking carries real information.

Three findings are worth carrying forward. Handling class imbalance is a precondition rather than
an optimisation: uncorrected, the forest effectively never predicts a no-show. Accuracy is
actively misleading on this problem, and the two strongest models are the two least accurate ones.
And the decision threshold is a clinical policy choice rather than a statistical constant, which is
why the system exposes it, defaulting to 0.55 — equal in F1 to the conventional 0.5 but 2,007
fewer wasted calls on the test week.

The main limitation is that performance depends almost entirely on lead time: no-shows booked the
same day remain largely undetectable, because the dataset records nothing about why they occur.
Useful extensions would be features the data does not currently carry — distance to the clinic,
appointment type, weather, or the time of day of the appointment itself — together with
calibration analysis and a prospective evaluation of whether targeted reminders actually reduce
no-shows rather than merely predicting them.

---

## References

Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority
over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.

Hoppen, J. (2016). *Medical appointment no shows* [Data set]. Kaggle.
https://www.kaggle.com/datasets/joniarroba/noshowappointments

Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle
the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*,
18(17), 1–5.

Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine
Learning Research*, 12, 2825–2830.
