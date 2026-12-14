# Demo script and slide outline

*Draft by Zuhaib for the team to edit. About 12 minutes in total, one third each. The slide deck itself is a shared Claude artifact (ask Zuhaib for the link); below is its outline.*

## Before the demo

- [ ] `git pull` on `main`, `pip install -r requirements.txt && pip install -e .`
- [ ] `pytest` passes locally and the GitHub Actions run on `main` is green (final integration test)
- [ ] `data/raw/KaggleV2-May-2016.csv` and `models/rf.joblib`, `models/logreg.joblib` present
- [ ] `streamlit run app/streamlit_app.py` opened once beforehand, so the data is cached and loads instantly
- [ ] Backup: screenshots in `reports/figures/`, and `NOSHOW_DEMO=1 streamlit run app/streamlit_app.py` if the data is unavailable

## Slides

| # | Slide | Speaker |
|---|---|---|
| 1 | Title, team, roles | All |
| 2 | The problem: 1 in 5 appointments missed; risk invisible at booking time | Shahmeer |
| 3 | Data: 110,527 appointments, cleaning, chronological split | Shahmeer |
| 4 | EDA: lead time, the SMS Simpson's paradox, history | Shahmeer |
| 5 | Baselines: why accuracy misleads (majority baseline 81.5%, F1 = 0) | Shahmeer |
| 6 | Models: logistic regression vs random forest; class imbalance (weights vs SMOTE) | Khuzaim |
| 7 | Results table: random forest F1 0.424, recall 0.79 | Khuzaim |
| 8 | Threshold: 0.55 recommended; the trade-off curve | Khuzaim |
| 9 | Error analysis: same-day no-shows are invisible | Khuzaim |
| 10 | Architecture: three layers, shared interface | Zuhaib |
| 11 | Explainability: SHAP, local accuracy, global importance figure | Zuhaib |
| 12 | Live demo (below) | Zuhaib |
| 13 | Engineering: Git workflow, tests | Zuhaib |
| 14 | Conclusion and future work | All |

## Live demo (about 3 minutes)

1. **Open the page.** "This is what a receptionist sees on Monday morning: next week's
   appointments, most likely no-shows first."
2. **Metrics row.** "At the default threshold of 0.55 we flag [N] appointments. [precision]% of
   those really were no-shows, and we catch [recall]% of all no-shows."
3. **Move the slider to 0.45, then 0.65.** "Fewer calls means fewer false alarms but more missed
   no-shows. The clinic picks the point that matches how many calls it can make."
4. **Filter to one day and one neighbourhood.** "A clinic only cares about its own list."
5. **Pick the top appointment.** Read the factors aloud: "Booked [x] days ahead, no SMS
   reminder, missed [y] earlier appointments. Each bar is a real part of the score: they add up
   exactly to it."
6. **Pick a low-risk appointment.** "Same-day booking and a clean history pull the score down."
7. **Model overview tab.** "Across the whole week, lead time and history dominate, which matches
   what the EDA found before any model was trained."
8. **(If asked) Missing model.** Rename `models/rf.joblib` to show the clear error message and
   the demo-mode fallback, then rename it back.
