# Data

We use the Kaggle dataset **"Medical Appointment No Shows"** (Joni Hoppen, 2016):
110,527 appointments in Vitória, Brazil, about 20% of them no-shows.

The dataset is **not** stored in this repository (`data/raw/` is gitignored).
Each team member downloads it locally.

## Download

**Option A: browser**

1. Sign in to Kaggle and open <https://www.kaggle.com/datasets/joniarroba/noshowappointments>.
2. Click **Download** and unzip the archive.
3. Move `KaggleV2-May-2016.csv` to `data/raw/`.

**Option B: Kaggle CLI** (needs your own Kaggle API credentials set up locally; never commit them)

```bash
pip install kaggle
kaggle datasets download -d joniarroba/noshowappointments -p data/raw --unzip
```

The expected path is:

```
data/raw/KaggleV2-May-2016.csv
```

## Columns (original names, typos included)

| Column | Meaning |
|---|---|
| PatientId | Patient identifier |
| AppointmentID | Appointment identifier |
| Gender | `F` / `M` |
| ScheduledDay | When the appointment was booked (date **and** time) |
| AppointmentDay | Date of the appointment (date only, time is always 00:00) |
| Age | Age in years (contains a few invalid negative values) |
| Neighbourhood | Location of the clinic (81 distinct values) |
| Scholarship | Enrolled in the *Bolsa Família* welfare programme (0/1) |
| Hipertension | Hypertension (0/1), sic |
| Diabetes | Diabetes (0/1) |
| Alcoholism | Alcoholism (0/1) |
| Handcap | Handicap level (0–4), sic |
| SMS_received | At least one SMS reminder sent (0/1) |
| No-show | `Yes` = the patient did **not** attend; `No` = attended |

`noshow.data.load_raw` renames these to snake_case and fixes the typos
(`hypertension`, `handicap`).
