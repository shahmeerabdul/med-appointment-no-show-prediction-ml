## The Problem

Clinics run on fixed-capacity schedules, but roughly **1 in 5 appointments end in a no-show**. Every miss is a dead slot: idle clinician time, longer queues for patients who actually need care, and lost revenue.

The core issue is that **no-show risk is invisible at scheduling time**. Without a per-appointment signal, clinics fall back to uniform strategies: everyone gets the same reminder, and overbooking is guesswork. Resources get spread evenly instead of targeted where risk is highest.

this ml model treats this as a supervised binary classification problem. Given patient and scheduling features (lead time, age, SMS status, chronic conditions, prior no-show history), it outputs a calibrated **no-show probability** for each appointment, ranks the schedule by risk, and uses **SHAP** to explain what drove each score, so staff can act on predictions instead of guessing.
                                       <img width="666" height="866" alt="image" src="https://github.com/user-attachments/assets/caa0465e-e451-4f03-a98e-3ba6aebdb57c" />
