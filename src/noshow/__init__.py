"""noshow: medical appointment no-show prediction (CS351 AI, GIKI).

Modules
-------
data        load_raw, clean, time_split        (Shahmeer)
features    build_features                     (Shahmeer)
baselines   MajorityBaseline, RuleBaseline     (Shahmeer)
models      train, save, load                  (Khuzaim)
evaluate    evaluate                           (Khuzaim)
threshold   decision-threshold tuning          (Khuzaim)
explain     explain, explain_row, factor_table (Zuhaib)
demo        make_demo_appointments             (Zuhaib)
"""

__version__ = "0.1.0"
