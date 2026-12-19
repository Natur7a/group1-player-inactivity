"""Refit the study's frozen random forest and save it for the application.

The script repeats the notebook's chronological split, fits the validation-selected
random forest (250 trees, minimum leaf size 25, seed 20261214) on the training devices,
and refuses to save unless its test scores equal the study's published test predictions.
It also writes the two sample input files used by the app.

Run from the repository root:  python scripts/export_model.py
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import inactivity_core as core  # noqa: E402

ANALYSIS = ROOT / "analysis"
APP = ROOT / "app"


def time_slice(frame, start=None, stop=None):
    keep = pd.Series(True, index=frame.index)
    if start is not None:
        keep &= frame["predict_at"].ge(start)
    if stop is not None:
        keep &= frame["predict_at"].lt(stop)
    initial = frame.loc[keep]
    return initial if stop is None else initial.loc[initial["closes"].le(stop)]


def main():
    frozen = json.loads((ANALYSIS / "results" / "frozen_decisions.json").read_text(encoding="utf-8"))
    events = core.read_events(ANALYSIS / "data" / "game1_pseudonymized.csv.gz")
    times = events["at"].sort_values()
    assert times.diff().max() < pd.Timedelta(days=1), "The log has a day-scale gap; use coverage segments."
    end = times.max()
    records = core.device_records(events, data_end=end)
    cohort = records[records["status"].eq("outcome known")].copy()
    cohort["inactive"] = cohort["inactive"].astype(int)
    assert len(cohort) == 25_653

    v_start, t_start = (cohort["predict_at"].iloc[math.floor(len(cohort) * f)] for f in (0.6, 0.8))
    train = time_slice(cohort, stop=v_start)
    valid = time_slice(cohort, v_start, t_start)
    test = time_slice(cohort, t_start)
    assert (len(train), len(valid), len(test)) == (15_082, 4_480, 5_131)
    cutoff = float(np.quantile(train["play_count"], 0.75))
    assert cutoff == frozen["training_cutoff"]

    params = frozen["chosen_parameters"]["Random forest"]
    model = Pipeline([
        ("median", SimpleImputer(strategy="median")),
        ("classifier", RandomForestClassifier(n_estimators=250, max_features="sqrt", n_jobs=1,
                                              random_state=frozen["seed"], **params)),
    ])
    model.fit(core.predictors(train), train["inactive"])

    published = pd.read_csv(ANALYSIS / "results" / "test_predictions.csv")
    scores = model.predict_proba(core.predictors(test))[:, 1]
    assert np.array_equal(published["inactive"].to_numpy(), test["inactive"].to_numpy())
    assert np.array_equal(published["early_plays"].to_numpy(), test["play_count"].to_numpy())
    gap = float(np.max(np.abs(scores - published["forest_score"].to_numpy())))
    assert gap < 1e-12, f"Refitted scores differ from the study by {gap}"
    threshold = frozen["thresholds"]["Random forest"]
    assert np.array_equal((scores >= threshold).astype(int), published["forest_flag"].to_numpy())
    print(f"Refitted random forest reproduces all {len(test):,} published test scores (max difference {gap:.1e}).")

    info = {
        "model": "Random forest (validation-selected)",
        "parameters": {"n_estimators": 250, "max_features": "sqrt", **params, "random_state": frozen["seed"]},
        "threshold": threshold,
        "busy_starter_cutoff": cutoff,
        "training_devices": len(train),
        "training_predictions_utc": [str(train["predict_at"].min()), str(train["predict_at"].max())],
        "test_devices": len(test),
        "scikit_learn": sklearn.__version__,
        "exported_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    (APP / "model").mkdir(exist_ok=True)
    joblib.dump({"model": model, "threshold": threshold, "cutoff": cutoff, "info": info},
                APP / "model" / "random_forest.joblib", compress=3)
    core.write_info(APP / "model" / "model_info.json", info)

    # Sample 1: every event of every device first seen in the test period (from five days
    # before the first test prediction). Devices whose 15 days are complete are exactly the
    # 5,131 test devices, so the app reproduces the study's test results. The newest devices
    # stay "scored" or "observing" because the log ends before their outcome window closes.
    raw = pd.read_csv(ANALYSIS / "data" / "game1_pseudonymized.csv.gz", dtype="string", keep_default_na=False)
    newer = set(records.index[records["t0"].ge(t_start - core.OBS)])
    assert set(test.index) <= newer
    test_rows = raw[raw["device"].isin(newer)]
    (APP / "samples").mkdir(exist_ok=True)
    test_rows.to_csv(APP / "samples" / "test_period_events.csv", index=False)

    # Sample 2: a live snapshot. Events of the same devices recorded before 1 March 2016,
    # so some devices are still being observed, some can be scored and some have known outcomes.
    snapshot = int(pd.Timestamp("2016-03-01", tz="UTC").timestamp())
    early = test_rows[test_rows["time"].astype(int) < snapshot]
    early.to_csv(APP / "samples" / "snapshot_2016-03-01.csv", index=False)

    check = core.Scorer.load().score(core.device_records(core.read_events(APP / "samples" / "test_period_events.csv")))
    summary = core.summarize(check)
    assert summary["devices"] == 5131 and (summary["TN"], summary["FP"], summary["FN"], summary["TP"]) == (102, 212, 159, 4658)
    print(f"Sample files written. The app reproduces the test confusion matrix and macro F1 {summary['macro_f1']:.4f}.")


if __name__ == "__main__":
    main()
