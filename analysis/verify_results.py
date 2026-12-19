"""Check the released Game 1 tables without pandas or scikit-learn.

Run with Python 3.12. Independently reconstruct the chronological cohort using
integer seconds, then recompute classification metrics from the exported scores.
No model is fitted and no outputs are modified.
"""
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import groupby
from math import isclose
from pathlib import Path
from statistics import quantiles
from zipfile import ZipFile
import csv
import gzip
import io
import json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DAY = 86400
CODES = {
    "Logistic regression": "lr", "Gaussian naive Bayes": "nb",
    "Decision tree": "tree", "Random forest": "forest",
    "Histogram gradient boosting": "boost", "Count-only logistic": "count",
    "Majority dummy": "dummy",
}

def read_table(name):
    with (OUT / "tables" / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))

def same(value, expected):
    if expected is None:
        assert value == "", f"Expected an undefined rate, found {value}"
    else:
        assert isclose(float(value), expected, rel_tol=1e-12, abs_tol=1e-12), (value, expected)

def ratio(numerator, denominator):
    return numerator / denominator if denominator else None

def reconstruct():
    content = gzip.decompress((ROOT / "data" / "game1_pseudonymized.csv.gz").read_bytes())
    assert sha256(content).hexdigest() == "190934732b068723976af01f0b04749223f97c4ea47935deb90bde0f08cadccd"
    events, times, exact = defaultdict(list), [], Counter()
    bad = n = 0
    for key, score, t in list(csv.reader(io.StringIO(content.decode("utf-8"))))[1:]:
        n += 1
        if not key.strip().strip("0"):
            bad += 1
            continue
        times.append(int(t))
        events[key].append(int(t))
        exact[key, int(t), int(score)] += 1
    times.sort()
    end = times[-1]
    assert max(b-a for a,b in zip(times, times[1:])) < DAY
    checks = {r["check"]: r["value"] for r in read_table("data_audit")}
    for check, actual in [("Source rows", n), ("Excluded rows", bad),
                          ("Usable device keys", len(events)), ("Usable events", len(times)),
                          ("Extra exact copies retained", len(times)-len(exact))]:
        same(checks[check], actual)
    cohort = []
    for key, plays in events.items():
        start = min(plays)
        if start + 15*DAY > end:
            continue
        prediction = start + 5*DAY
        early = sum(t < prediction for t in plays)
        late = int(any(start + 3*DAY <= t < prediction for t in plays))
        inactive = int(all(t < prediction or t >= start+15*DAY for t in plays))
        cohort.append((prediction, key, early, late, inactive))
    cohort.sort()
    val_from, test_from = (cohort[len(cohort)*num//5][0] for num in (3,4))
    train = [r for r in cohort if r[0] + 10*DAY <= val_from]
    validation = [r for r in cohort if val_from <= r[0] and r[0] + 10*DAY <= test_from]
    test = [r for r in cohort if r[0] >= test_from]
    cutoff = quantiles([r[2] for r in train], n=4, method="inclusive")[2]
    for rows, item in zip([train, validation, test], read_table("partitions"), strict=True):
        same(item["devices"], len(rows))
        same(item["return"], sum(1-r[4] for r in rows))
        same(item["inactive"], sum(r[4] for r in rows))
        same(item["at_cutoff"], sum(r[2] == cutoff for r in rows))
        same(item["high_devices"], sum(r[2] >= cutoff for r in rows))
        assert datetime.fromisoformat(item["first_prediction_utc"]).timestamp() == rows[0][0]
        assert datetime.fromisoformat(item["last_prediction_utc"]).timestamp() == rows[-1][0]
    assert train[-1][0] + 10*DAY <= validation[0][0]
    assert validation[-1][0] + 10*DAY <= test[0][0]
    print(f"Reconstructed {len(cohort):,} eligible devices and {len(test):,} test records.")
    return test, cutoff

def ap_from_ties(pairs):
    ranked = sorted(pairs, reverse=True)
    positives = sum(label for score, label in ranked)
    tp = total = 0
    ap = 0.0
    for _, block in groupby(ranked, key=lambda pair: pair[0]):
        tied = list(block)
        added = sum(label for _, label in tied)
        tp += added
        total += len(tied)
        ap += (added / positives) * (tp / total)
    return ap

def verify():
    if not __debug__:
        raise RuntimeError("Run this checker with assertions enabled.")
    test, cutoff = reconstruct()
    frozen = json.loads((OUT / "frozen_decisions.json").read_text(encoding="utf-8"))
    same(frozen["training_cutoff"], cutoff)
    full = [r for r in read_table("validation_metrics")
            if r["model"] not in ("Count-only logistic", "Majority dummy")]
    assert frozen["preferred"] == sorted(full, key=lambda r: (-float(r["macro_f1"]), r["model"]))[0]["model"]
    with (OUT / "test_predictions.csv").open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))
    assert len(predictions) == len(test)
    for number, ((stamp, _, count, late, y), item) in enumerate(zip(test, predictions, strict=True), 1):
        day = datetime.fromtimestamp(stamp, tz=timezone.utc).date()
        assert (day - timedelta(days=day.weekday())).isoformat() == item["week_monday_utc"]
        assert [int(item[col]) for col in ("test_row","early_plays","late_play","high_activity","inactive")] == [
            number, count, late, int(count >= cutoff), y]
    groups = {(r["model"], r["group"]): r for r in read_table("activity_groups")}
    results = {r["model"]: r for r in read_table("test_metrics")}
    assert set(results) == set(CODES)
    for name, code in CODES.items():
        reported = results[name]
        threshold = frozen["thresholds"][name]
        same(reported["threshold"], threshold)
        scores, confusion = [], {"High": Counter(), "Other": Counter()}
        for row in predictions:
            y = int(row["inactive"])
            score = float(row[code+"_score"])
            p = int(score >= threshold)
            assert p == int(row[code+"_flag"])
            scores.append((score, y))
            confusion["High" if row["high_activity"] == "1" else "Other"][y, p] += 1
        for group, counts in confusion.items():
            detail = groups[name, group]
            for cell, pair in zip(("TN","FP","FN","TP"), [(0,0),(0,1),(1,0),(1,1)]):
                same(detail[cell], counts[pair])
            same(detail["fnr"], ratio(counts[1,0], counts[1,0]+counts[1,1]))
            same(detail["fpr"], ratio(counts[0,1], counts[0,0]+counts[0,1]))
        cm = confusion["High"] + confusion["Other"]
        tn, fp, fn, tp = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
        for key, value in zip(("TN","FP","FN","TP"), (tn, fp, fn, tp)):
            same(reported[key], value)
        neg_f1 = 2*tn / (2*tn + fp + fn)
        pos_f1 = 2*tp / (2*tp + fp + fn)
        for key, value in {
            "return_precision": ratio(tn, tn+fn), "return_recall": ratio(tn, tn+fp),
            "inactive_precision": ratio(tp, tp+fp), "inactive_recall": ratio(tp, tp+fn),
            "return_f1": neg_f1, "inactive_f1": pos_f1, "macro_f1": (neg_f1+pos_f1)/2,
            "balanced_accuracy": (tn/(tn+fp) + tp/(tp+fn))/2,
            "inactivity_ap": ap_from_ties(scores), "inactive_rate": (tp+fn)/len(test)
        }.items():
            same(reported[key], value)
    with ZipFile(OUT / "Group 1 - Results.xlsx") as workbook:
        assert workbook.testzip() is None
    print("Verified every test label, threshold decision, metric and activity-group confusion matrix.")
    print("All checks passed.")

if __name__ == "__main__":
    verify()
