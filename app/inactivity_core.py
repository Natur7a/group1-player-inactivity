"""Feature construction and scoring shared by the app and the model export script.

The rules match the study notebook exactly:
* t0 is a device's earliest valid event.
* Features use plays in the observation window [t0, t0 + 120 h).
* The outcome is "inactive" (1) when the device records no play in [t0 + 120 h, t0 + 360 h).
* Seven count, time and score features are log1p-transformed before the model sees them.
"""
from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

OBS = pd.Timedelta(days=5)
FOLLOW = pd.Timedelta(days=10)
HOUR = pd.Timedelta(hours=1)

FEATURES = {
    "play_count": "Plays in the first 120 hours",
    "active_days": "Distinct 24-hour periods with at least one play (1 to 5)",
    "recency_h": "Hours from the last play to the prediction point",
    "median_gap_min": "Median minutes between plays (blank for a single play)",
    "max_gap_h": "Longest gap between plays in hours (blank for a single play)",
    "late_share": "Share of plays in hours 72 to 120, the last two days",
    "score_mean": "Mean score",
    "score_max": "Highest score",
    "score_sd": "Spread of scores (population standard deviation)",
    "zero_share": "Share of plays that scored zero",
}
COLS = list(FEATURES)
LOG_COLS = ["play_count", "recency_h", "median_gap_min", "max_gap_h",
            "score_mean", "score_max", "score_sd"]

MODEL_PATH = Path(__file__).resolve().parent / "model" / "random_forest.joblib"


def read_events(source) -> pd.DataFrame:
    """Read a raw event CSV with columns device, score and time (Unix seconds).

    Rows with a blank or all-zero device key, or a missing/non-integer time, are dropped,
    as in the study. Non-numeric scores become missing without dropping the play.
    """
    if isinstance(source, (bytes, bytearray)):
        if bytes(source[:2]) == b"\x1f\x8b":
            import gzip
            source = gzip.decompress(source)
        source = io.BytesIO(source)
    raw = pd.read_csv(source, dtype="string", keep_default_na=False,
                      compression="infer" if isinstance(source, (str, Path)) else None)
    raw.columns = [c.strip().lower() for c in raw.columns]
    missing = {"device", "score", "time"} - set(raw.columns)
    if missing:
        raise ValueError("The file needs the columns device, score and time. Missing: "
                         + ", ".join(sorted(missing)))
    key = raw["device"].str.strip()
    seconds = pd.to_numeric(raw["time"], errors="coerce")
    stamp = pd.to_datetime(seconds, unit="s", utc=True, errors="coerce")
    bad_time = stamp.isna() | seconds.mod(1).ne(0).fillna(True)
    score = pd.to_numeric(raw["score"], errors="coerce").astype("float64")
    score = score.where(np.isfinite(score))
    usable = ~(key.eq("") | key.str.fullmatch(r"0+") | bad_time)
    events = pd.DataFrame({"device": key[usable], "at": stamp[usable], "score": score[usable]})
    return events.sort_values(["device", "at"], kind="stable").reset_index(drop=True)


def device_records(events: pd.DataFrame, data_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per device: the ten features, window status and, when known, the outcome.

    data_end is the last moment the log is known to cover. It defaults to the latest event.
    status is "observing" (fewer than 120 hours observed), "scored" (features complete,
    outcome still open) or "outcome known" (the full 360-hour window is covered).
    """
    log = events.sort_values(["device", "at"], kind="stable").copy()
    if data_end is None:
        data_end = log["at"].max()
    start = log.groupby("device", sort=False)["at"].min().rename("t0")
    elapsed = log["at"] - log["device"].map(start)
    in_obs = elapsed.ge(pd.Timedelta(0)) & elapsed.lt(OBS)
    in_outcome = elapsed.ge(OBS) & elapsed.lt(OBS + FOLLOW)
    obs = log.loc[in_obs].copy()
    obs["hour"] = elapsed.loc[in_obs] / HOUR
    obs["day"] = (obs["hour"] // 24).astype(int)
    obs["late"] = obs["hour"].ge(72)
    obs["zero"] = obs["score"].eq(0).astype(float).where(obs["score"].notna())
    g = obs.groupby("device", sort=False)
    obs["gap_min"] = g["at"].diff().dt.total_seconds() / 60
    g = obs.groupby("device", sort=False)
    frame = pd.DataFrame({"t0": start, "predict_at": start + OBS, "closes": start + OBS + FOLLOW})
    frame["play_count"] = g.size()
    frame["active_days"] = g["day"].nunique()
    span = g["hour"].max()
    frame["recency_h"] = OBS / HOUR - span
    frame["median_gap_min"] = g["gap_min"].median()
    frame["max_gap_h"] = g["gap_min"].max() / 60
    frame["late_share"] = g["late"].mean()
    frame["score_mean"] = g["score"].mean()
    frame["score_max"] = g["score"].max()
    frame["score_sd"] = g["score"].std(ddof=0)
    frame["zero_share"] = g["zero"].mean()
    frame["late_play"] = g["late"].any().astype(int)
    returned = set(log.loc[in_outcome, "device"].unique())
    frame["status"] = np.select(
        [frame["closes"].le(data_end), frame["predict_at"].le(data_end)],
        ["outcome known", "scored"], "observing")
    frame["inactive"] = pd.Series(
        [0 if d in returned else 1 for d in frame.index], index=frame.index, dtype="Int64")
    frame.loc[frame["status"].ne("outcome known") & frame["inactive"].eq(1), "inactive"] = pd.NA
    return frame.sort_values("predict_at", kind="stable")


def predictors(rows: pd.DataFrame) -> pd.DataFrame:
    x = rows[COLS].astype(float).copy()
    for col in LOG_COLS:
        x[col] = np.log1p(x[col])
    return x


@dataclass
class Scorer:
    model: object
    threshold: float
    cutoff: float
    info: dict

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "Scorer":
        bundle = joblib.load(path)
        return cls(bundle["model"], bundle["threshold"], bundle["cutoff"], bundle["info"])

    def score(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Add inactivity probability, alert flag and activity group to device rows."""
        out = rows.copy()
        ready = out["status"].ne("observing")
        prob = pd.Series(np.nan, index=out.index)
        if ready.any():
            prob[ready] = self.model.predict_proba(predictors(out.loc[ready]))[:, 1]
        out["inactivity_score"] = prob
        out["alert"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
        out.loc[ready, "alert"] = (prob[ready] >= self.threshold).astype(int)
        out["busy_starter"] = out["play_count"].ge(self.cutoff).astype(int)
        return out


def single_device(plays: list[tuple[float, float | None]]) -> pd.DataFrame:
    """Build features for one device from (hours since first play, score) pairs.

    The first play defines hour 0, so the earliest hour given is shifted to zero.
    Plays at or after hour 120 are ignored, as they fall after the prediction point.
    """
    if not plays:
        raise ValueError("Enter at least one play.")
    origin = pd.Timestamp("2026-01-01", tz="UTC")
    hours = np.array([h for h, _ in plays], dtype=float)
    hours = hours - hours.min()
    events = pd.DataFrame({
        "device": "player",
        "at": origin + pd.to_timedelta(np.round(hours * 3600), unit="s"),
        "score": [np.nan if s is None else float(s) for _, s in plays],
    })
    return device_records(events, data_end=origin + OBS)


def summarize(scored: pd.DataFrame) -> dict:
    """Confusion counts and subgroup miss rates for devices whose outcome is known."""
    known = scored[scored["status"].eq("outcome known")]
    y = known["inactive"].astype(int)
    p = known["alert"].astype(int)
    def counts(mask):
        yy, pp = y[mask], p[mask]
        return {"TN": int(((yy == 0) & (pp == 0)).sum()), "FP": int(((yy == 0) & (pp == 1)).sum()),
                "FN": int(((yy == 1) & (pp == 0)).sum()), "TP": int(((yy == 1) & (pp == 1)).sum())}
    allc = counts(pd.Series(True, index=known.index))
    tn, fp, fn, tp = allc["TN"], allc["FP"], allc["FN"], allc["TP"]
    f1_ret = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) else 0.0
    f1_ina = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    groups = {}
    for name, mask in [("4 or more early plays", known["busy_starter"].eq(1)),
                       ("1 to 3 early plays", known["busy_starter"].eq(0))]:
        c = counts(mask)
        inactive = c["TP"] + c["FN"]
        groups[name] = dict(c, devices=int(mask.sum()), inactive=inactive,
                            miss_rate=(c["FN"] / inactive) if inactive else None)
    return {"devices": len(known), **allc, "macro_f1": (f1_ret + f1_ina) / 2, "groups": groups}


def write_info(path: Path, info: dict) -> None:
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")
