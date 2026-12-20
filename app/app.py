"""Player Inactivity Early-Warning app (Group 1, Data Mining).

Run from the repository root:  streamlit run app/app.py
"""
from __future__ import annotations

import math
from pathlib import Path
import zlib

import pandas as pd
import streamlit as st

import inactivity_core as core
import presentation as ui

HERE = Path(__file__).resolve().parent
SAMPLES = {
    "Sample: test period, Jan–May 2016": HERE / "samples" / "test_period_events.csv",
    "Sample: live snapshot on 1 Mar 2016": HERE / "samples" / "snapshot_2016-03-01.csv",
}

EIGHT_ROUNDS = "0, 45\n1, 90\n2, 70\n3, 130\n4, 180\n5, 110\n6, 210\n7, 160\n"
PRESETS = {
    "A few plays, the last on day five": "0, 60\n90, 95\n110, 80",
    "Nine rounds, last at hour 8": EIGHT_ROUNDS + "8, 240",
    "Nine rounds, last at hour 115": EIGHT_ROUNDS + "115, 240",
    "Played once": "0, 75",
    "Burst on day one, then silent": "0, 40\n0.1, 85\n0.2, 30\n0.35, 120\n0.5, 95\n0.7, 160\n0.9, 110",
    "Busy starter who kept playing": "0, 45\n0.2, 90\n0.5, 70\n24, 130\n25, 180\n49, 110\n80, 210\n100, 160\n115, 240",
    "Custom": "",
}

st.set_page_config(page_title="Will they play again? · Group 1", page_icon="🎮", layout="wide")


@st.cache_resource
def scorer() -> core.Scorer:
    return core.Scorer.load()


@st.cache_data(show_spinner="Reading events and building device features…")
def process(content: bytes) -> tuple[pd.DataFrame, pd.Timestamp]:
    events = core.read_events(content)
    if events.empty:
        raise ValueError("The file has no usable events.")
    return scorer().score(core.device_records(events)), events["at"].max()


def parse_log(text: str) -> list[tuple[float, float | None]]:
    plays = []
    for number, line in enumerate(text.strip().splitlines(), 1):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.replace(";", ",").split(",")]
        try:
            hour = float(parts[0])
            score = float(parts[1]) if len(parts) > 1 and parts[1] else None
        except ValueError:
            raise ValueError(f"Line {number} should look like  12.5, 140  (hours since first play, score).")
        if not math.isfinite(hour) or hour < 0:
            raise ValueError(f"Line {number} needs a valid hour of zero or more.")
        if len(parts) > 2 or (score is not None and not math.isfinite(score)):
            raise ValueError(f"Use one hour and one score on line {number}.")
        plays.append((hour, score))
    return plays


def load_example():
    st.session_state.rounds = PRESETS[st.session_state.example]


def tab_one():
    with st.container(key="player"):
        left, right = st.columns([0.45, 0.55], gap="medium")
        with left, st.container(key="editor"):
            ui.section("Player input", "Days 1–5")
            st.selectbox("Start from an example", list(PRESETS), key="example", on_change=load_example)
            if "rounds" not in st.session_state:
                load_example()
            # Changing the height on each edit would reset the widget ID.
            example = PRESETS[st.session_state.example]
            log_height = 202 if len(example.splitlines()) > 5 else 132
            with st.container(key="play_log"):
                log = st.text_area(
                    "Play log", key="rounds", height=log_height, placeholder="0, 60\n90, 95\n110, 80",
                    help="Start at hour 0. The earliest round sets the clock. The model ignores rounds "
                         "at hour 120 or later. You can leave a score blank.")
                if log == PRESETS["A few plays, the last on day five"]:
                    st.caption("One round per line (hour, score). Try adding `30, 70`.")
                else:
                    st.caption("One round per line, in hours since first play, then score.")
                run, reset = st.columns([2.4, 1])
                run.button("Run prediction", type="primary", use_container_width=True)
                reset.button("Reset", on_click=load_example, use_container_width=True)

        with right:
            if not log.strip():
                ui.empty_prediction("Enter at least one round, then run the prediction.")
                return
            try:
                plays = parse_log(log)
                row = scorer().score(core.single_device(plays)).iloc[0]
            except (ValueError, OverflowError) as err:
                ui.empty_prediction(str(err), error=True)
                return
            ui.prediction(row, scorer().threshold, len(plays))

    ui.details(plays, row)


def tab_many():
    with st.container(key="source"):
        ui.section("Player file", "Batch scoring")
        source = st.radio("Data source", ["Upload a CSV", *SAMPLES], horizontal=True,
                          label_visibility="collapsed")
        if source == "Upload a CSV":
            upload = st.file_uploader("Choose a CSV or a gzipped CSV with device, score and time (Unix seconds).",
                                      type=["csv", "gz"])
            if upload is None:
                st.caption("You can also select a sample above to try the full workflow.")
                return
            content = upload.getvalue()
        else:
            content = SAMPLES[source].read_bytes()
            st.caption(f"{SAMPLES[source].name} · Pseudonymized events from Dodge the Mud, Game 1.")
    try:
        scored, data_end = process(content)
    except (OSError, EOFError, zlib.error):
        st.error("The compressed file could not be read. Try the original CSV or a complete gzip file.")
        return
    except ValueError as err:
        st.error(str(err))
        return

    ui.batch_overview(scored, data_end)
    view = st.radio("Show", ["All devices", "Alerts only", "Busy starters only"], horizontal=True)
    table = scored.copy()
    if view == "Alerts only":
        table = table[table["alert"].eq(1)]
    elif view == "Busy starters only":
        table = table[table["busy_starter"].eq(1)]
    out = pd.DataFrame({
        "Device": [d[:11] for d in table.index],
        "Inactivity score": table["inactivity_score"].round(3),
        "Alert": table["alert"].map({1: "Likely inactive", 0: "Likely to return"}),
        "Actual outcome": table["inactive"].map({1: "Inactive", 0: "Returned"}).fillna("Pending"),
        "First play (UTC)": table["t0"].dt.strftime("%Y-%m-%d %H:%M"),
        "Plays (5 days)": table["play_count"],
        "Status": table["status"],
        "Busy starter": table["busy_starter"].map({1: "Yes", 0: "No"}),
    }).sort_values("Inactivity score", ascending=False, na_position="last")
    st.dataframe(out, hide_index=True, use_container_width=True, height=300)
    export = scored.drop(columns=["closes"]).reset_index(names="device")
    st.download_button("Download predictions (CSV)", export.to_csv(index=False).encode(),
                       file_name="inactivity_predictions.csv", mime="text/csv", type="primary")

    ui.accuracy(scored)


ui.header()
one, many, about = st.tabs(["Check one player", "Score a player file", "How the model works"])
with one:
    tab_one()
with many:
    tab_many()
with about:
    ui.model_guide(scorer())
ui.footer()
