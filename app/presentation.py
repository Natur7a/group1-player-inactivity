"""Presentation components for the Streamlit app. Keep model logic in inactivity_core."""
from __future__ import annotations

from base64 import b64encode
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import inactivity_core as core

HERE = Path(__file__).resolve().parent
BLUE, INK, LILAC, SLATE = "#3435EA", "#101331", "#E4E5FF", "#505575"


@st.cache_data(show_spinner=False)
def font_styles() -> str:
    # The pinned Streamlit static server serves WOFF2 as plain text.
    faces = []
    for file in sorted((HERE / "fonts").glob("*.woff2")):
        name, weight = file.stem.rsplit("-", 1)
        data = b64encode(file.read_bytes()).decode("ascii")
        faces.append(f"""@font-face {{font-family:'{name}'; font-weight:{weight}; font-display:swap;
            src:url(data:font/woff2;base64,{data}) format('woff2')}}""")
    return "".join(faces)


def header():
    css = (HERE / "theme.css").read_text(encoding="utf-8")
    st.html(f"""<style>{font_styles()}{css}</style>
        <div class="cover">
          <div class="cover-art" aria-hidden="true">
            <span class="spark"></span><span class="spark"></span><span class="spark"></span>
            <img src="app/static/pocket.png" alt="" fetchpriority="high">
          </div>
          <div class="cover-copy">
            <div class="kicker">Group 1 <span>/</span> Data mining</div>
            <h1>Will they <span>play again?</span></h1>
            <p>Use the first <strong>5 days</strong> of play to predict inactivity over the next <strong>10 days</strong>.</p>
          </div>
        </div>""")


def footer():
    st.html("""<div class="credits">
        <span>Group 1 &nbsp; / &nbsp; Player Inactivity Early-Warning</span>
        <span>Dodge the Mud &nbsp; · &nbsp; Game 1</span></div>""")


def section(title: str, details: str = ""):
    st.html(f"""<div class="section"><h2>{title}</h2><span>{details}</span></div>""")


def empty_prediction(message: str, error: bool = False):
    heading = "Check your play log" if error else "Ready for a play log"
    st.html(f"""<div class="result empty" role="status">
        <div class="kicker">Prediction <span>/</span> Days 6–15</div>
        <h2>{heading}</h2><p>{escape(message)}</p></div>""")


def prediction(row, threshold, total_plays):
    score = float(row["inactivity_score"])
    alert, busy, late = bool(row.alert), bool(row.busy_starter), bool(row.late_play)
    verdict = "Likely to go inactive" if alert else "Likely to return"
    label = "Alert" if alert else "No alert"
    if busy and late and not alert:
        title = "Treat this “no alert” with caution."
        note = ("In the test set, the model missed 71 of 84 inactive busy starters "
                "(84.5%) who played on day 4 or 5.")
    elif busy:
        title = "Busy starter (4+ rounds)."
        note = ("The model missed 149 of 988 inactive busy starters (15.1%) "
                "and 10 of 3,829 other inactive players (0.26%) in the test set.")
    elif alert:
        title = "Few early plays."
        note = ("The model flags almost everyone with 1–3 rounds, including "
                "127 of the 128 players in this group who returned in the test set.")
    else:
        title = "Few early plays."
        note = "The model expects at least one round in the next 10 days. Even one round counts as a return."

    ignored = total_plays - int(row.play_count)
    st.html(f"""
        <div class="result {'alert' if alert else 'return'}" role="status">
          <div class="section"><h2>Prediction</h2><span>Days 6–15</span></div>
          <div class="verdict"><span class="flag">{label}</span><h3>{verdict}</h3></div>
          <div>
            <div class="score"><b>{score:.3f}</b> Inactivity score</div>
            <div class="meter" style="--value:{score:.6%};--cut:{threshold:.4%}">
              <div class="fill"></div><div class="marker"><span>{threshold:.3f} cutoff</span></div>
            </div>
            <div class="scale" aria-hidden="true"><span>0.00</span><span>1.00</span></div>
          </div>
          <div class="stats">
            <div>Rounds <b>{int(row.play_count):,}</b></div>
            <div>Active days <b>{int(row.active_days)}</b></div>
            <div>Last 48 hours <b>{'Played' if late else 'No play'}</b></div>
          </div>
          <div class="result-note"><strong>{title}</strong> {note}</div>
        </div>""")
    if ignored:
        st.caption(f"Rounds excluded at or after hour 120 — {ignored:,}.")


def play_chart(plays):
    origin = min(h for h, _ in plays)
    shown = pd.DataFrame({
        "Hour": [round((h - origin) * 3600) / 3600 for h, _ in plays],
        "Score": [s for _, s in plays],
    })
    shown["Status"] = shown.Hour.lt(120).map({True: "Counted", False: "Ignored"})
    end = max(125, float(shown.Hour.max()) * 1.04)
    scale = alt.Scale(domain=[0, end], nice=False)
    band = alt.Chart(pd.DataFrame({"start": [72], "end": [120]})).mark_rect(color=LILAC).encode(
        x=alt.X("start:Q", scale=scale), x2="end:Q")
    rules = alt.Chart(pd.DataFrame({"x": [120]})).mark_rule(color=INK, strokeDash=[5, 4]).encode(x="x:Q")
    # Place unscored rounds at the baseline, with a different shape from true zero scores.
    shown["Points"] = shown["Score"].astype(float).fillna(0)
    dots = alt.Chart(shown).mark_point(filled=True, size=105, stroke="white", strokeWidth=1).encode(
        x=alt.X("Hour:Q", title="Hours since first play", scale=scale,
                axis=alt.Axis(values=[0, 24, 48, 72, 96, 120]) if end <= 145 else alt.Axis(tickCount=6)),
        y=alt.Y("Points:Q", title="Score"),
        color=alt.Color("Status:N", scale=alt.Scale(domain=["Counted", "Ignored"], range=[BLUE, "#8388A3"]),
                        legend=None),
        shape=alt.condition("datum.Score == null", alt.value("cross"), alt.value("circle")),
        tooltip=["Hour:Q", "Score:Q", "Status:N"])
    chart = (band + rules + dots).properties(height=226, background="white").configure_view(
        stroke=None).configure_axis(gridColor="#E4E5F0", labelColor=SLATE, titleColor=INK,
                                    titlePadding=10, labelFontSize=12, labelFont="geist", titleFont="geist")
    st.altair_chart(chart, use_container_width=True, theme=None)
    if shown.Score.isna().any():
        st.caption("Crosses on the baseline mark rounds without scores.")


def details(plays, row):
    with st.container(key="details"):
        section("What the model saw", "Days 1–5")
        left, right = st.columns([1.04, 1], gap="large")
        with left:
            st.html("""<h3 class="subhead">Play timeline</h3>
                <p class="helper">Blue dots count toward the prediction. The shaded area covers
                the last 48 hours. Gray dots fall outside the window.</p>""")
            play_chart(plays)
        with right:
            names = {
                "play_count": "Rounds played", "active_days": "Active days",
                "recency_h": "Hours since last round", "median_gap_min": "Median gap (min)",
                "max_gap_h": "Longest gap (hours)", "late_share": "Rounds in the last 48 hours",
                "score_mean": "Average score", "score_max": "Highest score",
                "score_sd": "Score standard deviation", "zero_share": "Rounds with zero points",
            }
            def value(key):
                val = row[key]
                if pd.isna(val):
                    return "—"
                if key.endswith("_share"):
                    return f"{val:.1%}"
                return f"{val:,.2f}".rstrip("0").rstrip(".")
            rows = "".join(f'<div title="{core.FEATURES[key]}"><dt>{names[key]}</dt><dd>{value(key)}</dd></div>'
                           for key in core.COLS)
            st.html(f'<h3 class="subhead">10 model features</h3><dl class="facts">{rows}</dl>')


def batch_overview(scored, data_end):
    status = scored.status.value_counts()
    counts = [
        ("Devices", len(scored)), ("Still observing", status.get("observing", 0)),
        ("Outcome open", status.get("scored", 0)), ("Known outcomes", status.get("outcome known", 0)),
        ("Inactivity alerts", scored.alert.sum()),
    ]
    tiles = "".join(f"<div><dt>{name}</dt><dd>{count:,}</dd></div>" for name, count in counts)
    st.html(f"""<dl class="metrics">{tiles}</dl>
        <p class="helper">As of {data_end:%d %b %Y at %H:%M} UTC, {scored.alert.count():,} devices
        have 5 days of data for scoring. Evaluation requires 15 days.
        Filters affect the table only. The CSV includes all devices.</p>""")


def miss_rates(scored, groups):
    st.html('<h3 class="subhead">Missed inactivity by activity group</h3>')
    compare = st.radio("Compare groups by", ["Round count", "Late play among busy starters"],
                       horizontal=True, label_visibility="collapsed")
    if compare == "Late play among busy starters":
        inactive = scored.loc[scored.status.eq("outcome known") & scored.inactive.eq(1)
                              & scored.busy_starter.eq(1)]
        groups = {}
        for played, name in [(1, "Played in the last 48 hours"), (0, "No play in the last 48 hours")]:
            alerts = inactive.loc[inactive.late_play.eq(played), "alert"]
            misses = int(alerts.eq(0).sum())
            groups[name] = {"FN": misses, "inactive": len(alerts),
                            "miss_rate": misses / len(alerts) if len(alerts) else None}
    # Use the same labeled scale for both bars, with extra detail for small rates.
    highest = max(group["miss_rate"] or 0 for group in groups.values())
    top = next(limit for limit in [0.05, 0.1, 0.2, 0.5, 1] if limit >= highest)
    bars = ""
    for name, group in groups.items():
        rate = group["miss_rate"]
        display = f"{rate:.2%}" if rate is not None else "N/A"
        bars += f"""<div class="bar">
            <div>{name}<span>{group['FN']:,} of {group['inactive']:,}</span></div>
            <div><div class="track"><div style="width:{(rate or 0)/top:.5%}"></div></div>
            <b>{display}</b></div></div>"""
    st.html(f"""<div class="miss-rates">{bars}
        <div class="axis"><span>0%</span><span>{top:.0%}</span></div></div>
        <p class="helper">Each rate counts missed alerts among devices that went inactive.</p>""")


def accuracy(scored):
    with st.container(key="accuracy"):
        section("How accurate were the alerts?", "Known outcomes")
        sm = core.summarize(scored)
        if sm["devices"] < 30:
            st.info("Accuracy is shown once 30 devices have a full 15 days of coverage.")
            return
        left, right = st.columns(2, gap="large")
        with left:
            st.html(f"""<h3 class="subhead">Confusion matrix</h3>
            <p class="helper">{sm['devices']:,} devices with known outcomes · Macro F1 <b>{sm['macro_f1']:.4f}</b></p>
            <table class="matrix">
              <thead><tr><th></th><th>No alert</th><th>Alert</th></tr></thead>
              <tbody>
                <tr><th scope="row">Returned</th>
                  <td class="hit"><b>{sm['TN']:,}</b>Correct returns</td>
                  <td><b>{sm['FP']:,}</b>False alerts</td></tr>
                <tr><th scope="row">Inactive</th>
                  <td class="miss"><b>{sm['FN']:,}</b>Missed inactivity</td>
                  <td class="hit"><b>{sm['TP']:,}</b>Correct alerts</td></tr>
              </tbody>
            </table>""")
        with right:
            miss_rates(scored, sm["groups"])


def model_guide(model):
    info = model.info
    days = "".join(f"<span>{i}</span>" for i in range(1, 16))
    with st.container(key="guide"):
        section("Five days to predict, ten to check", "Time windows")
        st.html(f"""<div class="days" aria-hidden="true">{days}<b>Predict at 120 h</b></div>
            <div class="windows">
              <div><h3>Days 1–5 · Input</h3>Each device starts at its first play. Only rounds before
              hour 120 contribute to the ten features.</div>
              <div><h3>Days 6–15 · Outcome</h3>One round from hour 120 up to, but excluding, hour 360
              counts as a return. Zero rounds means inactivity. We use this period to check the prediction.</div>
            </div>""")
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="pipeline"):
        section("How scoring works")
        st.html(f"""<ol class="steps">
            <li><strong>Read the log.</strong> Each row has a device key, score and Unix timestamp.
            We skip blank or all-zero keys and invalid times.</li>
            <li><strong>Measure early play.</strong> Count rounds and active days, measure recency,
            gaps and late play, then summarize scores in four ways.</li>
            <li><strong>Predict at day five.</strong> A random forest gives each device a score
            from 0 to 1. A score of {model.threshold:.3f} or higher raises an inactivity alert.</li>
            <li><strong>Check the context.</strong> Busy starters logged at least {model.cutoff:.0f}
            rounds. The model often misses inactivity when they play late.</li></ol>""")
    with right, st.container(key="modelcard"):
        section("Model card")
        params = info["parameters"]
        facts = [
            ("Random forest", f"{params['n_estimators']} trees · Min. leaf size {params['min_samples_leaf']}"),
            ("Alert threshold", f"{model.threshold:.3f}"), ("Busy starter", f"{model.cutoff:.0f}+ rounds · Training 75th percentile"),
            ("Training devices", f"{info['training_devices']:,} · Jan–Sep 2015"), ("Validation macro F1", "0.6632"),
            ("Test devices", f"{info['test_devices']:,} · Jan–May 2016"), ("Test macro F1", "0.6582"),
            ("Play count alone", "0.6101"), ("scikit-learn", info["scikit_learn"]),
        ]
        rows = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in facts)
        st.html(f"""<dl class="facts">{rows}</dl>
            <p class="helper">We chose the model and threshold on validation data before opening the test set.
            The export check reproduces all {info['test_devices']:,} test scores.</p>""")
    st.html("""<div class="limits"><h3>Study limits</h3><p>A device can represent more than one person.
        Ten quiet days may be a break. We tested one game, Dodge the Mud, in 2015–2016.
        Revalidate for other games, check both false alerts and misses across groups, and test whether
        reminders help in a controlled experiment.</p></div>""")
