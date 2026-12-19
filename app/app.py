"""Player Inactivity Early-Warning app (Group 1, Data Mining).

Run from the repository root:  streamlit run app/app.py
"""
from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import inactivity_core as core

HERE = Path(__file__).resolve().parent
SAMPLES = {
    "Sample: test period, Jan–May 2016 (outcomes known)": HERE / "samples" / "test_period_events.csv",
    "Sample: live snapshot on 1 Mar 2016": HERE / "samples" / "snapshot_2016-03-01.csv",
}
TEAL, ORANGE, SLATE, RUST, INK = "#0E7C7B", "#D97A1E", "#2E4A5C", "#B04A32", "#16262B"

PRESETS = {
    "Played once": "0, 75",
    "Burst on day one, then silent": "0, 40\n0.1, 85\n0.2, 30\n0.35, 120\n0.5, 95\n0.7, 160\n0.9, 110",
    "Busy starter who kept playing": "0, 45\n0.2, 90\n0.5, 70\n24, 130\n25, 180\n49, 110\n80, 210\n100, 160\n115, 240",
    "A few plays, the last on day five": "0, 60\n90, 95\n110, 80",
    "Custom": "",
}

st.set_page_config(page_title="Player Inactivity Early-Warning", page_icon="🎮", layout="wide")
st.markdown("""
<style>
  .block-container {padding-top: 2.2rem; max-width: 1280px;}
  h1 {color: #0B4547; font-size: 2.1rem !important; margin-bottom: 0 !important;}
  .verdict {border-radius: 12px; padding: 18px 22px; color: white; margin-bottom: 12px;}
  .verdict .big {font-size: 1.9rem; font-weight: 700; line-height: 1.2;}
  .verdict .small {font-size: 1.0rem; opacity: .92;}
  .note {background: #EAF3F1; border-radius: 10px; padding: 12px 16px; margin: 8px 0; color: #16262B;}
  .note.warn {background: #FBEBDD;}
  .cm {display: grid; grid-template-columns: 150px 1fr 1fr; gap: 8px; align-items: stretch;}
  .cm div {border-radius: 10px; padding: 12px; text-align: center;}
  .cm .h {color: #5E7178; font-weight: 600; text-align: center; padding: 6px;}
  .cm .r {color: #5E7178; font-weight: 600; text-align: left; display: flex; align-items: center;}
  .cm .c {color: white;}
  .cm .c b {font-size: 1.7rem; display: block;}
</style>
""", unsafe_allow_html=True)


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
        if hour < 0:
            raise ValueError(f"Line {number}: hours cannot be negative.")
        plays.append((hour, score))
    return plays


S = scorer()
st.title("Player Inactivity Early-Warning")
st.caption(
    "Group 1 · Data Mining · Uses a player's first five days in *Dodge the Mud* (Game 1) to predict "
    f"whether the device records **no play in the next ten days**. Model: random forest, alert when "
    f"the inactivity score is at least {S.threshold:.3f}.")

one, many, about = st.tabs(["Check one player", "Score a player file", "How the model works"])

# --------------------------------------------------------------------------------------
def tab_one():
    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        st.subheader("1 · Enter the first five days of play")
        preset = st.selectbox("Start from an example", list(PRESETS), index=0)
        log_text = st.text_area(
            "Play log: one play per line as  hours since first play, score",
            value=PRESETS[preset], height=230, key=f"log_{preset}",
            help="Hour 0 is the first play. Plays at hour 120 or later are after the prediction point "
                 "and are ignored.")
        st.caption("The prediction is made at hour 120, the end of day five.")
    with right:
        st.subheader("2 · Prediction")
        try:
            plays = parse_log(log_text)
            row = S.score(core.single_device(plays)).iloc[0]
        except ValueError as err:
            st.warning(str(err) if log_text.strip() else "Enter at least one play to get a prediction.")
            return
        risk, alert = float(row["inactivity_score"]), int(row["alert"])
        busy, late = int(row["busy_starter"]), int(row["late_play"])
        if alert:
            st.markdown(f"""<div class="verdict" style="background:{RUST}">
              <div class="small">Inactivity score {risk:.3f} ≥ threshold {S.threshold:.3f}</div>
              <div class="big">Alert: likely to go inactive</div>
              <div class="small">The model expects no play in the next 10 days.</div></div>""",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class="verdict" style="background:{TEAL}">
              <div class="small">Inactivity score {risk:.3f} &lt; threshold {S.threshold:.3f}</div>
              <div class="big">No alert: likely to return</div>
              <div class="small">The model expects at least one play in the next 10 days.</div></div>""",
                        unsafe_allow_html=True)
        group = "Busy starter (4 or more plays in five days)" if busy else "1 to 3 plays in five days"
        st.markdown(f"**Activity group:** {group}  ·  **Played in the last 48 hours:** {'yes' if late else 'no'}")
        if busy and not alert and late:
            st.markdown('<div class="note warn"><b>Treat this “no alert” with caution.</b> In the test set, '
                        'busy starters who played in the last 48 hours were the hardest case: the model missed '
                        '71 of the 84 who went inactive (84.5%).</div>', unsafe_allow_html=True)
        elif busy:
            st.markdown('<div class="note warn"><b>Busy starters are missed more often.</b> In the test set, '
                        'the model missed 15.1% of busy starters who went inactive (149 of 988), compared '
                        'with 0.3% of other players.</div>', unsafe_allow_html=True)
        elif alert:
            st.markdown('<div class="note">For players with 1 to 3 early plays the model raises an alert '
                        'for almost everyone. In the test set it also flagged 127 of the 128 who came back, '
                        'so an alert here is not strong evidence on its own.</div>', unsafe_allow_html=True)

    st.subheader("3 · What the model saw")
    c1, c2 = st.columns([1.15, 0.85], gap="large")
    with c1:
        shown = pd.DataFrame({"hour": [h - min(p[0] for p in plays) for h, _ in plays],
                              "score": [s for _, s in plays]})
        shown["window"] = shown["hour"].lt(120).map({True: "Counted (before hour 120)",
                                                     False: "Ignored (after prediction)"})
        band = alt.Chart(pd.DataFrame({"start": [72], "end": [120]})).mark_rect(
            color="#EAF3F1").encode(x="start:Q", x2="end:Q")
        dots = alt.Chart(shown).mark_circle(size=140, opacity=0.9).encode(
            x=alt.X("hour:Q", title="Hours since first play", scale=alt.Scale(domain=[0, 125])),
            y=alt.Y("score:Q", title="Score"),
            color=alt.Color("window:N", scale=alt.Scale(
                domain=["Counted (before hour 120)", "Ignored (after prediction)"], range=[TEAL, "#B8C4C8"]),
                legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["hour", "score"])
        rule = alt.Chart(pd.DataFrame({"x": [120]})).mark_rule(color=RUST, strokeDash=[6, 4]).encode(x="x:Q")
        st.altair_chart((band + dots + rule).properties(
            height=260, title="Plays in the five-day window (shaded: last 48 hours)"), use_container_width=True)
    with c2:
        feats = pd.DataFrame({
            "Feature": list(core.FEATURES.values()),
            "Value": [row[c] for c in core.COLS],
        })
        feats["Value"] = feats["Value"].map(lambda v: "—" if pd.isna(v) else f"{v:,.2f}".rstrip("0").rstrip("."))
        st.dataframe(feats, hide_index=True, use_container_width=True, height=388)

# --------------------------------------------------------------------------------------
def tab_many():
    st.subheader("1 · Choose a raw event file")
    source = st.radio("Data source", ["Upload a CSV"] + list(SAMPLES), horizontal=True,
                      label_visibility="collapsed")
    content = None
    if source == "Upload a CSV":
        upload = st.file_uploader("CSV with the columns device, score and time (Unix seconds). "
                                  "Gzip-compressed files are accepted.", type=["csv", "gz"])
        if upload is not None:
            content = upload.getvalue()
    else:
        content = SAMPLES[source].read_bytes()
        st.caption(f"`{SAMPLES[source].name}` · pseudonymized Game 1 events from the public Zenodo release.")
    if content is None:
        st.info("Upload a file or pick one of the samples to score every device in it.")
        return
    try:
        scored, data_end = process(content)
    except ValueError as err:
        st.error(str(err))
        return

    st.subheader("2 · Predictions for every device")
    status = scored["status"].value_counts()
    m = st.columns(5)
    m[0].metric("Devices", f"{len(scored):,}")
    m[1].metric("Still observing (< 5 days)", f"{status.get('observing', 0):,}")
    m[2].metric("Scored, outcome open", f"{status.get('scored', 0):,}")
    m[3].metric("Outcome known", f"{status.get('outcome known', 0):,}")
    m[4].metric("Inactivity alerts", f"{int(scored['alert'].fillna(0).sum()):,}")
    st.caption(f"Latest event in the file: {data_end:%Y-%m-%d %H:%M} UTC. "
               "A device is scored once its first five days are complete and gets a known outcome once all 15 days are covered.")

    view = st.radio("Show", ["All devices", "Alerts only", "Busy starters only"], horizontal=True)
    table = scored.copy()
    if view == "Alerts only":
        table = table[table["alert"].eq(1)]
    elif view == "Busy starters only":
        table = table[table["busy_starter"].eq(1)]
    out = pd.DataFrame({
        "Device": [d[:11] for d in table.index],
        "First play (UTC)": table["t0"].dt.strftime("%Y-%m-%d %H:%M"),
        "Plays (5 days)": table["play_count"],
        "Status": table["status"],
        "Inactivity score": table["inactivity_score"].round(3),
        "Alert": table["alert"].map({1: "Likely inactive", 0: "Likely to return"}),
        "Busy starter": table["busy_starter"].map({1: "Yes", 0: "No"}),
        "Actual outcome": table["inactive"].map({1: "Inactive", 0: "Returned"}).fillna("Pending"),
    }).sort_values("Inactivity score", ascending=False, na_position="last")
    st.dataframe(out, hide_index=True, use_container_width=True, height=300)
    export = scored.drop(columns=["closes"]).reset_index(names="device")
    st.download_button("Download predictions (CSV)", export.to_csv(index=False).encode(),
                       file_name="inactivity_predictions.csv", mime="text/csv")

    known = scored[scored["status"].eq("outcome known")]
    st.subheader("3 · How accurate were the alerts?")
    if len(known) < 30:
        st.info("Fewer than 30 devices have a known 15-day outcome, so accuracy is not shown.")
    else:
        sm = core.summarize(scored)
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            st.markdown(f"**{sm['devices']:,} devices with known outcomes** · macro F1 **{sm['macro_f1']:.4f}**")
            st.markdown(f"""<div class="cm">
              <div></div><div class="h">Predicted return</div><div class="h">Predicted inactive</div>
              <div class="r">Returned</div>
              <div class="c" style="background:{TEAL}"><b>{sm['TN']:,}</b>correct returns</div>
              <div class="c" style="background:{RUST}"><b>{sm['FP']:,}</b>false alerts</div>
              <div class="r">Went inactive</div>
              <div class="c" style="background:{ORANGE}"><b>{sm['FN']:,}</b>missed inactivity</div>
              <div class="c" style="background:{SLATE}"><b>{sm['TP']:,}</b>correct alerts</div>
            </div>""", unsafe_allow_html=True)
        with c2:
            g = pd.DataFrame([{"Group": k, "Missed": v["FN"], "Inactive": v["inactive"],
                               "Miss rate": v["miss_rate"]} for k, v in sm["groups"].items()])
            bars = alt.Chart(g).mark_bar(cornerRadiusEnd=4).encode(
                y=alt.Y("Group:N", title=None, sort=None, axis=alt.Axis(labelLimit=220, labelFontSize=13)),
                x=alt.X("Miss rate:Q", title="Share of inactive devices the model missed",
                        axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, max(0.05, float(g["Miss rate"].max() or 0) * 1.3)])),
                color=alt.Color("Group:N", scale=alt.Scale(domain=list(g["Group"]), range=[ORANGE, SLATE]),
                                legend=None),
                tooltip=["Group", "Missed", "Inactive", alt.Tooltip("Miss rate:Q", format=".2%")])
            text = bars.mark_text(align="left", dx=6, fontSize=13).encode(
                text=alt.Text("Miss rate:Q", format=".2%"), color=alt.value(INK))
            st.altair_chart((bars + text).properties(height=170, title="Missed inactivity by activity group"),
                            use_container_width=True)
            st.caption("Busy starters went inactive less often, but when they did, the model missed them far more often.")

# --------------------------------------------------------------------------------------
def tab_about():
    c1, c2 = st.columns([1.1, 0.9], gap="large")
    with c1:
        st.subheader("How a prediction is made")
        st.markdown("""
1. **Read events.** Each row is one play: a pseudonymized device key, a score and a Unix timestamp.
   Rows with a blank or all-zero device key or an invalid time are dropped.
2. **Fix the window.** A device's first play is hour 0. Plays in hours 0–120 (five days) are the input.
3. **Build ten features.** Play count, active days, hours since the last play, median and longest gap,
   share of plays in the last 48 hours, and four score summaries.
4. **Score.** The random forest returns an inactivity score between 0 and 1.
5. **Decide.** A score of at least the threshold raises an alert: no play expected in hours 120–360.
6. **Add context.** The app flags busy starters (4+ plays), the group the model misses most.
""")
        st.subheader("Use it responsibly")
        st.markdown("""
- A device is not necessarily one person, and ten quiet days do not prove a player has quit.
- The model was trained and tested on one historical game (2015–2016). Re-test it before relying on it for another game.
- Check missed inactivity **and** false alerts by activity group, not overall accuracy alone.
- An alert is a prediction, not a cause. Test any retention action in a controlled experiment.
""")
    with c2:
        st.subheader("Model card")
        info = S.info
        card = pd.DataFrame([
            ("Model", "Random forest, 250 trees, minimum leaf size 25"),
            ("Chosen by", "Validation macro F1 0.6632, before the test set was opened"),
            ("Alert threshold", f"{S.threshold:.3f}"),
            ("Busy-starter cutoff", f"{S.cutoff:.0f} or more plays (training 75th percentile)"),
            ("Training devices", f"{info['training_devices']:,} (Jan–Sep 2015)"),
            ("Test devices", f"{info['test_devices']:,} (Jan–May 2016)"),
            ("Test macro F1", "0.6582 (play count alone: 0.6101)"),
            ("scikit-learn", info["scikit_learn"]),
        ], columns=["Item", "Value"])
        st.dataframe(card, hide_index=True, use_container_width=True, height=320)
        st.caption("The exported model reproduces all 5,131 test scores from the study notebook "
                   "(scripts/export_model.py checks this).")


with one:
    tab_one()
with many:
    tab_many()
with about:
    tab_about()
