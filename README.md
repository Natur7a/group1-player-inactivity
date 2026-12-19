# Player Inactivity Early-Warning

**Predicting player inactivity from early gameplay behavior.** Data Mining final project, Group 1.

A web app that reads a mobile game's play log, watches each new device for its first 5 days, and flags the
devices likely to stop playing in the next 10 days. It also shows which players the model tends to miss.

Team: Andreas Raivino Margo, Calvin Wu, Joshua Alexander Larido, Moses Handoyo, Muhammad Sulthan Affan,
Nicholas Anthony Cahyadi.

## Run the app

Python 3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/app.py
```

Then open http://localhost:8501.

The app has three tabs:

| Tab | Input | Output |
|---|---|---|
| **Check one player** | A preset, or your own list of `hours, score` plays | Alert or no alert, inactivity score, activity group, warnings, timeline, the 10 features |
| **Score a player file** | A CSV play log (upload, or one of two bundled samples) | Status and score for every device, a downloadable CSV, and accuracy where outcomes are known |
| **How the model works** | – | Windows, features, model card and limits |

An uploaded log needs the columns `device`, `score` and `time` (Unix seconds), the same layout as the bundled samples. Gzipped CSV also works.

## How it works

- **Data:** *Dodge the Mud*, Game 1 of the Zenodo casual-game logs (Kim, 2016), with device keys pseudonymized.
  153,929 play events from 25,954 devices.
- **Windows:** a device's first play is hour 0. Hours 0–120 are the input. The device counts as inactive if it
  does not play in hours 120–360.
- **Features (10):** play count, active days, hours since last play, median and longest gap, share of plays
  in the last 48 h, mean, max and spread of score, and share of zero scores.
- **Model:** a random forest (250 trees, minimum 25 devices per leaf) with an alert threshold of 0.738.
  Both were chosen on time-ordered validation folds before the test set was opened.
- **Split:** chronological, 60/20/20 by first-play time. Devices whose outcome window overlaps the next split
  were removed.

## Results on the held-out test period (5,131 devices, Jan–May 2016)

| | Value |
|---|---|
| Macro F1, random forest | 0.658 |
| Macro F1, play-count-only benchmark | 0.610 |
| Confusion matrix (TN / FP / FN / TP) | 102 / 212 / 159 / 4,658 |
| Missed inactivity, busy starters (≥ 4 plays in 5 days) | 15.1% (149 of 988) |
| Missed inactivity, everyone else | 0.3% (10 of 3,829) |

Busy starters who also played in their last 48 hours are the blind spot: the model missed 71 of 84
who then went inactive. The app shows this warning with every prediction that falls in that group.

The **Score a player file → Sample: test period** option rebuilds these numbers from raw events inside the app.

## Repository layout

```
app/
  app.py                 Streamlit interface
  inactivity_core.py     event parsing, feature building, scoring, evaluation
  model/                 trained pipeline (joblib) and model_info.json
  samples/               two sample play logs for the batch tab
scripts/
  export_model.py        refits the model from the study data and checks it matches the study
analysis/                the full study: notebook, report, results tables and figures
.streamlit/config.toml   app theme
```

To retrain the model and regenerate the samples:

```bash
python scripts/export_model.py
```

The script stops with an error if the refit model's test predictions differ from the study's.

## Data and license

Event data: Seungwook Kim (2016), *Churn prediction (rawdata), v1*, Zenodo, https://doi.org/10.5281/zenodo.166035,
licensed CC BY 4.0. Only `rawdata_game1.csv` is used. Device identifiers in this repository are pseudonymized. Use the predictions to plan
outreach and test it, not to make decisions about individual players.
