# Predicting player inactivity from early gameplay behavior

**Group 1 · A comparative study of data mining models**

The study follows newly observed devices in *Dodge the Mud*. It uses five elapsed days of play to predict whether a device will log zero plays in the next ten days. The analysis is at the device level. The source cannot establish a person's identity, permanent departure or the effects of an intervention.

## Start here

| File or folder | Purpose |
| --- | --- |
| `Group 1 - Study Report.pdf` | Eight-page report with methods, results, interpretation and references. |
| `Group 1 - Study Report.docx` | Editable Word version of the report. |
| `Group 1 - Presentation.pptx` | 17-slide presentation of the study, with speaker notes. |
| `Group 1 - Player Inactivity.ipynb` | Executed Jupyter notebook with all analysis code, checks, tables and charts. |
| `Group 1 - Player Inactivity.html` | Offline reading copy. Open each numbered disclosure to see the Python code. |
| `results/Group 1 - Results.xlsx` | Summary and 18 linked detail sheets. The summary links to each worksheet. |
| `results/tables/` and `results/figures/` | Full-precision CSV exports and four PNG charts. |
| `results/test_predictions.csv` | Held-out scores, classification flags, actual labels and activity indicators. |
| `results/frozen_decisions.json` | Model choice, tuned parameters, thresholds, activity cutoff, split times and digests. |
| `results/environment.json` and `requirements.txt` | Analysis versions and pinned dependencies. |
| `data/game1_pseudonymized.csv.gz` | Offline copy of all Game 1 events with usable source identifiers replaced. |
| `verify_results.py` | Independent Python check of cohort construction and recorded results. |

## Main findings

The analysis retained **24,693 devices**, including 5,131 in the final test period. Random forest led validation by just 0.000017 macro F1 over logistic regression. Its test macro F1 was **0.6582**, versus **0.6101** for the count-only model. Gaussian naive Bayes had the largest test point estimate at **0.6638**. The validation choice stayed fixed.

The training 75th percentile was four plays. The selected model missed **149 of 988** inactive devices with at least four early plays and **10 of 3,829** with one to three. The difference was 14.82 percentage points. In the lower-count group it also flagged **127 of 128 returners**. Report pages 6–8 explain the difference between actual inactivity, missed cases and false alerts.

## Run the notebook

Extract the ZIP before opening any files. Keep the notebook, `data` and `results` in the same folder. It is safe to work in an extracted copy. Run all cells in order from a fresh kernel. Close the results workbook first because rerunning replaces generated tables, predictions, charts, the workbook and decision files. The written report and HTML copy document the supplied run.

The tested environment used CPython 3.12.10. After package installation, the included input supports a full offline run. No credentials, external Python modules from the project, or absolute paths are required.

### Windows PowerShell

Open PowerShell in the extracted study folder and run the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab "Group 1 - Player Inactivity.ipynb"
```

### macOS or Linux

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab "Group 1 - Player Inactivity.ipynb"
```

Choose **Restart Kernel and Run All Cells** from the Kernel menu. The last code cell checks saved flags, confusion counts and the workbook. The notebook includes the source verification and pseudonymization code. If the offline file is missing, it first looks for `rawdata_game1.csv` beside the notebook or under `data/` and otherwise tries the two Zenodo download URLs. Set `REFRESH_SOURCE = True` in the first cell to rebuild the offline copy from an original verified CSV.

## Check the supplied results without training

Run `python verify_results.py` from this folder with Python 3.12. It uses only the standard library. It checks the input digest, reconstructs the device windows using integer seconds, verifies the chronological boundaries, matches all 5,131 test labels and independently calculates both classes' metrics, average precision, balanced accuracy, macro F1 and subgroup confusion counts. It leaves the files unchanged. The week-bootstrap intervals and the model fitting procedure are implemented in the notebook.

## Interpret the exports

- `inactive` is 1 for no recorded play in hours [120, 360) and 0 for any return. `early_plays` counts records in hours [0, 120). `late_play` is 1 for any play in hours [72, 120). `high_activity` is 1 when early plays are at least four.
- `test_row` is a sequential row number. `week_monday_utc` is the UTC Monday of the prediction week. This export omits source keys and exact timestamps.
- `lr`, `nb`, `tree`, `forest`, `boost`, `count` and `dummy` denote logistic regression, Gaussian naive Bayes, decision tree, random forest, histogram gradient boosting, count-only logistic regression and the majority benchmark.
- For every model, `_score` is the inactivity score and `_flag` equals 1 when the score meets or exceeds that model's frozen threshold. Scores are used for ranking. Calibration was outside the study.
- TN is a correctly predicted return, FP a false inactivity alert, FN missed inactivity and TP correctly flagged inactivity. `fnr_gap` equals high minus other FNR as a fraction. Multiply by 100 for percentage points.
- An empty rate in a CSV, NaN in a notebook table, Undefined in the workbook or a dash in the class table denotes a zero denominator. In the model-selection table a dash denotes an untuned dummy.
- The test intervals resample the same 19 UTC prediction weeks for all models, in 5,000 paired draws. The estimates condition on the fitted choices and this one observation period.

## Data source, attribution and privacy

Seungwook Kim (2016), [Churn prediction (rawdata), v1](https://doi.org/10.5281/zenodo.166035), Zenodo, [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Only `rawdata_game1.csv` is used. Its publisher-listed MD5 is `30f76ffcf17ec1df0822d64ed6410162` and its 4,799,014 source bytes have SHA-256 `557544908f042e353f2668fb96c6c9a117465f8697fa1fb4cb03289cf6a2348b`.

The offline derivative preserves the 153,929 event rows, scores, original order and timestamps. It replaces usable keys with checked, deterministic 96-bit SHA-256 prefixes, leaves blank and all-zero markers for auditing, uses LF line endings and is compressed with gzip. The decompressed SHA-256 is `190934732b068723976af01f0b04749223f97c4ea47935deb90bde0f08cadccd`. Treat the derivative as pseudonymized. The public source and detailed timing patterns may still allow linkage. The source is credited under its original license. All modeling results and figures here were computed for this study.

Kim, S., Choi, D., Lee, E., & Rhee, W. (2017). [Churn prediction of mobile and online casual games using play log data](https://doi.org/10.1371/journal.pone.0180735). *PLOS ONE, 12*(7), e0180735. The report and notebook also link the scikit-learn guidance on [classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) and [data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
