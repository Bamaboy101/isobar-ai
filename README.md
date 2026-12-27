# Isobar AI

Isobar AI corrects the forecasts of major weather services for **103 cities**, using only information available by **18:00 local time the evening before** to predict the next local day's temperature, rain, wind, humidity (in 99 cities) and air pressure (in 14 cities).

[![Hourly city forecasts](https://github.com/Bamaboy101/isobar-ai/actions/workflows/forecast.yml/badge.svg)](https://github.com/Bamaboy101/isobar-ai/actions/workflows/forecast.yml)

[Live forecast table](https://bamaboy101.github.io/isobar-ai/) · Built by **Faraz Malik**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/architecture-dark.svg">
  <img src="docs/diagrams/architecture-light.svg" alt="Architecture diagram. An hourly GitHub Actions job runs the daily predictor, which reads inputs built with an 18:00 local cutoff from Open-Meteo and Iowa Environmental Mesonet, loads saved models, writes latest.json and history/live.csv, and the site builder publishes the table to GitHub Pages. Training is run by hand.">
</picture>

## Contents

[What it does](#what-it-does) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Test results](#test-results) · [Project layout](#project-layout) · [Status and next steps](#status-and-next-steps) · [Licence and credits](#licence-and-credits)

## What it does

| Topic | Summary |
|---|---|
| Coverage | 103 cities, one airport station each, listed in `data/cities.csv` |
| Targets | Daily high, daily low, chance of rain, maximum wind; mean humidity in 99 cities; mean pressure in 14 cities |
| Method | Gradient boosting models that correct the error of the raw ECMWF IFS forecast; a classifier for rain |
| Uncertainty | 80% ranges from the errors of the previous 60 days |
| Timing | Inputs stop at 18:00 local the evening before; forecast publication times are assumed from a fixed delay per model |
| Delivery | An hourly GitHub Actions job commits the forecasts and publishes a static table |
| Test result | Beat raw ECMWF IFS on both high and low at 46 of 50 airports (Phase 6) and 57 of 60 more (Phase 9), June to November 2026 (see [Test results](#test-results) for the conditions) |

Weather forecasts are estimates, not safety advice. Past test scores do not guarantee future accuracy.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and git. The project requires Python 3.13, which uv downloads for you. No API key is needed.

These commands were run in a fresh clone with an empty home directory on macOS (Intel), and all exited successfully:

```bash
git clone https://github.com/Bamaboy101/isobar-ai.git
cd isobar-ai
uv sync --frozen
# Run the tests (12 tests).
uv run python -m unittest discover -s tests
# Build the static website from the committed forecasts. No downloads.
uv run python -m isobar.site
# Fetch live data and predict one station. --all forces a run even if it is already predicted.
uv run python -m isobar.predict --airport KLGA --all
```

Recompute the temperature wins for the 103 public airports from the committed test predictions. It printed `206 of 206 airport temperature targets beat raw ECMWF`:

```bash
uv run python -c "
import pandas as pd
d = pd.read_csv('history/test_predictions.csv')
d = d[d.variable.isin(['high', 'low'])]
d = d.assign(model=(d.best_guess - d.actual).abs(), ecmwf=(d.raw_ecmwf - d.actual).abs())
m = d.groupby(['station', 'variable'])[['model', 'ecmwf']].mean()
print((m.model < m.ecmwf).sum(), 'of', len(m), 'airport temperature targets beat raw ECMWF')
"
```

Not verified in that run:

```bash
# Predict every city using its latest passed 18:00 local cutoff.
uv run python -m isobar.predict --all
# Predict only cities that are due.
uv run python -m isobar.predict
```

Opening `site/index.html` in a browser was also not verified. The machine readable output is `forecasts/latest.json`. Open-Meteo's free API is for non commercial use.

### Rebuild the models (not verified)

Training is separate from daily prediction and is not run by the cloud workflow:

```bash
uv run python -m isobar.train --phase 6 --output-dir training-output
uv run python -m isobar.train --phase 7 --output-dir training-output
```

Training downloads several years of data and takes much longer than prediction. CPU only Kaggle is suitable. The chronological split and model selection settings are in `src/isobar/train.py`.

Phase 9 trained new cities from a separate list, with both phases sharing one download per city. It ran on Kaggle CPU through a notebook generated from this code (`kaggle/build_notebook.py`); `kaggle/status.py` waits for a Kaggle run to finish. The equivalent local command:

```bash
uv run python -m isobar.train --phase 6 --phase 7 --cities data/phase9_cities.csv --output-dir training-output --resume
```

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/workflow-dark.svg">
  <img src="docs/diagrams/workflow-light.svg" alt="Workflow diagram of one hourly run. Each due city gathers inputs cut off at 18:00, predicts, and passes range checks before results are saved, the site is built and deployed. A failing city is recorded as an error and the loop goes on; a best guess outside its range fails the run with no commit or deploy.">
</picture>

1. Open-Meteo supplies previous runs from **ECMWF IFS/AIFS, NOAA GFS and DWD ICON**.
2. Each forecast hour uses the 24-hour-old run only if it was published by 18:00 local the day before. Otherwise it uses the 48-hour-old run.
3. Airport observations from the Iowa Environmental Mesonet supply local-day targets and previous-day inputs up to 18:00.
4. Histogram gradient-boosting models learn each airport's typical ECMWF error. Rain uses a classifier; the other targets use absolute-error regressors.
5. The 80% ranges use the 10th–90th percentiles of the previous 60 days of out-of-sample errors, ending two days before the forecast day. Every range explicitly contains its best guess, and a hard validation check fails the run otherwise. Daily humidity predictions and range endpoints are clipped to the physical 0–100% interval.
6. The daily program predicts only after a city's cutoff. It does not retrain the models.

<details>
<summary><b>Input cutoff and data sources (`src/isobar/data.py`)</b></summary>

* Forecasts come from the Open-Meteo previous runs API for four models. A 24 hour old run is used for an hour only if its assumed publication time (initialisation plus a fixed delay per model) is no later than the cutoff.
* Airport reports come from the Iowa Environmental Mesonet. A daily target needs reports in at least 20 distinct hours; inputs observed up to 18:00 need at least 15.
* Downloads try up to six times and honour a numeric `Retry-After` header on rate limit responses.

</details>

<details>
<summary><b>Daily predictor and models (`src/isobar/predict.py`, `models/`)</b></summary>

* A city is skipped when `forecasts/latest.json` already holds a successful forecast for its next day. A cutoff counts as passed 30 minutes after 18:00 local.
* Regression models predict the error of ECMWF IFS, which is then added back to the raw forecast.
* The run stops for a city if a required ECMWF input is missing or fewer than 30 past errors are available for a range.
* An error for one city is written to `forecasts/latest.json` and the other cities still run. Only a best guess outside its own range makes the program exit with a failure code.

</details>

<details>
<summary><b>Forecast records (`forecasts/`, `history/`)</b></summary>

* `forecasts/latest.json` is rewritten after each city through a temporary file.
* `history/live.csv` gets one set of rows per city and forecast day. Failed forecasts are not added.

</details>

<details>
<summary><b>Hourly workflow and website (`.github/workflows/forecast.yml`, `src/isobar/site.py`)</b></summary>

`.github/workflows/forecast.yml` runs at minute 40 every hour and can also be started manually. A city downloads only when its latest 18:00 local cutoff has passed and its next day is not already predicted. The workflow:

1. Updates `forecasts/latest.json`.
2. Appends each newly predicted city-day to `history/live.csv`.
3. Builds `site/index.html` and `site/forecasts/latest.json`.
4. Commits changed forecasts and history to the repository.
5. Deploys the static site with GitHub Pages.

Estimated usage is **515 requests per day**: 412 Open-Meteo requests and 103 Iowa Environmental Mesonet requests, before limited retries. That is about **5.2% of 10,000 requests/day**. Phase 7 does not add separate daily calls because all forecast variables are fetched together.

For a new GitHub repository, enable **Settings → Pages → Source: GitHub Actions**. The workflow needs the included contents/pages permissions; no weather API key is required.

</details>

<details>
<summary><b>Training (`src/isobar/train.py`)</b></summary>

* Settings are chosen by training on data through 30 November 2025 and scoring on 1 December 2025 to 31 May 2026.
* Each final model is then refit on both periods (through 31 May 2026) and scored on 1 June to 29 November 2026.
* Training writes model files to the directory you pass. No committed script copies them into `models/`.

</details>

## Test results

### What the results mean

Settings were chosen by training through 30 November 2025 and scoring through 31 May 2026. The final models were then refit on data through 31 May 2026. Reported scores use the later, untouched test period from **1 June to 29 November 2026**. "Raw ECMWF" means the ECMWF IFS forecast served by Open-Meteo for the airport coordinates, chosen under the same cutoff.

- **MAE** means average absolute error: the typical size of a forecast miss. Lower is better.
- **Brier score** measures squared rain-probability error. Lower is better.
- **80% coverage** is the share of actual observations inside the forecast's 80% range.

The ranges are approximate. Many observed coverage values are below 80%, so the ranges often run **slightly narrow** and must not be read as guarantees.

The 103 public airports are exactly the ones that passed the temperature test on this same test period (46 of 50 in Phase 6, 57 of 60 in Phase 9), so their scores are a selected set and future accuracy may be lower. The files in `history/` cover those 103 only. The figures for the seven airports that failed appear only in the tables below. For rain, raw ECMWF is a yes or no forecast while the model gives a probability, which favours the model on the Brier score.

### Phase 6: temperature and rain

**The model beat raw ECMWF on both daily high and low at 46 of 50 airports. Average improvement: 24.11%.**

The four failures were Paris (low slightly worse), Houston (low worse), Qingdao (high worse), and Busan (both high and low worse). Rain does not decide the temperature pass/fail result.

Rain evidence is too thin at **Dubai (0 test rain days), Jeddah (1), Tel Aviv (12) and Los Angeles (16)**. Their rain scores should not be treated as reliable evidence of rain skill.

<details>
<summary><b>Table of all 50 airports (temperature and rain)</b></summary>

| Airport | City | High raw → model | Low raw → model | 80% coverage high / low | Rain Brier raw → model | Improvement | Rain days | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| OMDB | Dubai | 1.460 → 0.785 °C | 2.741 → 0.748 °C | 83.9% / 77.2% | 0.0611 → 0.0009 | +59.49% | 0 | PASS — LOW RAIN |
| OPKC | Karachi | 3.451 → 0.819 °C | 1.232 → 0.728 °C | 77.5% / 71.4% | 0.3077 → 0.1115 | +58.61% | 25 | PASS |
| KLAX | Los Angeles | 8.198 → 2.164 °F | 1.837 → 1.246 °F | 76.2% / 77.9% | 0.0331 → 0.0311 | +52.89% | 16 | PASS — LOW RAIN |
| LLBG | Tel Aviv | 1.376 → 0.649 °C | 1.561 → 0.792 °C | 78.3% / 77.8% | 0.1278 → 0.0301 | +51.03% | 12 | PASS — LOW RAIN |
| WSSS | Singapore | 1.698 → 0.682 °C | 1.302 → 0.909 °C | 78.6% / 75.8% | 0.3956 → 0.1511 | +45.00% | 107 | PASS |
| EDDM | Munich | 1.765 → 1.018 °C | 2.577 → 1.361 °C | 75.8% / 75.8% | 0.1868 → 0.1061 | +44.77% | 95 | PASS |
| OEJN | Jeddah | 1.931 → 1.289 °C | 1.600 → 0.746 °C | 81.3% / 71.4% | 0.1209 → 0.0106 | +43.29% | 1 | PASS — LOW RAIN |
| ZGGG | Guangzhou | 1.787 → 1.159 °C | 1.362 → 0.722 °C | 76.4% / 79.1% | 0.1923 → 0.1018 | +41.08% | 110 | PASS |
| KMIA | Miami | 2.942 → 1.224 °F | 1.788 → 1.382 °F | 76.8% / 77.3% | 0.3812 → 0.1798 | +40.53% | 99 | PASS |
| KLGA | NYC | 2.419 → 1.787 °F | 3.303 → 1.568 °F | 79.6% / 74.6% | 0.1105 → 0.0878 | +39.34% | 72 | PASS |
| RJTT | Tokyo | 1.498 → 1.174 °C | 1.535 → 0.788 °C | 77.5% / 78.0% | 0.2363 → 0.1428 | +35.13% | 111 | PASS |
| WMKK | Kuala Lumpur | 1.688 → 1.164 °C | 1.562 → 0.983 °C | 81.3% / 77.5% | 0.4725 → 0.1957 | +34.04% | 95 | PASS |
| MPMG | Panama City | 1.880 → 0.858 °C | 0.725 → 0.636 °C | 79.3% / 77.0% | 0.3506 → 0.2091 | +33.27% | 113 | PASS |
| NZWN | Wellington | 1.223 → 0.628 °C | 0.886 → 0.809 °C | 78.6% / 77.5% | 0.1923 → 0.1015 | +28.69% | 89 | PASS |
| KAUS | Austin | 2.179 → 1.784 °F | 2.732 → 1.667 °F | 76.1% / 77.8% | 0.2611 → 0.0921 | +28.55% | 44 | PASS |
| ZHHH | Wuhan | 1.740 → 1.180 °C | 1.363 → 1.046 °C | 78.6% / 75.8% | 0.2637 → 0.1025 | +27.71% | 75 | PASS |
| KSFO | San Francisco | 3.560 → 2.229 °F | 1.727 → 1.426 °F | 78.5% / 72.4% | 0.0718 → 0.0459 | +27.41% | 20 | PASS |
| LTFM | Istanbul | 0.783 → 0.693 °C | 1.322 → 0.771 °C | 79.7% / 76.9% | 0.1868 → 0.0733 | +26.63% | 66 | PASS |
| ZBAA | Beijing | 1.593 → 1.300 °C | 1.803 → 1.199 °C | 79.7% / 78.6% | 0.2033 → 0.1379 | +25.96% | 65 | PASS |
| RPLL | Manila | 1.792 → 0.927 °C | 0.893 → 0.861 °C | 79.7% / 75.8% | 0.3242 → 0.1587 | +25.93% | 115 | PASS |
| LIMC | Milan | 1.317 → 0.971 °C | 1.551 → 1.180 °C | 75.6% / 77.2% | 0.2278 → 0.0985 | +25.13% | 58 | PASS |
| EFHK | Helsinki | 1.079 → 0.800 °C | 1.468 → 1.123 °C | 83.0% / 78.6% | 0.1593 → 0.1085 | +24.67% | 115 | PASS |
| VILK | Lucknow | 1.253 → 0.922 °C | 1.016 → 0.794 °C | 81.9% / 75.8% | 0.2802 → 0.1223 | +24.14% | 68 | PASS |
| ZSPD | Shanghai | 1.041 → 0.821 °C | 1.187 → 0.882 °C | 81.3% / 78.6% | 0.2637 → 0.0912 | +23.44% | 84 | PASS |
| OPIS | Islamabad | 1.444 → 1.168 °C | 1.493 → 1.106 °C | 80.2% / 76.9% | 0.3077 → 0.1531 | +22.54% | 60 | PASS |
| SAEZ | Buenos Aires | 1.226 → 1.029 °C | 1.959 → 1.475 °C | 76.8% / 78.5% | 0.1934 → 0.1201 | +20.42% | 70 | PASS |
| FACT | Cape Town | 1.358 → 1.053 °C | 1.262 → 1.041 °C | 75.3% / 75.8% | 0.1538 → 0.0833 | +19.99% | 45 | PASS |
| KATL | Atlanta | 2.225 → 2.001 °F | 2.313 → 1.695 °F | 75.7% / 75.7% | 0.2486 → 0.1299 | +18.37% | 68 | PASS |
| ZGSZ | Shenzhen | 1.023 → 0.990 °C | 1.138 → 0.758 °C | 73.1% / 79.1% | 0.2802 → 0.1018 | +18.31% | 89 | PASS |
| LEMD | Madrid | 0.785 → 0.721 °C | 1.458 → 1.057 °C | 72.0% / 72.5% | 0.0934 → 0.0461 | +17.79% | 37 | PASS |
| LTAC | Ankara | 1.179 → 1.051 °C | 1.671 → 1.261 °C | 76.4% / 75.3% | 0.1593 → 0.0808 | +17.68% | 53 | PASS |
| EPWA | Warsaw | 1.002 → 0.900 °C | 1.387 → 1.045 °C | 77.5% / 78.0% | 0.1978 → 0.0856 | +17.42% | 93 | PASS |
| RKSI | Seoul (Incheon) | 1.217 → 0.958 °C | 0.855 → 0.756 °C | 77.5% / 79.1% | 0.1978 → 0.0861 | +16.47% | 59 | PASS |
| KSEA | Seattle | 2.411 → 1.889 °F | 1.435 → 1.309 °F | 77.3% / 76.2% | 0.2044 → 0.0769 | +15.23% | 56 | PASS |
| LFPB | Paris | 1.360 → 0.941 °C | 0.934 → 0.937 °C | 74.6% / 73.5% | 0.2320 → 0.1083 | +15.20% | 61 | **FAIL** |
| KDEN | Denver | 2.350 → 2.306 °F | 3.637 → 2.627 °F | 79.0% / 77.9% | 0.2928 → 0.1041 | +14.83% | 41 | PASS |
| KDAL | Dallas | 2.733 → 2.116 °F | 1.757 → 1.673 °F | 76.8% / 77.9% | 0.2155 → 0.0617 | +13.69% | 35 | PASS |
| ZUCK | Chongqing | 1.714 → 1.488 °C | 0.990 → 0.853 °C | 78.6% / 77.5% | 0.2912 → 0.1139 | +13.51% | 96 | PASS |
| KORD | Chicago | 2.638 → 2.055 °F | 1.452 → 1.398 °F | 75.7% / 80.7% | 0.1934 → 0.1150 | +12.89% | 66 | PASS |
| EGLC | London | 1.175 → 1.020 °C | 0.677 → 0.596 °C | 79.1% / 78.0% | 0.1978 → 0.1215 | +12.62% | 81 | PASS |
| MMMX | Mexico City | 1.402 → 1.081 °C | 0.980 → 0.973 °C | 76.2% / 75.1% | 0.2155 → 0.1300 | +11.77% | 126 | PASS |
| ZHCC | Zhengzhou | 1.501 → 1.374 °C | 1.354 → 1.166 °C | 75.8% / 75.8% | 0.2033 → 0.0941 | +11.15% | 60 | PASS |
| EHAM | Amsterdam | 1.185 → 0.947 °C | 1.005 → 0.985 °C | 74.2% / 70.9% | 0.2198 → 0.1228 | +11.08% | 110 | PASS |
| SBGR | Sao Paulo | 1.393 → 1.204 °C | 0.969 → 0.911 °C | 72.9% / 79.0% | 0.1878 → 0.1139 | +9.79% | 98 | PASS |
| KHOU | Houston | 2.424 → 1.875 °F | 1.405 → 1.451 °F | 73.5% / 78.5% | 0.3646 → 0.1338 | +9.67% | 59 | **FAIL** |
| CYYZ | Toronto | 1.339 → 1.203 °C | 1.013 → 0.929 °C | 78.5% / 75.7% | 0.2265 → 0.1141 | +9.22% | 71 | PASS |
| UUWW | Moscow | 1.111 → 0.994 °C | 0.923 → 0.890 °C | 76.4% / 78.0% | 0.2253 → 0.1188 | +7.08% | 90 | PASS |
| ZUUU | Chengdu | 1.685 → 1.547 °C | 1.255 → 1.196 °C | 81.3% / 74.7% | 0.3022 → 0.1499 | +6.43% | 93 | PASS |
| ZSQD | Qingdao | 1.112 → 1.180 °C | 1.420 → 1.213 °C | 80.2% / 76.4% | 0.1868 → 0.1119 | +4.21% | 51 | **FAIL** |
| RKPK | Busan | 1.195 → 1.265 °C | 1.070 → 1.189 °C | 75.4% / 77.1% | 0.2849 → 0.1057 | −8.46% | 60 | **FAIL** |

</details>

Only the 46 passing airports from Phase 6 (and the 57 passing airports from Phase 9 below) are included in the public forecasting pipeline.

### Phase 7: wind, pressure and humidity

- **Wind:** beat ECMWF at **46/46 airports**.
- **Humidity:** beat ECMWF at **46/46 airports**.
- **Pressure:** beat ECMWF at **9/11 airports** with usable observations.
- **All three:** passed at 9 of those 11 airports. Average improvement across available targets: **41.66%**.

Pressure observations were usable only at **11 North American airports**. There is no pressure model or pressure forecast for the other 35. New York and Chicago had pressure observations but their models did not beat ECMWF, so they also show N/A in the daily pipeline. No altimeter substitution was used.

**Air quality is not included.** Open-Meteo supplies CAMS model output, not airport measurements. A consistent, honest observational target was not available.

<details>
<summary><b>Table of 46 airports (wind, pressure and humidity)</b></summary>

| Airport | City | Wind kt (80%) | Pressure hPa (80%) | Humidity % (80%) | Improvement | Result |
|---|---|---:|---:|---:|---:|---|
| OPKC | Karachi | 7.588 → 2.334 (80.8%) | N/A | 16.170 → 3.890 (72.0%) | +72.60% | INCOMPLETE |
| LLBG | Tel Aviv | 4.510 → 1.027 (72.8%) | N/A | 6.106 → 2.824 (75.6%) | +65.49% | INCOMPLETE |
| WSSS | Singapore | 5.126 → 1.717 (79.1%) | N/A | 6.093 → 2.425 (76.4%) | +63.35% | INCOMPLETE |
| MMMX | Mexico City | 11.328 → 3.434 (79.0%) | N/A | 8.741 → 4.037 (77.3%) | +61.75% | INCOMPLETE |
| KLAX | Los Angeles | 7.498 → 1.551 (73.5%) | 0.398 → 0.302 (77.2%) | 12.554 → 3.782 (71.3%) | +57.74% | PASS |
| RJTT | Tokyo | 9.402 → 1.877 (76.4%) | N/A | 5.583 → 3.671 (78.0%) | +57.14% | INCOMPLETE |
| LTFM | Istanbul | 6.870 → 1.697 (68.7%) | N/A | 5.413 → 3.346 (77.5%) | +56.75% | INCOMPLETE |
| ZGGG | Guangzhou | 5.282 → 2.331 (78.0%) | N/A | 6.313 → 3.312 (76.9%) | +51.70% | INCOMPLETE |
| NZWN | Wellington | 5.209 → 2.041 (76.4%) | N/A | 5.325 → 3.194 (75.3%) | +50.42% | INCOMPLETE |
| OMDB | Dubai | 4.115 → 1.110 (77.8%) | N/A | 5.042 → 3.671 (82.8%) | +50.10% | INCOMPLETE |
| FACT | Cape Town | 7.967 → 2.035 (79.7%) | N/A | 5.351 → 4.011 (80.8%) | +49.74% | INCOMPLETE |
| UUWW | Moscow | 5.064 → 1.579 (76.9%) | N/A | 5.638 → 3.939 (81.3%) | +49.48% | INCOMPLETE |
| KSEA | Seattle | 4.011 → 1.486 (72.9%) | 0.888 → 0.383 (79.6%) | 5.752 → 4.416 (77.3%) | +47.70% | PASS |
| EFHK | Helsinki | 3.813 → 1.488 (79.7%) | N/A | 4.251 → 2.887 (85.2%) | +46.54% | INCOMPLETE |
| EGLC | London | 5.227 → 2.112 (73.6%) | N/A | 4.668 → 3.111 (82.4%) | +46.47% | INCOMPLETE |
| KAUS | Austin | 4.951 → 1.809 (76.1%) | 0.489 → 0.291 (76.7%) | 4.691 → 3.107 (80.6%) | +45.90% | PASS |
| LIMC | Milan | 4.631 → 1.766 (79.4%) | N/A | 6.193 → 4.461 (78.3%) | +44.91% | INCOMPLETE |
| OPIS | Islamabad | 8.151 → 3.625 (78.6%) | N/A | 6.260 → 4.230 (76.9%) | +43.98% | INCOMPLETE |
| WMKK | Kuala Lumpur | 1.879 → 1.397 (79.1%) | N/A | 7.255 → 2.869 (79.1%) | +43.06% | INCOMPLETE |
| SBGR | Sao Paulo | 4.651 → 1.862 (78.5%) | N/A | 4.255 → 3.149 (78.5%) | +42.99% | INCOMPLETE |
| ZUCK | Chongqing | 4.382 → 1.885 (73.6%) | N/A | 6.406 → 4.632 (74.2%) | +42.34% | INCOMPLETE |
| EHAM | Amsterdam | 5.430 → 1.622 (73.1%) | N/A | 3.433 → 2.945 (80.2%) | +42.17% | INCOMPLETE |
| LTAC | Ankara | 4.752 → 1.859 (78.0%) | N/A | 4.645 → 3.565 (73.6%) | +42.06% | INCOMPLETE |
| EPWA | Warsaw | 5.266 → 1.714 (79.1%) | N/A | 4.130 → 3.484 (81.3%) | +41.54% | INCOMPLETE |
| KMIA | Miami | 5.496 → 1.981 (75.1%) | 0.275 → 0.241 (75.7%) | 4.806 → 2.654 (75.1%) | +40.40% | PASS |
| KATL | Atlanta | 6.049 → 2.372 (77.9%) | 0.386 → 0.315 (76.8%) | 6.202 → 3.974 (77.9%) | +38.43% | PASS |
| VILK | Lucknow | 4.605 → 1.689 (80.8%) | N/A | 5.127 → 4.440 (72.5%) | +38.36% | INCOMPLETE |
| KSFO | San Francisco | 11.050 → 2.341 (77.3%) | 0.409 → 0.335 (77.9%) | 4.831 → 3.981 (74.0%) | +38.18% | PASS |
| SAEZ | Buenos Aires | 4.439 → 2.023 (77.3%) | N/A | 5.581 → 4.470 (73.5%) | +37.16% | INCOMPLETE |
| ZBAA | Beijing | 5.274 → 2.444 (78.0%) | N/A | 5.977 → 4.801 (75.8%) | +36.66% | INCOMPLETE |
| KDEN | Denver | 8.202 → 3.254 (79.6%) | 0.985 → 0.722 (76.2%) | 6.241 → 4.834 (76.8%) | +36.54% | PASS |
| CYYZ | Toronto | 5.406 → 2.004 (80.1%) | 0.480 → 0.402 (78.5%) | 5.153 → 3.825 (79.6%) | +34.95% | PASS |
| ZSPD | Shanghai | 5.459 → 1.807 (77.5%) | N/A | 4.406 → 4.294 (76.4%) | +34.71% | INCOMPLETE |
| KDAL | Dallas | 3.851 → 1.521 (77.9%) | 0.405 → 0.340 (75.7%) | 5.709 → 4.133 (76.8%) | +34.71% | PASS |
| KLGA | NYC | 7.462 → 2.166 (77.3%) | 0.438 → 0.446 (79.0%) | 8.131 → 5.442 (76.8%) | +34.07% | FAIL |
| EDDM | Munich | 4.041 → 1.893 (78.0%) | N/A | 4.087 → 3.546 (77.5%) | +33.20% | INCOMPLETE |
| ZUUU | Chengdu | 3.444 → 1.999 (72.5%) | N/A | 5.913 → 4.614 (74.7%) | +31.96% | INCOMPLETE |
| ZGSZ | Shenzhen | 4.209 → 1.951 (78.6%) | N/A | 4.340 → 3.936 (74.2%) | +31.48% | INCOMPLETE |
| KORD | Chicago | 5.150 → 2.328 (75.1%) | 0.438 → 0.449 (77.9%) | 7.020 → 4.096 (78.5%) | +31.31% | FAIL |
| RPLL | Manila | 4.287 → 2.283 (76.9%) | N/A | 4.155 → 3.607 (76.4%) | +29.97% | INCOMPLETE |
| ZHCC | Zhengzhou | 2.781 → 1.768 (75.8%) | N/A | 6.544 → 5.181 (75.3%) | +28.62% | INCOMPLETE |
| ZHHH | Wuhan | 2.405 → 1.830 (74.7%) | N/A | 6.314 → 4.449 (73.6%) | +26.72% | INCOMPLETE |
| LEMD | Madrid | 3.865 → 2.065 (74.2%) | N/A | 3.381 → 3.174 (75.8%) | +26.36% | INCOMPLETE |
| RKSI | Seoul (Incheon) | 2.841 → 1.866 (78.0%) | N/A | 4.464 → 4.080 (80.8%) | +21.46% | INCOMPLETE |
| MPMG | Panama City | 2.814 → 1.870 (78.2%) | N/A | 2.417 → 2.197 (76.4%) | +21.34% | INCOMPLETE |
| OEJN | Jeddah | 1.852 → 1.534 (78.6%) | N/A | 4.553 → 4.057 (73.1%) | +14.05% | INCOMPLETE |

</details>

### Phase 9: 60 more cities

The rules were fixed in `reports/phase9/PREREG.md` before any result was seen; the full account is in `reports/phase9/REPORT.md`.

- **Selection:** 111 candidate cities, mostly in Africa, South Asia, the Middle East, South America, Australia, Canada and Europe. 82 had airport temperature reports in at least 20 hours on at least 97% of days since 2024 in the Iowa Environmental Mesonet archive. The first 60 in the fixed priority order were trained.
- **Method:** exactly as in Phases 6 and 7: same inputs, 18:00 cutoff, publication rule, dates, settings search and 80% ranges. Training ran on Kaggle CPU.
- **Temperature:** the model beat raw ECMWF on both daily high and low at **57 of 60 airports**. Average improvement: **28.83%** over all 60 (29.86% over the 57 kept).
- **Failed and not published:** Lima, Hyderabad and Tunis; in all three the low was not better than raw ECMWF.
- **Wind:** beat ECMWF at **57/57** kept airports. **Humidity:** **53/57**; Salvador, Dammam, Ottawa and Montevideo show N/A for humidity. **Pressure:** **5/5**; only the Canadian airports (Montreal, Vancouver, Calgary, Ottawa, Edmonton) report sea-level pressure. Average improvement across available weather targets: **40.14%**.
- Training exposed a cutoff bug for places where daylight saving time starts at local midnight (Cairo, Santiago, Asuncion). The fix gives identical cutoffs for every other city at every hour from 2024 to 2026, so no existing model changed.

<details>
<summary><b>Table of all 60 Phase 9 airports (temperature and rain)</b></summary>

| Airport | City | High raw → model | Low raw → model | 80% coverage high / low | Rain Brier raw → model | Improvement | Rain days | Result |
|---|---|---:|---:|---:|---:|---:|---:|---|
| VCBI | Colombo | 1.559 → 0.622 °C | 2.157 → 0.681 °C | 75.7% / 79.6% | 0.4917 → 0.1565 | +64.27% | 89 | PASS |
| OOMS | Muscat | 4.318 → 1.565 °C | 2.290 → 0.893 °C | 80.1% / 79.0% | 0.0884 → 0.0011 | +62.37% | 0 | PASS — LOW RAIN |
| DAAG | Algiers | 3.302 → 1.043 °C | 2.395 → 1.190 °C | 76.8% / 77.3% | 0.1215 → 0.0553 | +59.37% | 26 | PASS |
| HECA | Cairo | 1.299 → 0.599 °C | 1.783 → 0.648 °C | 79.9% / 73.6% | 0.0115 → 0.0003 | +58.75% | 0 | PASS — LOW RAIN |
| LEBL | Barcelona | 2.681 → 1.035 °C | 1.577 → 0.770 °C | 76.2% / 74.0% | 0.1823 → 0.0829 | +56.28% | 45 | PASS |
| VNKT | Kathmandu | 2.560 → 0.940 °C | 1.783 → 0.947 °C | 80.0% / 73.9% | 0.2167 → 0.0941 | +55.10% | 112 | PASS |
| VABB | Mumbai | 1.841 → 0.864 °C | 2.063 → 0.934 °C | 78.5% / 74.0% | 0.2597 → 0.0763 | +53.90% | 91 | PASS |
| YPAD | Adelaide | 2.566 → 0.931 °C | 2.665 → 1.505 °C | 73.5% / 75.1% | 0.1657 → 0.1023 | +53.62% | 89 | PASS |
| OTHH | Doha | 2.587 → 0.919 °C | 1.333 → 0.808 °C | 82.9% / 75.7% | 0.0773 → 0.0086 | +51.93% | 2 | PASS — LOW RAIN |
| SEQM | Quito | 1.778 → 1.115 °C | 2.958 → 1.160 °C | 77.2% / 77.2% | 0.5167 → 0.1236 | +49.03% | 55 | PASS |
| SBRF | Recife | 1.194 → 0.539 °C | 1.194 → 0.683 °C | 80.7% / 79.0% | 0.5470 → 0.1331 | +48.83% | 74 | PASS |
| LGAV | Athens | 1.962 → 0.724 °C | 2.166 → 1.418 °C | 79.6% / 76.8% | 0.1436 → 0.0392 | +48.83% | 31 | PASS |
| SBFZ | Fortaleza | 1.518 → 0.512 °C | 0.739 → 0.532 °C | 82.3% / 84.0% | 0.6796 → 0.1061 | +47.15% | 30 | PASS |
| VOMM | Chennai | 1.829 → 0.948 °C | 1.635 → 0.961 °C | 76.2% / 77.3% | 0.3867 → 0.1759 | +44.71% | 88 | PASS |
| LIRF | Rome | 1.250 → 0.770 °C | 1.972 → 1.034 °C | 77.2% / 76.1% | 0.2778 → 0.0767 | +42.98% | 42 | PASS |
| YSSY | Sydney | 1.293 → 1.021 °C | 2.147 → 0.797 °C | 78.5% / 77.9% | 0.1602 → 0.1146 | +41.95% | 93 | PASS |
| DIAP | Abidjan | 1.581 → 0.657 °C | 0.949 → 0.766 °C | 80.9% / 77.2% | 0.4877 → 0.1867 | +38.88% | 81 | PASS |
| LHBP | Budapest | 1.021 → 0.839 °C | 2.657 → 1.324 °C | 75.1% / 79.0% | 0.1934 → 0.1151 | +33.98% | 74 | PASS |
| ORBI | Baghdad | 0.811 → 0.715 °C | 3.030 → 1.413 °C | 73.4% / 75.1% | 0.0414 → 0.0279 | +32.55% | 10 | PASS — LOW RAIN |
| SBGL | Rio de Janeiro | 1.885 → 1.215 °C | 1.015 → 0.716 °C | 76.2% / 77.9% | 0.2210 → 0.1395 | +32.52% | 88 | PASS |
| SBSV | Salvador | 0.754 → 0.563 °C | 1.252 → 0.783 °C | 74.6% / 83.4% | 0.4586 → 0.1089 | +31.38% | 60 | PASS |
| GMMN | Casablanca | 1.644 → 1.023 °C | 1.331 → 1.032 °C | 74.0% / 77.9% | 0.0939 → 0.0325 | +30.14% | 10 | PASS — LOW RAIN |
| SEGU | Guayaquil | 1.216 → 1.034 °C | 1.238 → 0.678 °C | 73.9% / 71.1% | 0.5833 → 0.1238 | +30.13% | 67 | PASS |
| SACO | Cordoba | 1.561 → 1.367 °C | 2.259 → 1.197 °C | 76.8% / 81.8% | 0.1713 → 0.0955 | +29.73% | 68 | PASS |
| CYEG | Edmonton | 1.474 → 1.279 °C | 2.508 → 1.363 °C | 74.0% / 74.0% | 0.1657 → 0.0843 | +29.43% | 92 | PASS |
| CYVR | Vancouver | 1.740 → 1.114 °C | 1.152 → 0.934 °C | 79.6% / 75.7% | 0.1326 → 0.0829 | +27.46% | 73 | PASS |
| SLLP | La Paz | 0.971 → 0.849 °C | 2.310 → 1.357 °C | 74.6% / 79.0% | 0.1878 → 0.0825 | +26.88% | 43 | PASS |
| GOBD | Dakar | 1.482 → 1.108 °C | 1.188 → 0.868 °C | 77.3% / 76.8% | 0.2597 → 0.1597 | +26.07% | 49 | PASS |
| SBCF | Belo Horizonte | 1.330 → 1.084 °C | 1.314 → 0.880 °C | 73.5% / 76.2% | 0.3149 → 0.0994 | +25.74% | 48 | PASS |
| VIDP | Delhi | 1.285 → 1.005 °C | 1.354 → 0.955 °C | 81.8% / 83.4% | 0.2541 → 0.1313 | +25.59% | 66 | PASS |
| SKRG | Medellin | 1.317 → 0.791 °C | 1.101 → 0.978 °C | 75.1% / 77.9% | 0.4530 → 0.2164 | +25.54% | 92 | PASS |
| EDDB | Berlin | 1.245 → 1.024 °C | 1.567 → 1.054 °C | 77.9% / 77.3% | 0.1768 → 0.0959 | +25.22% | 88 | PASS |
| SBBR | Brasilia | 0.952 → 0.864 °C | 1.566 → 0.957 °C | 75.7% / 77.9% | 0.2265 → 0.1209 | +24.04% | 47 | PASS |
| OPLA | Lahore | 1.873 → 1.205 °C | 1.486 → 1.312 °C | 80.1% / 74.6% | 0.2486 → 0.1157 | +23.71% | 53 | PASS |
| CYUL | Montreal | 1.537 → 1.158 °C | 1.145 → 0.889 °C | 74.0% / 76.2% | 0.1547 → 0.0892 | +23.52% | 88 | PASS |
| EGCC | Manchester | 1.153 → 0.740 °C | 1.096 → 0.996 °C | 80.1% / 72.9% | 0.1602 → 0.0956 | +22.47% | 106 | PASS |
| CYOW | Ottawa | 1.337 → 0.985 °C | 1.198 → 1.013 °C | 79.0% / 77.3% | 0.1934 → 0.0898 | +20.87% | 76 | PASS |
| YPPH | Perth | 1.356 → 0.815 °C | 1.292 → 1.280 °C | 80.0% / 76.1% | 0.1278 → 0.0762 | +20.42% | 78 | PASS |
| YBBN | Brisbane | 1.061 → 0.827 °C | 0.996 → 0.850 °C | 79.0% / 76.2% | 0.2762 → 0.1450 | +18.37% | 99 | PASS |
| YMML | Melbourne | 1.196 → 0.817 °C | 1.049 → 1.000 °C | 77.9% / 76.8% | 0.1989 → 0.1261 | +18.21% | 87 | PASS |
| SKBO | Bogota | 1.355 → 0.925 °C | 1.619 → 1.601 °C | 75.1% / 76.2% | 0.3260 → 0.2054 | +16.44% | 117 | PASS |
| VECC | Kolkata | 1.241 → 0.925 °C | 1.828 → 1.703 °C | 81.2% / 79.0% | 0.1934 → 0.1315 | +16.14% | 122 | PASS |
| CYYC | Calgary | 1.818 → 1.320 °C | 1.259 → 1.198 °C | 74.6% / 76.2% | 0.2044 → 0.0885 | +16.13% | 56 | PASS |
| LROP | Bucharest | 1.250 → 1.067 °C | 1.067 → 0.889 °C | 74.6% / 80.1% | 0.2099 → 0.1196 | +15.71% | 74 | PASS |
| OERK | Riyadh | 0.701 → 0.490 °C | 1.311 → 1.293 °C | 77.9% / 74.6% | 0.0166 → 0.0083 | +15.68% | 3 | PASS — LOW RAIN |
| LPPT | Lisbon | 1.068 → 0.878 °C | 0.906 → 0.793 °C | 76.1% / 76.7% | 0.1444 → 0.0593 | +15.09% | 30 | PASS |
| SCEL | Santiago | 1.491 → 1.419 °C | 1.615 → 1.225 °C | 84.0% / 77.9% | 0.2320 → 0.0834 | +14.49% | 46 | PASS |
| DTTA | Tunis | 1.735 → 1.249 °C | 1.053 → 1.053 °C | 81.2% / 79.0% | 0.1934 → 0.0693 | +13.98% | 23 | **FAIL** |
| VGHS | Dhaka | 1.191 → 1.061 °C | 1.128 → 0.942 °C | 79.8% / 82.0% | 0.2697 → 0.1350 | +13.66% | 101 | PASS |
| EDDH | Hamburg | 1.195 → 0.905 °C | 0.983 → 0.955 °C | 74.6% / 74.6% | 0.1271 → 0.0846 | +13.58% | 112 | PASS |
| SPJC | Lima | 2.258 → 1.006 °C | 2.004 → 2.573 °C | 78.5% / 79.0% | 0.2707 → 0.1432 | +13.53% | 30 | **FAIL** |
| LOWW | Vienna | 1.019 → 0.953 °C | 1.422 → 1.130 °C | 79.0% / 72.9% | 0.1547 → 0.0985 | +13.49% | 70 | PASS |
| LTBJ | Izmir | 1.039 → 0.940 °C | 1.745 → 1.445 °C | 74.0% / 76.2% | 0.1160 → 0.0373 | +13.35% | 28 | PASS |
| OJAI | Amman | 0.658 → 0.633 °C | 1.467 → 1.156 °C | 74.7% / 78.3% | 0.0241 → 0.0202 | +12.54% | 3 | PASS — LOW RAIN |
| VOBL | Bengaluru | 0.874 → 0.816 °C | 0.698 → 0.574 °C | 77.3% / 79.6% | 0.3757 → 0.1818 | +12.22% | 79 | PASS |
| LKPR | Prague | 0.914 → 0.871 °C | 1.161 → 0.947 °C | 76.2% / 76.8% | 0.1823 → 0.1158 | +11.57% | 79 | PASS |
| OEDF | Dammam | 1.018 → 0.978 °C | 1.106 → 0.897 °C | 73.5% / 75.7% | 0.0166 → 0.0047 | +11.38% | 2 | PASS — LOW RAIN |
| SGAS | Asuncion | 1.682 → 1.483 °C | 1.313 → 1.292 °C | 76.2% / 78.5% | 0.1934 → 0.1054 | +6.75% | 68 | PASS |
| SUMU | Montevideo | 0.999 → 0.986 °C | 1.224 → 1.197 °C | 79.6% / 79.6% | 0.2044 → 0.1057 | +1.76% | 88 | PASS |
| VOHS | Hyderabad | 1.180 → 1.036 °C | 0.881 → 0.977 °C | 74.6% / 76.8% | 0.2873 → 0.1726 | +0.65% | 93 | **FAIL** |

Tunis's low MAE equals raw ECMWF's to three decimals but is not lower at full precision.

</details>

<details>
<summary><b>Table of 57 kept Phase 9 airports (wind, pressure and humidity)</b></summary>

| Airport | City | Wind kt (80%) | Pressure hPa (80%) | Humidity % (80%) | Improvement | Result |
|---|---|---:|---:|---:|---:|---|
| VABB | Mumbai | 6.275 → 1.781 (73.5%) | N/A | 7.309 → 3.192 (65.7%) | +63.97% | INCOMPLETE |
| ORBI | Baghdad | 4.408 → 1.556 (77.5%) | N/A | 6.226 → 2.318 (72.8%) | +63.73% | INCOMPLETE |
| GMMN | Casablanca | 3.886 → 1.257 (77.3%) | N/A | 8.142 → 3.368 (76.2%) | +63.15% | INCOMPLETE |
| SEGU | Guayaquil | 5.911 → 1.736 (71.7%) | N/A | 7.525 → 3.557 (76.7%) | +61.68% | INCOMPLETE |
| YSSY | Sydney | 10.158 → 2.069 (74.6%) | N/A | 7.729 → 4.351 (75.7%) | +61.67% | INCOMPLETE |
| LEBL | Barcelona | 7.064 → 2.219 (79.6%) | N/A | 11.465 → 5.243 (74.0%) | +61.43% | INCOMPLETE |
| CYYC | Calgary | 7.482 → 2.503 (77.9%) | 2.496 → 0.725 (74.6%) | 8.686 → 5.589 (74.6%) | +57.72% | PASS |
| LGAV | Athens | 4.083 → 1.682 (74.6%) | N/A | 7.288 → 3.329 (75.1%) | +56.56% | INCOMPLETE |
| OTHH | Doha | 5.723 → 1.706 (76.2%) | N/A | 5.542 → 3.182 (78.5%) | +56.39% | INCOMPLETE |
| LTBJ | Izmir | 8.837 → 1.998 (75.1%) | N/A | 4.573 → 3.332 (77.3%) | +52.26% | INCOMPLETE |
| SBGL | Rio de Janeiro | 5.434 → 2.374 (77.9%) | N/A | 5.198 → 2.837 (76.2%) | +50.87% | INCOMPLETE |
| DIAP | Abidjan | 3.847 → 1.277 (80.9%) | N/A | 3.541 → 2.312 (79.0%) | +50.75% | INCOMPLETE |
| OOMS | Muscat | 2.659 → 1.860 (81.2%) | N/A | 27.869 → 8.045 (80.7%) | +50.59% | INCOMPLETE |
| DAAG | Algiers | 5.072 → 1.718 (73.5%) | N/A | 5.597 → 3.742 (74.6%) | +49.64% | INCOMPLETE |
| VOMM | Chennai | 3.717 → 1.339 (76.8%) | N/A | 4.935 → 3.214 (72.9%) | +49.42% | INCOMPLETE |
| SBFZ | Fortaleza | 5.624 → 1.304 (82.3%) | N/A | 2.433 → 1.899 (82.9%) | +49.38% | INCOMPLETE |
| SBBR | Brasilia | 3.831 → 1.678 (71.8%) | N/A | 7.332 → 4.579 (74.6%) | +46.87% | INCOMPLETE |
| SBRF | Recife | 3.420 → 1.280 (81.8%) | N/A | 3.592 → 2.502 (84.5%) | +46.46% | INCOMPLETE |
| YBBN | Brisbane | 5.597 → 1.660 (74.6%) | N/A | 4.518 → 3.599 (79.6%) | +45.34% | INCOMPLETE |
| YMML | Melbourne | 8.000 → 2.071 (74.6%) | N/A | 4.044 → 3.387 (75.7%) | +45.18% | INCOMPLETE |
| SCEL | Santiago | 6.907 → 2.526 (75.1%) | N/A | 6.424 → 4.820 (77.9%) | +44.20% | INCOMPLETE |
| LIRF | Rome | 3.423 → 1.435 (78.3%) | N/A | 7.491 → 5.230 (78.3%) | +44.13% | INCOMPLETE |
| YPPH | Perth | 7.138 → 2.100 (76.1%) | N/A | 3.748 → 3.090 (76.1%) | +44.07% | INCOMPLETE |
| SEQM | Quito | 8.320 → 2.609 (74.4%) | N/A | 5.562 → 4.510 (75.6%) | +43.78% | INCOMPLETE |
| CYVR | Vancouver | 7.569 → 1.881 (77.9%) | 0.469 → 0.415 (74.6%) | 8.128 → 4.796 (75.1%) | +42.58% | PASS |
| CYUL | Montreal | 5.712 → 1.932 (78.5%) | 0.559 → 0.467 (74.6%) | 6.373 → 3.567 (79.0%) | +42.22% | PASS |
| VNKT | Kathmandu | 7.070 → 1.545 (83.3%) | N/A | 5.595 → 5.267 (68.9%) | +42.01% | INCOMPLETE |
| LHBP | Budapest | 5.387 → 1.861 (75.1%) | N/A | 4.761 → 3.879 (80.7%) | +41.99% | INCOMPLETE |
| LKPR | Prague | 5.257 → 1.828 (75.7%) | N/A | 4.537 → 3.792 (77.3%) | +40.83% | INCOMPLETE |
| EDDB | Berlin | 4.701 → 1.502 (76.8%) | N/A | 4.382 → 3.939 (77.9%) | +39.08% | INCOMPLETE |
| HECA | Cairo | 2.117 → 1.359 (78.7%) | N/A | 4.912 → 2.840 (78.2%) | +39.01% | INCOMPLETE |
| VECC | Kolkata | 5.444 → 2.017 (79.0%) | N/A | 3.748 → 3.239 (75.1%) | +38.27% | INCOMPLETE |
| LOWW | Vienna | 5.393 → 1.754 (79.6%) | N/A | 4.775 → 4.359 (74.0%) | +38.10% | INCOMPLETE |
| LPPT | Lisbon | 4.306 → 1.549 (74.4%) | N/A | 3.039 → 2.733 (77.2%) | +37.05% | INCOMPLETE |
| CYEG | Edmonton | 4.119 → 2.524 (78.5%) | 1.736 → 0.727 (77.9%) | 5.533 → 4.756 (77.3%) | +36.96% | PASS |
| VIDP | Delhi | 5.360 → 2.646 (79.0%) | N/A | 5.066 → 3.888 (77.3%) | +36.94% | INCOMPLETE |
| EDDH | Hamburg | 2.938 → 1.518 (75.7%) | N/A | 3.907 → 2.999 (79.0%) | +35.78% | INCOMPLETE |
| SKBO | Bogota | 4.298 → 1.565 (77.9%) | N/A | 5.045 → 4.715 (76.2%) | +35.07% | INCOMPLETE |
| YPAD | Adelaide | 4.270 → 1.755 (77.9%) | N/A | 5.052 → 4.512 (75.7%) | +34.79% | INCOMPLETE |
| SGAS | Asuncion | 5.424 → 2.642 (76.8%) | N/A | 4.600 → 3.793 (74.6%) | +34.42% | INCOMPLETE |
| VCBI | Colombo | 2.949 → 1.472 (76.8%) | N/A | 5.484 → 4.463 (70.2%) | +34.34% | INCOMPLETE |
| SACO | Cordoba | 6.812 → 3.254 (76.2%) | N/A | 4.790 → 4.079 (79.6%) | +33.54% | INCOMPLETE |
| OPLA | Lahore | 4.863 → 3.244 (85.1%) | N/A | 6.500 → 4.313 (84.0%) | +33.47% | INCOMPLETE |
| LROP | Bucharest | 5.385 → 2.063 (75.1%) | N/A | 5.497 → 5.227 (80.7%) | +33.30% | INCOMPLETE |
| GOBD | Dakar | 5.123 → 2.293 (74.6%) | N/A | 4.460 → 4.207 (76.2%) | +30.45% | INCOMPLETE |
| VOBL | Bengaluru | 2.809 → 1.669 (79.6%) | N/A | 4.140 → 3.349 (74.0%) | +29.85% | INCOMPLETE |
| OERK | Riyadh | 1.715 → 1.559 (80.1%) | N/A | 3.717 → 1.882 (67.4%) | +29.21% | INCOMPLETE |
| SLLP | La Paz | 3.658 → 1.805 (72.9%) | N/A | 7.453 → 6.945 (80.7%) | +28.74% | INCOMPLETE |
| VGHS | Dhaka | 5.474 → 3.910 (80.3%) | N/A | 4.454 → 3.265 (75.8%) | +27.63% | INCOMPLETE |
| EGCC | Manchester | 3.048 → 2.504 (73.5%) | N/A | 4.206 → 2.714 (76.8%) | +26.67% | INCOMPLETE |
| SBCF | Belo Horizonte | 4.189 → 2.272 (70.7%) | N/A | 5.435 → 5.029 (77.3%) | +26.62% | INCOMPLETE |
| CYOW | Ottawa | 4.688 → 2.235 (76.8%) | 0.562 → 0.390 (76.8%) | 5.014 → 5.193 (81.2%) | +26.45% | FAIL |
| SKRG | Medellin | 1.906 → 1.241 (77.8%) | N/A | 3.401 → 3.329 (74.6%) | +18.52% | INCOMPLETE |
| OJAI | Amman | 2.678 → 2.082 (73.5%) | N/A | 3.599 → 3.080 (75.9%) | +18.35% | INCOMPLETE |
| OEDF | Dammam | 3.549 → 2.313 (80.7%) | N/A | 3.661 → 3.669 (74.0%) | +17.31% | FAIL |
| SBSV | Salvador | 5.286 → 2.276 (76.2%) | N/A | 3.457 → 4.274 (84.0%) | +16.64% | FAIL |
| SUMU | Montevideo | 4.957 → 2.210 (75.7%) | N/A | 3.588 → 7.027 (76.8%) | −20.23% | FAIL |

FAIL here means the humidity model did not beat ECMWF; that humidity model is not published and the city shows N/A for humidity. Its wind (and Ottawa's pressure) forecasts are published.

</details>

## Project layout

- `data/cities.csv` — 103 cities with country, station, unit, time zone and coordinates.
- `data/phase9_candidates.csv`, `data/phase9_cities.csv` — the Phase 9 candidate list in priority order and the 60 cities chosen for training.
- `src/isobar/data.py` — downloads and cutoff-safe input construction.
- `src/isobar/train.py` — chronological model training and evaluation.
- `src/isobar/predict.py` — daily predictions and rolling ranges.
- `src/isobar/site.py` — static website builder.
- `models/temperature_rain/` — 309 temperature/rain models.
- `models/weather/` — 103 wind, 99 humidity and 14 pressure models.
- `kaggle/` — the Kaggle CPU training notebook builder, the generated Phase 9 notebook and the run status checker.
- `scripts/` — Phase 9 data screen, scoring and publishing, and the model size count.
- `reports/phase9/` — the Phase 9 pre-registration, report, screening table and results.
- `forecasts/latest.json` — latest generated forecasts.
- `history/` — test-period predictions and the live forecast record.
- `.github/workflows/forecast.yml` — hourly cloud run and Pages deployment.

### Forecast history

- `history/test_predictions.csv` — every scored Phase 6, 7 and 9 test-period prediction (2026-06-01 through 2026-11-29) for the 103 public cities, at full precision. Columns: `date` (local forecast day), `station`, `city`, `variable`, `unit`, `best_guess`, `low_80`, `high_80` (the 80% range exactly as scored), `raw_ecmwf`, `actual`. Pressure appears only for the 14 cities with a pressure model, and humidity only for the 99 with a humidity model. For `rain`, `best_guess` is the rain probability, `raw_ecmwf` is 1 when ECMWF IFS forecast at least 0.1 mm and 0 otherwise, `actual` is 1 when rain was reported, and there is no range. These are the original test ranges, before the daily pipeline's containment and 0–100% humidity clipping were added, so 510 ranges exclude their best guess (71 from Phases 6 and 7) and some humidity ranges exceed 100%. Recomputing MAE, Brier score and 80% coverage from this file reproduces every score in the tables above. The original Phase 7 run scored wind at the 35 airports without pressure models but did not save those daily predictions; they were regenerated by rerunning the unchanged Phase 7 wind code, and the rerun's selected settings and test scores match the original run exactly.
- `history/live.csv` — append-only record of daily forecasts as issued: one set of rows per city and forecast day, never rewritten by later runs. Columns: `date`, `station`, `city`, `variable`, `unit`, `best_guess`, `low_80`, `high_80`, `raw_ecmwf`, `issued_at_utc`, `input_cutoff_local`. Observed values are not added; compare against airport observations after the day ends.

## Status and next steps

The hourly pipeline and the public table are in place. Known limits:

* Models are fixed. The daily job does not retrain them.
* No committed code scores `history/live.csv` against observations, so the figures above are test period scores and not a live track record.
* The tests cover range containment, the live record, the Kaggle status check and the input cutoff around daylight saving time changes. The rest of the input logic has no test.
* Pressure is forecast in 14 cities only, humidity is N/A in four, and air quality is not included.
* The 80% ranges often cover less than 80% of outcomes.

Sensible next steps would be scoring the live record, adding tests for the rest of the input logic and reviewing the range widths.

## Model size

Isobar AI's learned parameters are decision tree splits (each a feature and a threshold) and leaf values, not neural network weights.

| Variable | Models | Trees | Split nodes | Leaf values | Splits + leaves |
|---|---:|---:|---:|---:|---:|
| High | 103 | 10,750 | 71,056 | 81,806 | 152,862 |
| Low | 103 | 10,850 | 64,015 | 74,865 | 138,880 |
| Rain | 103 | 7,900 | 43,457 | 51,357 | 94,814 |
| Wind | 103 | 8,400 | 44,142 | 52,542 | 96,684 |
| Humidity | 99 | 13,350 | 84,372 | 97,722 | 182,094 |
| Pressure | 14 | 1,200 | 7,550 | 8,750 | 16,300 |
| **Total** | **525** | **52,450** | **314,592** | **367,042** | **681,634** |

The average model has about 100 trees (99.90) and 699 leaf values (699.13). Counting each split's feature and threshold as two numbers gives 996,226 stored values. Each model also holds one starting value, 525 in all. `scripts/model_size.py` recounts this table from `models/`.

## Licence and credits

**Code:** MIT License; see `LICENSE`.

**Forecasts and trained models:** derived from **CC BY 4.0** data. Any use or redistribution must credit the sources below and follow their terms. The MIT licence applies to the code, not to the underlying weather data or its attribution requirements.

- [Open-Meteo](https://open-meteo.com/) — previous-run forecasts, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its free API is for **non-commercial use**.
- [ECMWF](https://www.ecmwf.int/) — IFS and AIFS forecasts.
- [NOAA GFS](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast) — Global Forecast System forecasts.
- [DWD ICON](https://www.dwd.de/EN/research/weatherforecasting/num_modelling/01_num_weather_prediction_modells/icon_description.html): ICON forecasts.
- [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) — airport METAR observations.

Weather forecasts are estimates, not safety advice. **Built by Faraz Malik.**
