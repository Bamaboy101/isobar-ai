# Isobar AI

Isobar AI corrects the forecasts of major weather services for **46 cities**, using only information available by **18:00 local time the evening before** to predict the next local day's temperature, rain, wind, humidity and (in nine cities) air pressure.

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
| Coverage | 46 cities, one airport station each, listed in `data/cities.csv` |
| Targets | Daily high, daily low, chance of rain, maximum wind, mean humidity; mean pressure in nine cities |
| Method | Gradient boosting models that correct the error of the raw ECMWF IFS forecast; a classifier for rain |
| Uncertainty | 80% ranges from the errors of the previous 60 days |
| Timing | Inputs stop at 18:00 local the evening before; forecast publication times are assumed from a fixed delay per model |
| Delivery | An hourly GitHub Actions job commits the forecasts and publishes a static table |
| Test result | Beat raw ECMWF IFS on both high and low at 46 of 50 airports, June to November 2026 (see [Test results](#test-results) for the conditions) |

Weather forecasts are estimates, not safety advice. Past test scores do not guarantee future accuracy.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and git. The project requires Python 3.13, which uv downloads for you. No API key is needed.

These commands were run in a fresh clone with an empty home directory on macOS (Intel), and all exited successfully:

```bash
git clone https://github.com/Bamaboy101/isobar-ai.git
cd isobar-ai
uv sync --frozen
# Run the tests (6 tests).
uv run python -m unittest discover -s tests
# Build the static website from the committed forecasts. No downloads.
uv run python -m isobar.site
# Fetch live data and predict one station. --all forces a run even if it is already predicted.
uv run python -m isobar.predict --airport KLGA --all
```

Recompute the temperature wins for the 46 public airports from the committed test predictions. It printed `92 of 92 airport temperature targets beat raw ECMWF`:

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

Estimated usage is **230 requests per day**: 184 Open-Meteo requests and 46 Iowa Environmental Mesonet requests, before limited retries. That is about **2.3% of 10,000 requests/day**. Phase 7 does not add separate daily calls because all forecast variables are fetched together.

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

The 46 public airports are exactly the ones that passed the temperature test on this same test period, so their scores are a selected set and future accuracy may be lower. The files in `history/` cover those 46 only. The figures for the four airports that failed appear only in the table below. For rain, raw ECMWF is a yes or no forecast while the model gives a probability, which favours the model on the Brier score.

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

Only the 46 passing airports are included in the public forecasting pipeline.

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

## Project layout

- `data/cities.csv` — 46 cities with country, station, unit, time zone and coordinates.
- `src/isobar/data.py` — downloads and cutoff-safe input construction.
- `src/isobar/train.py` — chronological model training and evaluation.
- `src/isobar/predict.py` — daily predictions and rolling ranges.
- `src/isobar/site.py` — static website builder.
- `models/temperature_rain/` — 138 temperature/rain models.
- `models/weather/` — 46 wind, 46 humidity and 9 pressure models.
- `forecasts/latest.json` — latest generated forecasts.
- `history/` — test-period predictions and the live forecast record.
- `.github/workflows/forecast.yml` — hourly cloud run and Pages deployment.

### Forecast history

- `history/test_predictions.csv` — every scored Phase 6 and Phase 7 test-period prediction (2026-06-01 through 2026-11-29) for the 46 public cities, at full precision. Columns: `date` (local forecast day), `station`, `city`, `variable`, `unit`, `best_guess`, `low_80`, `high_80` (the 80% range exactly as scored), `raw_ecmwf`, `actual`. Pressure appears only for the 9 cities with a pressure model. For `rain`, `best_guess` is the rain probability, `raw_ecmwf` is 1 when ECMWF IFS forecast at least 0.1 mm and 0 otherwise, `actual` is 1 when rain was reported, and there is no range. These are the original test ranges, before the daily pipeline's containment and 0–100% humidity clipping were added, so 71 ranges exclude their best guess and some humidity ranges exceed 100%. Recomputing MAE, Brier score and 80% coverage from this file reproduces every score in the tables above. The original Phase 7 run scored wind at the 35 airports without pressure models but did not save those daily predictions; they were regenerated by rerunning the unchanged Phase 7 wind code, and the rerun's selected settings and test scores match the original run exactly.
- `history/live.csv` — append-only record of daily forecasts as issued: one set of rows per city and forecast day, never rewritten by later runs. Columns: `date`, `station`, `city`, `variable`, `unit`, `best_guess`, `low_80`, `high_80`, `raw_ecmwf`, `issued_at_utc`, `input_cutoff_local`. Observed values are not added; compare against airport observations after the day ends.

## Status and next steps

The hourly pipeline and the public table are in place. Known limits:

* Models are fixed. The daily job does not retrain them.
* No committed code scores `history/live.csv` against observations, so the figures above are test period scores and not a live track record.
* The tests cover range containment and the live record. The input cutoff logic has no test.
* Pressure is forecast in nine cities only, and air quality is not included.
* The 80% ranges often cover less than 80% of outcomes.

Sensible next steps would be scoring the live record, adding tests for the cutoff logic and reviewing the range widths.

## Model size

Isobar AI's learned parameters are decision tree splits (each a feature and a threshold) and leaf values, not neural network weights.

| Variable | Models | Trees | Split nodes | Leaf values | Splits + leaves |
|---|---:|---:|---:|---:|---:|
| High | 46 | 5,100 | 35,841 | 40,941 | 76,782 |
| Low | 46 | 5,100 | 30,887 | 35,987 | 66,874 |
| Rain | 46 | 3,350 | 15,900 | 19,250 | 35,150 |
| Wind | 46 | 3,750 | 19,317 | 23,067 | 42,384 |
| Humidity | 46 | 6,600 | 39,616 | 46,216 | 85,832 |
| Pressure | 9 | 850 | 4,800 | 5,650 | 10,450 |
| **Total** | **239** | **24,750** | **146,361** | **171,111** | **317,472** |

The average model has about 104 trees (103.56) and 716 leaf values (715.95). Counting each split's feature and threshold as two numbers gives 463,833 stored values. Each model also holds one starting value, 239 in all.

## Licence and credits

**Code:** MIT License; see `LICENSE`.

**Forecasts and trained models:** derived from **CC BY 4.0** data. Any use or redistribution must credit the sources below and follow their terms. The MIT licence applies to the code, not to the underlying weather data or its attribution requirements.

- [Open-Meteo](https://open-meteo.com/) — previous-run forecasts, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Its free API is for **non-commercial use**.
- [ECMWF](https://www.ecmwf.int/) — IFS and AIFS forecasts.
- [NOAA GFS](https://www.ncei.noaa.gov/products/weather-climate-models/global-forecast) — Global Forecast System forecasts.
- [DWD ICON](https://www.dwd.de/EN/research/weatherforecasting/num_modelling/01_num_weather_prediction_modells/icon_description.html): ICON forecasts.
- [Iowa Environmental Mesonet](https://mesonet.agron.iastate.edu/) — airport METAR observations.

Weather forecasts are estimates, not safety advice. **Built by Faraz Malik.**
