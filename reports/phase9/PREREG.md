# Phase 9 pre-registration: more cities

Written 2026-12-27, before any Phase 9 screening or training result was seen. These rules and thresholds do not change after results are seen.

## 1. Candidate list and order

- `data/phase9_candidates.csv` holds 111 candidate cities, one main airport each, in a fixed priority order. Priorities 1–104 are the preferred regions (Africa, South Asia, the Middle East, South America, Australia and New Zealand, Canada, Europe), ordered roughly by metro population. Priorities 105–111 are other large cities and are used only if fewer than 60 preferred candidates qualify.
- Excluded on purpose: the 46 current cities, and the four cities that failed Phase 6 (Paris, Houston, Qingdao, Busan). Trying those again at a different airport would be a second attempt at a city that already failed.
- Coordinates, time zone and IEM network come from IEM station metadata. Every new city uses °C.

## 2. Data screen (Iowa Environmental Mesonet)

- Period: local days 2024-01-01 to 2026-11-29 inclusive (1,064 days).
- A day is **good** when the airport has temperature reports in at least **20 distinct local clock hours**. This matches the daily-target rule in `src/isobar/data.py` (`MIN_HOURS_DAY = 20`).
- A candidate **qualifies** when at least **97.0%** of the days in the period are good. Days with no reports at all count as bad.
- Selection: the first **60** qualifying candidates in priority order go to training. No other screening is applied, and no forecast data or skill is looked at before selection.

## 3. Training (same method as Phases 6 and 7)

- Code: `src/isobar/data.py` and `src/isobar/train.py`, unchanged in method. The same inputs (ECMWF IFS/AIFS, GFS and ICON previous runs and airport reports), 18:00 local cutoff, fixed publication delays, settings grid and tie rule, and 60-day rolling 80% ranges.
- Dates: fit through 2025-11-30, choose settings on 2025-12-01 to 2026-05-31, refit through 2026-05-31, score once on **2026-06-01 to 2026-11-29**. The test period is not looked at before scoring.
- Targets: high, low, rain (Phase 6); wind, humidity, and pressure where the airport reports it (Phase 7).
- Implementation-only changes allowed: one download per city shared by both phases, a `--cities` file option, a resume option, and retrying a city after a rate-limit error. None of these change any input, date or setting.

## 4. Pass mark

- A city is **kept** when, on the test period, the model's full-precision MAE is below raw ECMWF IFS's MAE for **both** daily high and daily low.
- Every other city is **dropped** and listed with its reason: high not better, low not better, both not better, or a data or training error.
- Rain does not decide pass or fail, as in Phase 6. A kept city with fewer than 20 rain days in the test period gets the label "LOW RAIN", matching the existing table (labelled cities have 0–16 rain days; the smallest unlabelled count is 20).
- For kept cities, a wind, humidity or pressure model is published only if it beats raw ECMWF IFS on the test period, as in Phase 7. Otherwise that cell shows N/A.

## 5. Reported figures

- Pass and fail counts, and the average improvement over ECMWF computed the same way as Phases 6 and 7 (mean of the per-target % improvements, rain excluded).
- New totals for cities, models and model parameters, counted the same way as the existing "Model size" section.
