"""Daily local predictions for every city in data/cities.csv. No training happens here."""
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .cities import CITIES, ROOT, City
from .data import MODELS, build_inputs, target_day
from .train import RAIN_THRESHOLD_MM

FORECAST_DIR = ROOT / "forecasts"
LATEST = FORECAST_DIR / "latest.json"
LIVE_HISTORY = ROOT / "history" / "live.csv"
LIVE_FIELDS = ("date", "station", "city", "variable", "unit", "best_guess", "low_80", "high_80",
               "raw_ecmwf", "issued_at_utc", "input_cutoff_local")
MODEL_ROOT = ROOT / "models"
ROLL_DAYS, ROLL_MIN = 60, 30
TRAINED_THROUGH = date(2026, 5, 31)
RAIN_DEFINITION = "rain reported at the airport (rain, drizzle, showers or thunderstorm rain)"
TARGETS = {
    "wind_max": ("weather", "kt", 2),
    "pressure_mean": ("weather", "hPa", 2),
    "humidity_mean": ("weather", "%", 1),
}
TARGET_NAMES = {"wind_max": "wind", "pressure_mean": "pressure", "humidity_mean": "humidity"}


class RangeContainmentError(RuntimeError):
    """A point forecast fell outside its own uncertainty range."""


def validate_target(question, target):
    best = target["best_guess"]
    low, high = target["range_80pct"]
    if not low <= best <= high:
        raise RangeContainmentError(
            f"{question}: best guess {best} is outside its 80% range [{low}, {high}]")


def validate_entry(entry):
    """Check every ranged variable before a successful forecast can be saved."""
    if entry.get("status") != "ok":
        return
    for question, target in entry.items():
        if isinstance(target, dict) and "range_80pct" in target:
            validate_target(question, target)


def load_models(code):
    """Load only models that passed the fixed out-of-sample selection rules."""
    models = {"temperature": {}, "weather": {}}
    for question in ("high", "low", "rain_reported"):
        path = MODEL_ROOT / "temperature_rain" / f"phase6_{code}_{question}.joblib"
        models["temperature"][question] = joblib.load(path)
    for question in ("wind_max", "humidity_mean", "pressure_mean"):
        path = MODEL_ROOT / "weather" / f"phase7_{code}_{question}.joblib"
        if path.exists():
            models["weather"][question] = joblib.load(path)
    return models


def predict_frames(models, inputs):
    """Apply each artifact to its own recorded feature list and add the IFS baseline."""
    temperature = pd.DataFrame(index=inputs["temperature"].index)
    for question in ("high", "low"):
        artifact = models["temperature"][question]
        ifs = inputs["temperature"][f"fc_{question}_ifs"]
        temperature[question] = np.nan
        ok = ifs.notna()
        if ok.any():
            temperature.loc[ok, question] = (
                artifact["model"].predict(inputs["temperature"].loc[ok, artifact["features"]]) + ifs[ok].to_numpy())
        temperature[f"{question}_ecmwf"] = ifs
    rain = models["temperature"]["rain_reported"]
    ok = inputs["temperature"]["fc_precip_ifs"].notna()
    temperature["rain"] = np.nan
    if ok.any():
        temperature.loc[ok, "rain"] = rain["model"].predict_proba(
            inputs["temperature"].loc[ok, rain["features"]])[:, 1]

    weather = pd.DataFrame(index=inputs["weather"].index)
    for question, artifact in models["weather"].items():
        ifs = inputs["weather"][f"fc_{question}_ifs"]
        weather[question] = np.nan
        ok = ifs.notna()
        if ok.any():
            weather.loc[ok, question] = (
                artifact["model"].predict(inputs["weather"].loc[ok, artifact["features"]]) + ifs[ok].to_numpy())
        weather[f"{question}_ecmwf"] = ifs
    return temperature, weather


def range_for(question, row, predictions, truth, window, unit, decimals, bounds=None):
    """Best guess plus the 10th–90th percentiles of the previous 60 days' errors."""
    errors = (truth.loc[window, question] - predictions.loc[window, question]).dropna()
    if len(errors) < ROLL_MIN:
        raise RuntimeError(f"only {len(errors)} past {question} errors; {ROLL_MIN} required")
    low, high = np.percentile(errors, [10, 90])
    best = float(row[question])
    lower, upper = best + low, best + high
    if bounds is not None:
        minimum, maximum = bounds
        best = min(max(best, minimum), maximum)
        lower = min(max(lower, minimum), maximum)
        upper = min(max(upper, minimum), maximum)
    # Error percentiles can both be positive or both negative. Always include the
    # point forecast, independently of physical clipping and display rounding.
    lower, upper = min(lower, best), max(upper, best)
    result = {
        "best_guess": round(best, decimals),
        "range_80pct": [round(lower, decimals), round(upper, decimals)],
        "unit": unit,
        "past_errors_used": int(len(errors)),
        "raw_ecmwf": round(float(row[f"{question}_ecmwf"]), decimals),
    }
    validate_target(question, result)
    return result


def predict_airport(city: City, now_utc):
    """Predict one airport using its latest passed local cutoff."""
    target, cutoff = target_day(city, now_utc)
    models = load_models(city.code)
    inputs, truth = build_inputs(city, target - timedelta(days=ROLL_DAYS + 6), target)
    temperature, weather = predict_frames(models, inputs)
    day = pd.Timestamp(target)
    temp_row = inputs["temperature"].loc[day]
    weather_row = inputs["weather"].loc[day]
    for column in ("fc_high_ifs", "fc_low_ifs", "fc_precip_ifs"):
        if pd.isna(temp_row[column]):
            raise RuntimeError(f"required ECMWF input {column} is unavailable for {target}")
    for question in models["weather"]:
        if pd.isna(weather_row[f"fc_{question}_ifs"]):
            raise RuntimeError(f"required ECMWF input fc_{question}_ifs is unavailable for {target}")

    window = pd.date_range(day - pd.Timedelta(days=ROLL_DAYS + 1), day - pd.Timedelta(days=2), freq="D")
    if window[0].date() <= TRAINED_THROUGH:
        raise RuntimeError("the rolling error window reaches into the models' training period")
    unit = f"°{city.unit}"
    high = range_for("high", temperature.loc[day], temperature, truth, window, unit, 1)
    low = range_for("low", temperature.loc[day], temperature, truth, window, unit, 1)
    rain = float(temperature.loc[day, "rain"])
    entry = {
        "status": "ok",
        "airport": city.code,
        "city": city.city,
        "country": city.country,
        "time_zone": city.time_zone,
        "predicting_date": target.isoformat(),
        "input_cutoff_local": cutoff.isoformat(),
        "run_at_utc": now_utc.isoformat(timespec="seconds"),
        "high": high,
        "low": low,
        "rain_chance": round(rain, 4),
        "rain_raw_ecmwf": float(temp_row["fc_precip_ifs"] >= RAIN_THRESHOLD_MM),
        "rain_definition": RAIN_DEFINITION,
    }
    # Only models that beat raw ECMWF are published; other targets show as unavailable.
    for question in ("wind_max", "humidity_mean", "pressure_mean"):
        _family, weather_unit, decimals = TARGETS[question]
        if question in models["weather"]:
            bounds = (0, 100) if question == "humidity_mean" else None
            entry[question] = range_for(
                question, weather.loc[day], weather, truth, window, weather_unit, decimals, bounds)
        else:
            entry[question] = {"status": "unavailable",
                               "reason": f"No qualifying {TARGET_NAMES[question]} model for this airport."}

    missing = {"temperature": [column for column in models["temperature"]["high"]["features"]
                               if pd.isna(temp_row[column])]}
    if models["weather"]:
        features = next(iter(models["weather"].values()))["features"]
        missing["weather"] = [column for column in features if pd.isna(weather_row[column])]
    entry["inputs_missing_for_this_day"] = missing
    rain_text = "under 1%" if rain < 0.005 else f"{rain * 100:.0f}%"

    def best(question, suffix):
        target = entry[question]
        return f"{target['best_guess']}{suffix}" if "best_guess" in target else "N/A"

    summary = (
        f"{city.city} {target.isoformat()}: high {high['best_guess']}{unit} "
        f"({high['range_80pct'][0]}–{high['range_80pct'][1]}), low {low['best_guess']}{unit} "
        f"({low['range_80pct'][0]}–{low['range_80pct'][1]}), {rain_text} chance of rain; "
        f"max wind {best('wind_max', ' kt')}, mean humidity {best('humidity_mean', '%')}."
    )
    entry["summary"] = summary
    validate_entry(entry)
    return entry


def read_latest():
    try:
        return json.loads(LATEST.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {"airports": {}}


def write_airport(code, entry, now_utc):
    """Atomically preserve completed cities when another city fails."""
    validate_entry(entry)
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    data = read_latest()
    data.setdefault("airports", {})[code] = entry
    data["updated_at_utc"] = now_utc.isoformat(timespec="seconds")
    data["note"] = "Each city uses only information available by 18:00 local the day before. 80% ranges use the previous 60 days of errors."
    temporary = LATEST.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, LATEST)


def append_live(entry):
    """Append a successful forecast to the permanent record, once per station and day."""
    if entry.get("status") != "ok":
        return
    key = (entry["predicting_date"], entry["airport"])
    exists = LIVE_HISTORY.exists()
    if exists:
        with LIVE_HISTORY.open(newline="", encoding="utf-8") as handle:
            if any((row["date"], row["station"]) == key for row in csv.DictReader(handle)):
                return
    common = {"date": key[0], "station": key[1], "city": entry["city"],
              "issued_at_utc": entry["run_at_utc"], "input_cutoff_local": entry["input_cutoff_local"]}
    rows = [{**common, "variable": "rain", "unit": "probability", "best_guess": entry["rain_chance"],
             "low_80": "", "high_80": "", "raw_ecmwf": entry["rain_raw_ecmwf"]}]
    for question in ("high", "low", "wind_max", "humidity_mean", "pressure_mean"):
        target = entry[question]
        if "range_80pct" not in target:
            continue
        low, high = target["range_80pct"]
        rows.append({**common, "variable": question, "unit": target["unit"], "best_guess": target["best_guess"],
                     "low_80": low, "high_80": high, "raw_ecmwf": target["raw_ecmwf"]})
    LIVE_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with LIVE_HISTORY.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=LIVE_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="run every city even if its current forecast exists")
    parser.add_argument("--airport", action="append", choices=sorted(CITIES), help="run only this station; repeatable")
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    latest = read_latest().get("airports", {})
    failures = 0
    invalid_range = False
    codes = args.airport or list(CITIES)
    for code in codes:
        city = CITIES[code]
        target, cutoff = target_day(city, now)
        previous = latest.get(code, {})
        if not args.all and previous.get("status") == "ok" and previous.get("predicting_date") == target.isoformat():
            continue
        try:
            print(f"{code}: predicting {target} using cutoff {cutoff.isoformat()}", flush=True)
            entry = predict_airport(city, now)
        except Exception as exc:
            failures += 1
            if isinstance(exc, RangeContainmentError):
                invalid_range = True
            entry = {
                "status": "error", "airport": code, "city": city.city, "country": city.country,
                "predicting_date": target.isoformat(), "input_cutoff_local": cutoff.isoformat(),
                "run_at_utc": now.isoformat(timespec="seconds"), "error": f"{type(exc).__name__}: {exc}",
                "summary": f"{city.city}: no prediction — {type(exc).__name__}: {exc}",
            }
            print(f"ERROR {code}: {entry['error']}", flush=True)
        else:
            print(entry["summary"], flush=True)
        write_airport(code, entry, now)
        append_live(entry)
    print(f"Updated {len(codes) - failures} cities; {failures} errors. Output: {LATEST}", flush=True)
    return 1 if invalid_range else 0


if __name__ == "__main__":
    raise SystemExit(main())
