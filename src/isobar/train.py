"""Train and evaluate Isobar's temperature, rain, and weather models.

The chronology is fixed: train through 2025-11-30, select hyperparameters on
2025-12-01..2026-05-31, refit on both periods, and evaluate only on the
untouched period beginning 2026-06-01. Regressors learn the error of the raw
ECMWF IFS forecast; the rain classifier learns the observed rain probability.
"""
from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import time
import traceback
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .cities import CITIES, City, load_cities
from .data import build_inputs

FIRST_DAY = date(2024, 2, 6)
TRAIN_END = date(2025, 11, 30)
TUNE_END = date(2026, 5, 31)
TEST_START = date(2026, 6, 1)
END = date(2026, 11, 29)
DATA_FIRST_DAY = date(2024, 1, 15)

CLOSE = 0.01
ROLL_DAYS = 60
ROLL_MIN = 30
RAIN_THRESHOLD_MM = 0.1

# Ordering is intentional: ties use this exact complexity rule from Phases 6/7.
GRID = [
    dict(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=samples, max_iter=iterations)
    for lr in (0.03, 0.1)
    for leaves in (4, 7, 15)
    for samples in (20, 50)
    for iterations in (50, 100, 200)
]
QUESTIONS = {
    6: {
        "high": {"kind": "reg", "raw": "fc_high_ifs", "observation": "obs_high_by18"},
        "low": {"kind": "reg", "raw": "fc_low_ifs", "observation": "obs_low_by18"},
        "rain_reported": {
            "kind": "clf",
            "raw": "fc_precip_ifs",
            "observation": "obs_rain_by18",
        },
    },
    7: {
        "wind_max": {
            "kind": "reg",
            "raw": "fc_wind_max_ifs",
            "observation": "obs_wind_max",
            "unit": "kt",
            "definition": "daily maximum sustained wind",
        },
        "pressure_mean": {
            "kind": "reg",
            "raw": "fc_pressure_mean_ifs",
            "observation": "obs_pressure_mean",
            "unit": "hPa",
            "definition": "daily mean sea-level pressure",
        },
        "humidity_mean": {
            "kind": "reg",
            "raw": "fc_humidity_mean_ifs",
            "observation": "obs_humidity_mean",
            "unit": "%",
            "definition": "daily mean relative humidity",
        },
    },
}
FAMILIES = {6: "temperature", 7: "weather"}


def complexity(params: dict[str, Any]) -> tuple[float, int, float]:
    """Prefer fewer boosted leaves, more regularization, then lower learning rate."""
    return (
        params["max_leaf_nodes"] * params["max_iter"],
        -params["min_samples_leaf"],
        params["learning_rate"],
    )


def make_model(kind: str, params: dict[str, Any]):
    common = dict(early_stopping=False, random_state=0, **params)
    if kind == "reg":
        return HistGradientBoostingRegressor(loss="absolute_error", **common)
    return HistGradientBoostingClassifier(**common)


def mae(actual: Any, predicted: Any) -> float:
    return float(np.mean(np.abs(np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float))))


def brier(actual: Any, predicted: Any) -> float:
    return float(np.mean((np.asarray(predicted, dtype=float) - np.asarray(actual, dtype=float)) ** 2))


def coverage(actual: Any, lower: Any, upper: Any) -> float:
    actual = np.asarray(actual, dtype=float)
    return float(np.mean((actual >= np.asarray(lower)) & (actual <= np.asarray(upper))))


def pct_improvement(raw: float, model: float) -> float | None:
    return 100 * (raw - model) / raw if raw > 0 else None


def climatology(
    fit_dates: pd.DatetimeIndex, fit_y: Any, test_dates: pd.DatetimeIndex
) -> np.ndarray:
    """Average training observations within +/-7 days of the calendar day."""
    fit_day_of_year = fit_dates.dayofyear.to_numpy()
    values = np.asarray(fit_y, dtype=float)
    predictions = []
    for day in test_dates:
        distance = np.abs(fit_day_of_year - day.dayofyear)
        distance = np.minimum(distance, 366 - distance)
        nearby = values[distance <= 7]
        predictions.append(float(np.mean(nearby)) if len(nearby) else np.nan)
    return np.asarray(predictions)


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def overall_summary(report: dict[str, Any], questions: list[str]) -> dict[str, Any]:
    scored = [
        station
        for station in report["stations"].values()
        if any(question in station.get("questions", {}) for question in questions)
    ]
    wins = {
        question: sum(
            bool(station["questions"][question]["test"]["beats_ecmwf"])
            for station in scored
            if question in station.get("questions", {})
            and "test" in station["questions"][question]
        )
        for question in questions
    }
    available = {
        question: sum(
            question in station.get("questions", {}) and "test" in station["questions"][question]
            for station in scored
        )
        for question in questions
    }
    improvements = [
        test["improvement_pct"]
        for station in scored
        for question, record in station.get("questions", {}).items()
        if question != "rain_reported"
        for test in [record["test"]]
        if test["improvement_pct"] is not None
    ]
    return {
        "airports_scored": len(scored),
        "airports_passed": sum(
            all(
                question in station.get("questions", {})
                and station["questions"][question]["test"]["beats_ecmwf"]
                for question in questions
                if question != "rain_reported"
            )
            and any(question != "rain_reported" for question in questions)
            for station in scored
        ),
        "wins_by_question": wins,
        "available_by_question": available,
        "average_improvement_pct": float(np.mean(improvements)) if improvements else None,
        "failures": report["failures"],
    }


def checkpoint(report: dict[str, Any], output_dir: Path, phase: int) -> None:
    report["summary"] = overall_summary(report, list(QUESTIONS[phase]))
    write_json(output_dir / f"phase{phase}_metrics.json", report)


def regression_range(
    dates: pd.DatetimeIndex,
    test_dates: pd.DatetimeIndex,
    tune_actual: np.ndarray,
    tune_predicted: np.ndarray,
    test_actual: np.ndarray,
    test_predicted: np.ndarray,
    tune_dates: pd.DatetimeIndex,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct D-61..D-2 rolling residual ranges, with tuning-range fallback."""
    tune_residuals = tune_actual - tune_predicted
    q10, q90 = np.percentile(tune_residuals, [10, 90])
    fixed_lower = test_predicted + q10
    fixed_upper = test_predicted + q90

    errors = pd.Series(np.nan, index=dates, dtype=float)
    errors.loc[tune_dates] = tune_residuals
    errors.loc[test_dates] = test_actual - test_predicted
    lower = np.empty(len(test_dates))
    upper = np.empty(len(test_dates))
    window_sizes = np.empty(len(test_dates), dtype=int)
    for index, (day, prediction) in enumerate(zip(test_dates, test_predicted)):
        window = errors.loc[
            day - pd.Timedelta(days=ROLL_DAYS + 1) : day - pd.Timedelta(days=2)
        ].dropna()
        window_sizes[index] = len(window)
        if len(window) >= ROLL_MIN:
            low_error, high_error = np.percentile(window, [10, 90])
            lower[index], upper[index] = prediction + low_error, prediction + high_error
        else:
            lower[index], upper[index] = fixed_lower[index], fixed_upper[index]
    return lower, upper, fixed_lower, fixed_upper, window_sizes, np.array([q10, q90])


def fit_and_score(
    phase: int,
    city: City,
    question: str,
    spec: dict[str, str],
    X: pd.DataFrame,
    truth: pd.DataFrame,
    output_dir: Path,
    pred_out: pd.DataFrame,
) -> dict[str, Any]:
    """Select, refit, save, and score one target without leaking test outcomes."""
    kind = spec["kind"]
    raw = X[spec["raw"]]
    actual = truth[question]
    rows = actual.notna() & raw.notna() & (X.index >= pd.Timestamp(FIRST_DAY))
    Xq = X.loc[rows]
    yq = actual.loc[rows]
    ifs = raw.loc[rows]
    train = Xq.index <= pd.Timestamp(TRAIN_END)
    tune = (Xq.index > pd.Timestamp(TRAIN_END)) & (Xq.index <= pd.Timestamp(TUNE_END))
    test = Xq.index >= pd.Timestamp(TEST_START)
    if not train.any() or not tune.any() or not test.any():
        raise ValueError("empty train, tune, or test period")

    # Every candidate is trained only on the training period and judged on tune.
    target = yq - ifs if kind == "reg" else yq

    def fit_predict(params: dict[str, Any], fit_mask: pd.Series, predict_mask: pd.Series):
        model = make_model(kind, params).fit(Xq.loc[fit_mask], target.loc[fit_mask])
        if kind == "reg":
            prediction = model.predict(Xq.loc[predict_mask]) + ifs.loc[predict_mask].to_numpy()
        else:
            prediction = model.predict_proba(Xq.loc[predict_mask])[:, 1]
        return model, prediction

    metric = mae if kind == "reg" else brier
    trials = [
        (metric(yq.loc[tune], fit_predict(params, train, tune)[1]), params)
        for params in GRID
    ]
    best = min(score for score, _ in trials)
    selected_score, params = min(
        (trial for trial in trials if trial[0] <= best * (1 + CLOSE)),
        key=lambda trial: complexity(trial[1]),
    )

    _, tune_prediction = fit_predict(params, train, tune)
    final, test_prediction = fit_predict(params, train | tune, test)
    _, train_prediction = fit_predict(params, train | tune, train)
    fit_dates = Xq.index[train | tune]
    artifact = {
        "model": final,
        "features": list(X.columns),
        "params": params,
        "station": city.code,
        "question": question,
        "unit": city.unit if phase == 6 else spec["unit"],
        "target": "error of ECMWF IFS" if kind == "reg" else "rain reported",
        **({"definition": spec["definition"]} if "definition" in spec else {}),
        "trained_on": f"{fit_dates.min().date()}..{fit_dates.max().date()}",
    }
    joblib.dump(artifact, output_dir / f"phase{phase}_{city.code}_{question}.joblib")

    record: dict[str, Any] = {
        "n_train": int(train.sum()),
        "n_tune": int(tune.sum()),
        "n_test": int(test.sum()),
        "params": params,
        "unit": artifact["unit"],
        "tune_score_chosen": round(selected_score, 4),
        "tune_score_best": round(best, 4),
    }
    test_actual = yq.loc[test].to_numpy()
    test_dates = Xq.index[test]
    raw_test = ifs.loc[test].to_numpy()
    if kind == "reg":
        lower, upper, fixed_lower, fixed_upper, window_sizes, fixed_errors = regression_range(
            X.index,
            test_dates,
            yq.loc[tune].to_numpy(),
            tune_prediction,
            test_actual,
            test_prediction,
            Xq.index[tune],
        )
        months = test_dates.to_period("M").astype(str)
        inside = (test_actual >= lower) & (test_actual <= upper)
        record["rolling_range"] = {
            "window_days": ROLL_DAYS,
            "min_errors": ROLL_MIN,
            "errors_in_window_min": int(window_sizes.min()),
            "errors_in_window_mean": round(float(window_sizes.mean()), 1),
            "fallback_days": int((window_sizes < ROLL_MIN).sum()),
            "coverage_by_month": {
                month: round(100 * float(inside[months == month].mean()), 1)
                for month in sorted(set(months))
            },
        }
        persistence = Xq.loc[test, spec["observation"]].to_numpy()
        persistence_ok = ~np.isnan(persistence)
        climate = climatology(fit_dates, yq.loc[train | tune], test_dates)
        climate_ok = ~np.isnan(climate)
        model_mae = mae(test_actual, test_prediction)
        raw_mae = mae(test_actual, raw_test)
        record["test"] = {
            "model_mae": round(model_mae, 3),
            "ecmwf_raw_mae": round(raw_mae, 3),
            # Compare full-precision scores, not their rounded display values.
            "beats_ecmwf": bool(model_mae < raw_mae),
            "improvement_pct": pct_improvement(raw_mae, model_mae),
            "persistence_mae": round(mae(test_actual[persistence_ok], persistence[persistence_ok]), 3)
            if persistence_ok.any()
            else None,
            "persistence_n": int(persistence_ok.sum()),
            "climatology_mae": round(mae(test_actual[climate_ok], climate[climate_ok]), 3)
            if climate_ok.any()
            else None,
            "climatology_n": int(climate_ok.sum()),
            "model_in_80pct_range": round(100 * coverage(test_actual, lower, upper), 1),
            "model_range_width": round(float(np.mean(upper - lower)), 2),
            "model_bias": round(float(np.mean(test_prediction - test_actual)), 3),
            "ecmwf_bias": round(float(np.mean(raw_test - test_actual)), 3),
        }
        if phase == 6:
            raw_residuals = (yq.loc[train | tune] - ifs.loc[train | tune]).to_numpy()
            raw_q10, raw_q90 = np.percentile(raw_residuals, [10, 90])
            record["test"].update(
                {
                    "phase3_fixed_range_coverage": round(
                        100 * coverage(test_actual, fixed_lower, fixed_upper), 1
                    ),
                    "phase3_fixed_range_width": round(float(np.mean(fixed_upper - fixed_lower)), 2),
                    "ecmwf_in_80pct_range": round(
                        100 * coverage(test_actual, raw_test + raw_q10, raw_test + raw_q90), 1
                    ),
                    "ecmwf_range_width": round(float(raw_q90 - raw_q10), 2),
                }
            )
        record["train_years_model_mae"] = round(mae(yq.loc[train], train_prediction), 3)
        record["tune_model_mae"] = round(mae(yq.loc[tune], tune_prediction), 3)
        pred_out[f"{question}_actual"] = actual
        pred_out.loc[test_dates, f"{question}_model"] = test_prediction
        pred_out.loc[test_dates, f"{question}_low80"] = lower
        pred_out.loc[test_dates, f"{question}_high80"] = upper
        if phase == 6:
            pred_out.loc[test_dates, f"{question}_low80_phase3"] = fixed_lower
            pred_out.loc[test_dates, f"{question}_high80_phase3"] = fixed_upper
        pred_out.loc[test_dates, f"{question}_ecmwf"] = raw_test
    else:
        raw_probability = (raw_test >= RAIN_THRESHOLD_MM).astype(float)
        monthly_rate = yq.loc[train | tune].groupby(fit_dates.month).mean()
        climate = test_dates.month.map(monthly_rate).to_numpy()
        persistence = Xq.loc[test, spec["observation"]].to_numpy()
        persistence_ok = ~np.isnan(persistence)
        model_brier = brier(test_actual, test_prediction)
        raw_brier = brier(test_actual, raw_probability)
        record["test"] = {
            "model_brier": round(model_brier, 4),
            "ecmwf_raw_brier": round(raw_brier, 4),
            "beats_ecmwf": bool(model_brier < raw_brier),
            "improvement_pct": pct_improvement(raw_brier, model_brier),
            "persistence_brier": round(
                brier(test_actual[persistence_ok], persistence[persistence_ok]), 4
            )
            if persistence_ok.any()
            else None,
            "persistence_n": int(persistence_ok.sum()),
            "monthly_rate_brier": round(brier(test_actual, climate), 4),
            "rain_days_test": int(test_actual.sum()),
            "rain_share_test_pct": round(100 * float(test_actual.mean()), 1),
        }
        record["rain_days_train_tune"] = int(yq.loc[train | tune].sum())
        record["train_years_model_brier"] = round(brier(yq.loc[train], train_prediction), 4)
        pred_out[f"{question}_actual"] = actual
        pred_out.loc[test_dates, f"{question}_model"] = test_prediction
        pred_out.loc[test_dates, f"{question}_ecmwf_raw"] = raw_probability
    return record


def train_airport(phase: int, city: City, output_dir: Path, data=None) -> dict[str, Any]:
    """Train all available targets for one airport and save partial progress.

    `data` is an already built (inputs, truth) pair, so several phases can share
    one download; it is built here when omitted.
    """
    started = time.monotonic()
    station: dict[str, Any] = {
        "city": city.city,
        "country": city.country,
        "time_zone": city.time_zone,
        "questions": {},
        "question_errors": {},
    }
    if phase == 6:
        station["unit"] = city.unit
    inputs, truth = data or build_inputs(city, DATA_FIRST_DAY, END, training=True)
    X = inputs[FAMILIES[phase]]
    if not isinstance(X.index, pd.DatetimeIndex):
        raise TypeError(f"{FAMILIES[phase]} inputs must have a DatetimeIndex")
    if not truth.index.equals(X.index):
        truth = truth.reindex(X.index)
    pred_out = pd.DataFrame(index=X.index)
    pred_out.index.name = X.index.name or "date"
    for question, spec in QUESTIONS[phase].items():
        try:
            station["questions"][question] = fit_and_score(
                phase, city, question, spec, X, truth, output_dir, pred_out
            )
        except Exception as exc:
            station["question_errors"][question] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            print(
                f"UNAVAILABLE {city.code} {question}: {type(exc).__name__}: {exc}; continuing",
                flush=True,
            )
    if not pred_out.empty and len(pred_out.columns):
        pred_out.to_csv(output_dir / f"phase{phase}_test_predictions_{city.code}.csv")
    station["elapsed_seconds"] = round(time.monotonic() - started, 1)
    write_json(output_dir / f"phase{phase}_{city.code}_metrics.json", station)
    return station


def new_report(phase: int) -> dict[str, Any]:
    return {
        "method": f"Phase {phase}: fixed chronological selection and rolling-range protocol",
        "stations": {},
        "failures": {},
        "periods": {
            "first_day": FIRST_DAY.isoformat(),
            "train_end": TRAIN_END.isoformat(),
            "tune_end": TUNE_END.isoformat(),
            "test": f"{TEST_START.isoformat()}..{END.isoformat()}",
        },
        "pass_rule": "full-precision model score below raw ECMWF IFS score for every phase target",
    }


def load_report(phase: int, output_dir: Path, resume: bool) -> dict[str, Any]:
    path = output_dir / f"phase{phase}_metrics.json"
    if resume and path.exists():
        report = json.loads(path.read_text(encoding="utf-8"))
        report.pop("summary", None)
        return report
    return new_report(phase)


def record_error(phase: int, city: City, report: dict[str, Any], output_dir: Path, exc: Exception) -> None:
    report["failures"][city.code] = {"type": type(exc).__name__, "message": str(exc)}
    station = {
        "city": city.city,
        "country": city.country,
        "time_zone": city.time_zone,
        "questions": {},
        "question_errors": {},
        "error": report["failures"][city.code],
    }
    report["stations"][city.code] = station
    write_json(output_dir / f"phase{phase}_{city.code}_metrics.json", station)
    print(f"ERROR {city.code} phase {phase}: {type(exc).__name__}: {exc}; continuing", flush=True)
    traceback.print_exc()


def run(
    phases: list[int],
    output_dir: Path,
    airports: list[str] | None = None,
    cities: dict[str, City] | None = None,
    resume: bool = False,
) -> dict[int, dict[str, Any]]:
    """Train every phase for each airport, downloading each airport's data once.

    With `resume`, airports already trained without an error in an existing
    phase report are skipped; the report is saved after every airport.
    """
    cities = cities or CITIES
    output_dir.mkdir(parents=True, exist_ok=True)
    phases = sorted(set(phases))
    requested = airports or list(cities)
    unknown = sorted(set(requested) - set(cities))
    if unknown:
        raise ValueError(f"unknown airport code(s): {', '.join(unknown)}")
    # Preserve command-line order while avoiding accidental duplicate training.
    codes = list(dict.fromkeys(requested))
    reports = {phase: load_report(phase, output_dir, resume) for phase in phases}
    for phase in phases:
        checkpoint(reports[phase], output_dir, phase)
    for number, code in enumerate(codes, 1):
        city = cities[code]
        todo = [
            phase for phase in phases
            if not (resume and code in reports[phase]["stations"]
                    and "error" not in reports[phase]["stations"][code])
        ]
        if not todo:
            print(f"already trained: {code}", flush=True)
            continue
        print(f"\n===== {number}/{len(codes)} {code} {city.city} =====", flush=True)
        try:
            data = build_inputs(city, DATA_FIRST_DAY, END, training=True)
        except Exception as exc:
            for phase in todo:
                record_error(phase, city, reports[phase], output_dir, exc)
                checkpoint(reports[phase], output_dir, phase)
            continue
        for phase in todo:
            report = reports[phase]
            report["failures"].pop(code, None)
            try:
                station = train_airport(phase, city, output_dir, data)
                report["stations"][code] = station
                if station["question_errors"]:
                    report["failures"][code] = {
                        "type": "DataUnavailable",
                        "message": station["question_errors"],
                    }
            except Exception as exc:
                record_error(phase, city, report, output_dir, exc)
            checkpoint(report, output_dir, phase)
    return reports


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--phase", type=int, action="append", required=True, choices=(6, 7),
        help="phase to train; repeat to train both from one download per airport",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cities", type=Path, help="city list CSV (default: data/cities.csv)")
    parser.add_argument("--resume", action="store_true",
                        help="skip airports already trained without error in the output directory")
    parser.add_argument(
        "--airport",
        action="append",
        metavar="CODE",
        help="train only this station code; repeat to select several (default: all cities)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cities = load_cities(args.cities, expected=None) if args.cities else None
    run(args.phase, args.output_dir, args.airport, cities, args.resume)


if __name__ == "__main__":
    main()
