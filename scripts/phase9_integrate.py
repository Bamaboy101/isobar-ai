"""Score Phase 9 against the pre-registered pass mark and publish passing cities.

    uv run python scripts/phase9_integrate.py --run-dir DIR [--run-dir DIR2 ...]          # results + tables
    uv run python scripts/phase9_integrate.py --run-dir DIR [--run-dir DIR2 ...] --apply  # also publish

Several run directories (separate Kaggle runs) are merged in order; a later
directory wins for a city trained in more than one.

Pass mark (reports/phase9/PREREG.md): keep a city only if the model's full-precision
test MAE beats raw ECMWF IFS on both daily high and daily low. For kept cities a
wind, humidity or pressure model is published only if it beats raw ECMWF IFS.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "phase9"
WEATHER = ("wind_max", "pressure_mean", "humidity_mean")
TEST_START, TEST_END = "2026-06-01", "2026-11-29"
LOW_RAIN_DAYS = 20
VARIABLE_ORDER = ["high", "low", "rain", "wind_max", "humidity_mean", "pressure_mean"]


MERGED = ROOT / "training-output" / "phase9" / "merged"


def merge(run_dirs: list[Path]) -> Path:
    """Copy every run's files into one directory with combined phase reports."""
    if MERGED.exists():
        shutil.rmtree(MERGED)
    MERGED.mkdir(parents=True)
    reports: dict[int, dict] = {}
    for run_dir in run_dirs:
        for path in run_dir.iterdir():
            if path.name in ("phase6_metrics.json", "phase7_metrics.json"):
                phase = int(path.name[5])
                report = json.loads(path.read_text(encoding="utf-8"))
                merged = reports.setdefault(phase, {**report, "stations": {}, "failures": {}})
                for code, station in report["stations"].items():
                    merged["stations"][code] = station
                    merged["failures"].pop(code, None)
                    if code in report["failures"]:
                        merged["failures"][code] = report["failures"][code]
            elif path.is_file():
                shutil.copy2(path, MERGED / path.name)
    for phase, report in reports.items():
        report.pop("summary", None)
        (MERGED / f"phase{phase}_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return MERGED


def load(run_dir: Path, phase: int) -> dict:
    return json.loads((run_dir / f"phase{phase}_metrics.json").read_text(encoding="utf-8"))["stations"]


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def score(cities: list[dict], run_dir: Path) -> list[dict]:
    phase6, phase7 = load(run_dir, 6), load(run_dir, 7)
    results = []
    for city in cities:
        code = city["station_code"]
        six = phase6.get(code, {})
        seven = phase7.get(code, {})
        result = {"code": code, "city": city["city"], "country": city["country"]}
        questions = six.get("questions", {})
        if "high" not in questions or "low" not in questions:
            error = six.get("error") or six.get("question_errors") or "not trained"
            result.update({"passed": False, "reason": f"data or training error: {json.dumps(error)[:300]}"})
            results.append(result)
            continue
        high, low = questions["high"]["test"], questions["low"]["test"]
        beats = {"high": high["beats_ecmwf"], "low": low["beats_ecmwf"]}
        passed = all(beats.values())
        reason = "" if passed else {
            (False, True): "high not better than raw ECMWF",
            (True, False): "low not better than raw ECMWF",
            (False, False): "neither high nor low better than raw ECMWF",
        }[(beats["high"], beats["low"])]
        rain = questions.get("rain_reported", {}).get("test")
        weather = {}
        for question in WEATHER:
            record = seven.get("questions", {}).get(question)
            if record:
                weather[question] = record["test"]
        result.update({
            "passed": passed, "reason": reason, "unit": six.get("unit", "C"),
            "high": high, "low": low, "rain": rain, "weather": weather,
            "phase6_improvement_pct": mean([high["improvement_pct"], low["improvement_pct"]]),
            "phase7_improvement_pct": mean([t["improvement_pct"] for t in weather.values()]),
            "weather_errors": seven.get("question_errors", {}) or seven.get("error"),
        })
        results.append(result)
    return results


def tables(results: list[dict]) -> str:
    unit = "°C"
    lines = ["### Phase 9 temperature and rain (all trained cities)", "",
             "| Airport | City | High raw → model | Low raw → model | 80% coverage high / low "
             "| Rain Brier raw → model | Improvement | Rain days | Result |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    trained = sorted((r for r in results if "high" in r), key=lambda r: -r["phase6_improvement_pct"])
    for r in trained:
        h, l, rain = r["high"], r["low"], r["rain"]
        days = rain["rain_days_test"] if rain else None
        verdict = "PASS" if r["passed"] else "**FAIL**"
        if r["passed"] and days is not None and days < LOW_RAIN_DAYS:
            verdict += " — LOW RAIN"
        rain_text = f"{rain['ecmwf_raw_brier']:.4f} → {rain['model_brier']:.4f}" if rain else "N/A"
        lines.append(
            f"| {r['code']} | {r['city']} | {h['ecmwf_raw_mae']:.3f} → {h['model_mae']:.3f} {unit} "
            f"| {l['ecmwf_raw_mae']:.3f} → {l['model_mae']:.3f} {unit} "
            f"| {h['model_in_80pct_range']:.1f}% / {l['model_in_80pct_range']:.1f}% | {rain_text} "
            f"| {r['phase6_improvement_pct']:+.2f}% | {days if days is not None else 'N/A'} | {verdict} |")
    errors = [r for r in results if "high" not in r]
    for r in errors:
        lines.append(f"| {r['code']} | {r['city']} | — | — | — | — | — | — | **FAIL** (data) |")
    lines += ["", "### Phase 9 wind, pressure and humidity (kept cities)", "",
              "| Airport | City | Wind kt (80%) | Pressure hPa (80%) | Humidity % (80%) | Improvement | Result |",
              "|---|---|---:|---:|---:|---:|---|"]
    kept = sorted((r for r in results if r["passed"]), key=lambda r: -(r["phase7_improvement_pct"] or -1e9))
    for r in kept:
        cells = []
        for question in WEATHER:
            t = r["weather"].get(question)
            cells.append("N/A" if t is None else
                         f"{t['ecmwf_raw_mae']:.3f} → {t['model_mae']:.3f} ({t['model_in_80pct_range']:.1f}%)")
        wins = [t["beats_ecmwf"] for t in r["weather"].values()]
        verdict = "FAIL" if not all(wins) else ("PASS" if "pressure_mean" in r["weather"] else "INCOMPLETE")
        improvement = r["phase7_improvement_pct"]
        lines.append(f"| {r['code']} | {r['city']} | {' | '.join(cells)} | "
                     f"{'N/A' if improvement is None else f'{improvement:+.2f}%'} | {verdict} |")
    return "\n".join(lines) + "\n"


def summary(results: list[dict]) -> dict:
    trained = [r for r in results if "high" in r]
    kept = [r for r in results if r["passed"]]
    published = {q: sum(q in r["weather"] and r["weather"][q]["beats_ecmwf"] for r in kept) for q in WEATHER}
    available = {q: sum(q in r["weather"] for r in kept) for q in WEATHER}
    return {
        "cities_screened_and_selected": len(results),
        "trained": len(trained),
        "passed": len(kept),
        "failed": len(results) - len(kept),
        "phase6_average_improvement_pct_all_trained": mean([r["phase6_improvement_pct"] for r in trained]),
        "phase6_average_improvement_pct_kept": mean([r["phase6_improvement_pct"] for r in kept]),
        "phase7_average_improvement_pct_kept": mean(
            [t["improvement_pct"] for r in kept for t in r["weather"].values()]),
        "weather_models_beating_ecmwf_in_kept": published,
        "weather_models_trained_in_kept": available,
        "failed_cities": [{"code": r["code"], "city": r["city"], "reason": r["reason"]}
                          for r in results if not r["passed"]],
    }


def long_rows(run_dir: Path, r: dict) -> list[dict]:
    rows = []
    frames = {6: pd.read_csv(run_dir / f"phase6_test_predictions_{r['code']}.csv", index_col=0)}
    path7 = run_dir / f"phase7_test_predictions_{r['code']}.csv"
    if path7.exists():
        frames[7] = pd.read_csv(path7, index_col=0)
    variables = [("high", 6, "high", "°C"), ("low", 6, "low", "°C"), ("rain", 6, "rain_reported", "probability")]
    variables += [(q, 7, q, {"wind_max": "kt", "pressure_mean": "hPa", "humidity_mean": "%"}[q])
                  for q in WEATHER if q in r["weather"] and r["weather"][q]["beats_ecmwf"]]
    for variable, phase, column, unit in variables:
        frame = frames[phase]
        frame = frame[(frame.index >= TEST_START) & (frame.index <= TEST_END) & frame[f"{column}_model"].notna()]
        rain = variable == "rain"
        for day, row in frame.iterrows():
            rows.append({
                "date": day, "station": r["code"], "city": r["city"], "variable": variable, "unit": unit,
                "best_guess": row[f"{column}_model"],
                "low_80": "" if rain else row[f"{column}_low80"],
                "high_80": "" if rain else row[f"{column}_high80"],
                "raw_ecmwf": row[f"{column}_ecmwf_raw" if rain else f"{column}_ecmwf"],
                "actual": row[f"{column}_actual"],
            })
    return rows


def apply(run_dir: Path, cities: list[dict], results: list[dict]) -> None:
    kept = [r for r in results if r["passed"]]
    for r in kept:
        for question in ("high", "low", "rain_reported"):
            shutil.copy2(run_dir / f"phase6_{r['code']}_{question}.joblib", ROOT / "models" / "temperature_rain")
        for question, test in r["weather"].items():
            if test["beats_ecmwf"]:
                shutil.copy2(run_dir / f"phase7_{r['code']}_{question}.joblib", ROOT / "models" / "weather")

    path = ROOT / "data" / "cities.csv"
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    known = {row["station_code"] for row in rows}
    by_code = {city["station_code"]: city for city in cities}
    rows += [by_code[r["code"]] for r in kept if r["code"] not in known]
    rows.sort(key=lambda row: row["city"].casefold())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)

    history = ROOT / "history" / "test_predictions.csv"
    existing = pd.read_csv(history, dtype=str, keep_default_na=False)
    existing = existing[~existing["station"].isin([r["code"] for r in kept])]
    new = pd.DataFrame([row for r in kept for row in long_rows(run_dir, r)])
    new = new.astype(object).where(new.notna(), "").map(lambda v: v if isinstance(v, str) else repr(float(v)))
    combined = pd.concat([existing, new[existing.columns]], ignore_index=True)
    combined["_order"] = combined["variable"].map(VARIABLE_ORDER.index)
    combined = combined.sort_values(["date", "station", "_order"], kind="stable").drop(columns="_order")
    combined.to_csv(history, index=False, lineterminator="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--cities", type=Path, default=ROOT / "data" / "phase9_cities.csv")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with args.cities.open(newline="", encoding="utf-8") as handle:
        cities = list(csv.DictReader(handle))
    run_dir = merge(args.run_dir)
    results = score(cities, run_dir)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "results.json").write_text(
        json.dumps({"summary": summary(results), "cities": results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (REPORT_DIR / "tables.md").write_text(tables(results), encoding="utf-8")
    print(json.dumps(summary(results), indent=2, ensure_ascii=False))
    if args.apply:
        apply(run_dir, cities, results)


if __name__ == "__main__":
    main()
