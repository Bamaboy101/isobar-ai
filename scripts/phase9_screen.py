"""Phase 9 data screen: which candidate airports have good IEM reports since 2024.

Rules are fixed in reports/phase9/PREREG.md. A local day is good when the airport
has temperature reports in at least 20 distinct local clock hours; a candidate
qualifies when at least 97% of days from 2024-01-01 to 2026-11-29 are good.
Results are cached per station so an interrupted screen resumes.
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from isobar.cities import CITIES, ROOT, City
from isobar.data import HEADERS, MIN_HOURS_DAY, fetch_metar

START, END = date(2024, 1, 1), date(2026, 11, 29)
MIN_GOOD_SHARE = 0.97
TAKE = 60
CANDIDATES = ROOT / "data" / "phase9_candidates.csv"
CACHE = ROOT / "training-output" / "phase9" / "screen"
RESULT = ROOT / "reports" / "phase9" / "screening.csv"
SELECTED = ROOT / "data" / "phase9_cities.csv"
CITY_FIELDS = ("city", "country", "station_code", "iem_id", "unit", "time_zone", "latitude", "longitude")


def network_metadata(network: str, cache: dict) -> dict:
    if network not in cache:
        url = f"https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"
        response = requests.get(url, headers=HEADERS, timeout=120)
        response.raise_for_status()
        cache[network] = {feature["id"]: feature for feature in response.json()["features"]}
    return cache[network]


def screen(row: dict, networks: dict) -> dict:
    code = row["station_code"]
    path = CACHE / f"{code}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    result = {"priority": int(row["priority"]), "city": row["city"], "country": row["country"],
              "station_code": code, "iem_network": row["iem_network"]}
    try:
        feature = network_metadata(row["iem_network"], networks).get(code)
        if feature is None:
            raise LookupError(f"{code} is not in IEM network {row['iem_network']}")
        lon, lat = feature["geometry"]["coordinates"]
        tz = feature["properties"]["tzname"]
        city = City(row["city"], row["country"], code, code, "C", tz, float(lat), float(lon))
        city.tz  # Validate the IANA name.
        metar = fetch_metar(city, START, END + timedelta(days=1))
        days = pd.date_range(START, END, freq="D")
        local = metar.dropna(subset=["tmpf"])
        hours = local.groupby(local["valid"].dt.normalize())["valid"].agg(lambda s: s.dt.hour.nunique())
        hours = hours.reindex(days, fill_value=0)
        good = int((hours >= MIN_HOURS_DAY).sum())
        pressure_days = int(metar.dropna(subset=["mslp"])["valid"].dt.normalize().nunique())
        result.update({
            "iem_name": feature["properties"].get("sname"), "time_zone": tz,
            "latitude": round(float(lat), 5), "longitude": round(float(lon), 5),
            "days": len(days), "good_days": good, "good_share_pct": round(100 * good / len(days), 2),
            "qualifies": good / len(days) >= MIN_GOOD_SHARE, "pressure_report_days": pressure_days,
            "error": "",
        })
    except Exception as exc:  # Record and continue; a failed download does not qualify.
        result.update({"qualifies": False, "error": f"{type(exc).__name__}: {exc}"})
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    with CANDIDATES.open(newline="", encoding="utf-8") as handle:
        candidates = list(csv.DictReader(handle))
    clash = [row["station_code"] for row in candidates if row["station_code"] in CITIES]
    if clash:
        raise SystemExit(f"candidates already in data/cities.csv: {clash}")
    networks: dict = {}
    results = []
    for row in candidates:
        result = screen(row, networks)
        results.append(result)
        print(f"{result['priority']:>3} {result['station_code']} {result['city']}: "
              f"{result.get('good_share_pct', '-')}% good {result['error']}", flush=True)
    fields = ["priority", "city", "country", "station_code", "iem_network", "iem_name", "time_zone",
              "latitude", "longitude", "days", "good_days", "good_share_pct", "pressure_report_days",
              "qualifies", "selected", "error"]
    selected = [r for r in sorted(results, key=lambda r: r["priority"]) if r["qualifies"]][:TAKE]
    chosen = {r["station_code"] for r in selected}
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    with RESULT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in results:
            writer.writerow({**r, "selected": r["station_code"] in chosen})
    with SELECTED.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CITY_FIELDS)
        writer.writeheader()
        for r in selected:
            writer.writerow({"city": r["city"], "country": r["country"], "station_code": r["station_code"],
                             "iem_id": r["station_code"], "unit": "C", "time_zone": r["time_zone"],
                             "latitude": r["latitude"], "longitude": r["longitude"]})
    print(f"{sum(r['qualifies'] for r in results)} of {len(results)} qualify; selected {len(selected)} "
          f"-> {SELECTED.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
