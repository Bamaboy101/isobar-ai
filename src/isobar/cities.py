"""The public airport list. No account-specific or private data is stored here."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CITIES = 103


@dataclass(frozen=True)
class City:
    city: str
    country: str
    code: str
    iem: str
    unit: str
    time_zone: str
    lat: float
    lon: float

    @property
    def tz(self):
        return ZoneInfo(self.time_zone)


def load_cities(path: Path | None = None, expected: int | None = EXPECTED_CITIES) -> dict[str, City]:
    source = path or ROOT / "data" / "cities.csv"
    cities = {}
    with source.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            city = City(
                city=row["city"],
                country=row["country"],
                code=row["station_code"],
                iem=row["iem_id"],
                unit=row["unit"],
                time_zone=row["time_zone"],
                lat=float(row["latitude"]),
                lon=float(row["longitude"]),
            )
            if city.code in cities:
                raise ValueError(f"duplicate station code: {city.code}")
            if city.unit not in {"C", "F"}:
                raise ValueError(f"unsupported unit at {city.code}: {city.unit}")
            city.tz  # Validate the IANA time-zone name at startup.
            cities[city.code] = city
    if expected is not None and len(cities) != expected:
        raise ValueError(f"expected {expected} cities, found {len(cities)} in {source}")
    return cities


CITIES = load_cities()
