import csv
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from isobar import predict


def entry():
    target = {"best_guess": 10.0, "range_80pct": [9.0, 11.0], "unit": "°C", "raw_ecmwf": 9.5}
    return {
        "status": "ok", "airport": "EGLC", "city": "London", "predicting_date": "2026-12-06",
        "run_at_utc": "2026-12-05T18:40:00+00:00", "input_cutoff_local": "2026-12-05T18:00:00+00:00",
        "high": target, "low": target, "wind_max": target, "humidity_mean": target,
        "rain_chance": 0.25, "rain_raw_ecmwf": 1.0,
        "pressure_mean": {"status": "unavailable", "reason": "none"},
    }


class LiveHistoryTests(unittest.TestCase):
    def test_station_day_is_recorded_once_without_unavailable_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history" / "live.csv"
            with mock.patch.object(predict, "LIVE_HISTORY", path):
                predict.append_live(entry())
                rerun = entry() | {"run_at_utc": "2026-12-05T19:40:00+00:00"}
                predict.append_live(rerun)
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual([row["variable"] for row in rows], ["rain", "high", "low", "wind_max", "humidity_mean"])
        self.assertEqual({row["issued_at_utc"] for row in rows}, {"2026-12-05T18:40:00+00:00"})
        self.assertEqual((rows[0]["low_80"], rows[0]["raw_ecmwf"]), ("", "1.0"))


if __name__ == "__main__":
    unittest.main()
