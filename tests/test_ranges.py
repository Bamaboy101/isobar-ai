import unittest

import numpy as np
import pandas as pd

from isobar.predict import RangeContainmentError, range_for, validate_entry


class RangeContainmentTests(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2026-01-01", periods=40, freq="D")
        self.window = self.index[:30]

    def make_range(self, question, best, residuals, bounds=None):
        predictions = pd.DataFrame({question: np.zeros(40)}, index=self.index)
        truth = pd.DataFrame({question: residuals}, index=self.index)
        row = pd.Series({question: best, f"{question}_ecmwf": best})
        return range_for(question, row, predictions, truth, self.window, "unit", 1, bounds)

    def test_positive_residuals_cannot_exclude_best_guess(self):
        result = self.make_range("humidity_mean", 70.9, np.linspace(0.4, 1.4, 40), (0, 100))
        self.assertEqual(result["best_guess"], 70.9)
        self.assertEqual(result["range_80pct"][0], 70.9)
        self.assertGreater(result["range_80pct"][1], 70.9)

    def test_negative_residuals_cannot_exclude_best_guess(self):
        result = self.make_range("high", 65.7, np.linspace(-2.0, -1.0, 40))
        self.assertEqual(result["range_80pct"][1], 65.7)
        self.assertLess(result["range_80pct"][0], 65.7)

    def test_physical_clipping_preserves_containment(self):
        result = self.make_range("humidity_mean", 100.2, np.linspace(-2.0, -1.0, 40), (0, 100))
        self.assertEqual(result["best_guess"], 100.0)
        self.assertLessEqual(result["range_80pct"][0], 100.0)
        self.assertEqual(result["range_80pct"][1], 100.0)

    def test_validation_rejects_invalid_entry(self):
        entry = {"status": "ok", "high": {"best_guess": 70.0, "range_80pct": [71.0, 80.0]}}
        with self.assertRaises(RangeContainmentError):
            validate_entry(entry)

    def test_validation_checks_every_ranged_variable(self):
        entry = {
            "status": "ok",
            "high": {"best_guess": 65.7, "range_80pct": [64.1, 67.8]},
            "low": {"best_guess": 55.3, "range_80pct": [53.5, 58.1]},
            "wind_max": {"best_guess": 15.3, "range_80pct": [12.8, 18.2]},
            "humidity_mean": {"best_guess": 70.9, "range_80pct": [70.9, 81.7]},
            "pressure_mean": {"status": "unavailable"},
        }
        validate_entry(entry)


if __name__ == "__main__":
    unittest.main()
