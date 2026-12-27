import unittest

import pandas as pd

from isobar.data import cutoff_utc


def cutoffs(time_zone, *valid_utc):
    local = pd.Series(pd.to_datetime(list(valid_utc))).dt.tz_localize("UTC").dt.tz_convert(time_zone)
    return list(cutoff_utc(local.dt.tz_localize(None).dt.normalize(), time_zone))


class CutoffTests(unittest.TestCase):
    def test_daylight_saving_starting_at_local_midnight(self):
        # Cairo skipped 2024-04-26 00:00 local; Santiago skipped 2024-09-08 00:00 local.
        self.assertEqual(cutoffs("Africa/Cairo", "2024-04-26 10:00"),
                         [pd.Timestamp("2024-04-25 16:00", tz="UTC")])
        self.assertEqual(cutoffs("America/Santiago", "2024-09-08 15:00"),
                         [pd.Timestamp("2024-09-07 22:00", tz="UTC")])

    def test_cutoff_is_previous_local_evening_across_european_change(self):
        # London changed at 01:00 on 2024-03-31: day before is still GMT, day after is BST.
        self.assertEqual(cutoffs("Europe/London", "2024-03-31 12:00", "2024-04-01 12:00"),
                         [pd.Timestamp("2024-03-30 18:00", tz="UTC"), pd.Timestamp("2024-03-31 17:00", tz="UTC")])

    def test_every_hour_of_a_local_day_shares_one_cutoff(self):
        # Local 2024-07-01 in Tokyo runs from 2024-06-30 15:00 to 2024-07-01 14:00 UTC.
        hours = pd.date_range("2024-06-30 15:00", "2024-07-01 14:00", freq="h").strftime("%Y-%m-%d %H:%M")
        self.assertEqual(set(cutoffs("Asia/Tokyo", *hours)),
                         {pd.Timestamp("2024-06-30 09:00", tz="UTC")})


if __name__ == "__main__":
    unittest.main()
