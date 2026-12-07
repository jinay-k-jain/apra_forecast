import unittest
from pathlib import Path

import pandas as pd

import forecast


class IndiaHolidayFeatureTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = forecast.KEY
        self.previous_use_holidays = forecast.USE_HOLIDAYS
        self.previous_detail = forecast.HOLIDAY_DETAIL
        self.previous_yearly = forecast.USE_YEARLY
        forecast.KEY = [forecast.OVERALL_KEY]
        forecast.USE_HOLIDAYS = True
        self.calendar = forecast.load_holiday_calendar(
            str(Path(__file__).parent / "data" / "external" / "holiday.tsv")
        )
        dates = pd.to_datetime([
            "2026-01-26",
            "2026-03-03",
            "2026-03-04",
            "2026-03-05",
        ])
        self.dense = pd.DataFrame({
            forecast.OVERALL_KEY: ["overall"] * len(dates),
            forecast.DATE: dates,
            forecast.TARGET: [1.0] * len(dates),
        })

    def tearDown(self):
        forecast.KEY = self.previous_key
        forecast.USE_HOLIDAYS = self.previous_use_holidays
        forecast.HOLIDAY_DETAIL = self.previous_detail
        forecast.USE_YEARLY = self.previous_yearly

    def test_calendar_encodes_event_and_adjacent_days(self):
        forecast.HOLIDAY_DETAIL = True
        features = forecast.add_features(self.dense, self.calendar).set_index(forecast.DATE)
        self.assertEqual(features.loc["2026-03-04", "is_holiday"], 1)
        self.assertEqual(features.loc["2026-03-03", "is_holiday_eve"], 1)
        self.assertEqual(features.loc["2026-03-05", "is_holiday_next"], 1)
        self.assertEqual(features.loc["2026-03-03", "days_to_holiday"], 1)
        self.assertEqual(features.loc["2026-03-05", "days_from_holiday"], 1)
        self.assertEqual(features.loc["2026-03-04", "is_holiday_name_holi"], 1)
        self.assertEqual(
            features.loc["2026-03-04", "is_holiday_type_moves_each_year"], 1
        )
        self.assertEqual(features.loc["2026-01-26", "is_holiday_name_republic_day"], 1)

    def test_no_holidays_removes_all_holiday_features(self):
        forecast.USE_HOLIDAYS = False
        features = forecast.add_features(self.dense)
        feature_names = forecast.feature_columns(features)
        self.assertFalse(any(name.startswith("is_holiday") for name in feature_names))
        self.assertNotIn("days_to_holiday", feature_names)

    def test_default_uses_only_generic_holiday_flags(self):
        features = forecast.add_features(self.dense, self.calendar)
        self.assertEqual(features.attrs["holiday_cols"], forecast.HOLIDAY_COLS)
        self.assertNotIn("is_holiday_name_holi", features.columns)

    def test_no_yearly_features(self):
        forecast.USE_YEARLY = False
        features = forecast.add_features(self.dense, self.calendar)
        names = forecast.feature_columns(features)
        for dropped in ("lag_365", "yoy_ratio", "ly_week_mean", "month", "dayofyear"):
            self.assertNotIn(dropped, names)
        self.assertEqual(forecast.buffer_days(), 28 + 28 + 5)


class DateParsingTests(unittest.TestCase):
    def test_iso_dates_parse_unchanged(self):
        raw = pd.Series(["2025-11-26", "2026-05-12", "2026-12-05"])
        parsed = forecast.parse_ship_days(raw, "test")
        self.assertEqual([str(d.date()) for d in parsed],
                         ["2025-11-26", "2026-05-12", "2026-12-05"])

    def test_non_iso_dates_fail_loudly(self):
        with self.assertRaises(ValueError):
            forecast.parse_ship_days(pd.Series(["2025-11-26", "26-11-2025"]), "test")


class TrainableRowsTests(unittest.TestCase):
    def test_missing_target_and_young_rows_excluded(self):
        prev = forecast.KEY
        forecast.KEY = ["ASIN"]
        try:
            dates = pd.date_range("2026-01-01", periods=40)
            df = pd.DataFrame({"ASIN": "A", forecast.DATE: dates,
                               forecast.TARGET: 1.0})
            df.loc[35, forecast.TARGET] = float("nan")
            rows = forecast.trainable_rows(df)
            self.assertEqual(len(rows), 40 - 28 - 1)
        finally:
            forecast.KEY = prev


if __name__ == "__main__":
    unittest.main()
