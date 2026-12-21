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


class TrainMinStockTests(unittest.TestCase):
    def setUp(self):
        self.previous_key = forecast.KEY
        self.previous_idx = forecast.STOCKOUT_IDX
        forecast.KEY = ["ASIN", "postal_code"]

    def tearDown(self):
        forecast.KEY = self.previous_key
        forecast.STOCKOUT_IDX = self.previous_idx

    def test_stockout_days_left_out_of_training_only(self):
        import tempfile, os
        days = pd.date_range("2026-01-01", periods=40, freq="D")
        df = pd.DataFrame({"ASIN": pd.array(["S1"] * 40, dtype="string"),
                           "postal_code": pd.array(["DS01"] * 40, dtype="string"),
                           forecast.DATE: days, forecast.TARGET: 0.0})
        iv = pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "site_code": "DS01", "SKU": "S1",
                           "inbound": 0.0, "inventory_start": 5.0})
        iv.loc[35, "inventory_start"] = 0.0          # stockout, no delivery
        iv.loc[36, ["inventory_start", "inbound"]] = [0.0, 3.0]   # empty at start but restocked
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "inv.tsv")
            iv.to_csv(path, sep="\t", index=False)
            forecast.STOCKOUT_IDX = forecast.load_stockout_index(path, 1)
        kept = forecast.trainable_rows(df)[forecast.DATE]
        self.assertNotIn(days[35], set(kept))
        self.assertIn(days[36], set(kept))
        forecast.STOCKOUT_IDX = None
        self.assertIn(days[35], set(forecast.trainable_rows(df)[forecast.DATE]))


class AsofInventoryTests(unittest.TestCase):
    def frame(self, future_units):
        days = pd.date_range("2026-01-01", periods=6)
        units = [1.0, 2.0, 3.0, 0.0] + future_units
        d = pd.DataFrame({"ASIN": "A", "postal_code": "DS01", forecast.DATE: days,
                          "rec_cum": [10.0] * 6, forecast.TARGET: units})
        d["ship_cum"] = d[forecast.TARGET].cumsum()
        return d

    def test_counts_back_from_cutoff_and_ignores_later_sales(self):
        saved, forecast.KEY = forecast.KEY, ["ASIN", "postal_code"]
        try:
            a = forecast.asof_inventory_end(self.frame([1.0, 1.0]), "2026-01-04")
            b = forecast.asof_inventory_end(self.frame([3.0, 0.0]), "2026-01-04")
        finally:
            forecast.KEY = saved
        self.assertEqual(a.tolist()[:4], [9.0, 7.0, 4.0, 4.0])
        self.assertEqual(a.tolist()[:4], b.tolist()[:4])


class InventoryFlowFeatureTests(unittest.TestCase):
    NAMES = ["KEY", "USE_HOLIDAYS", "USE_YEARLY", "USE_REC", "USE_INV", "INV_FLOW"]

    def setUp(self):
        self.saved = {n: getattr(forecast, n) for n in self.NAMES}
        forecast.KEY = ["ASIN", "postal_code"]
        forecast.USE_HOLIDAYS = forecast.USE_YEARLY = False
        forecast.USE_REC = forecast.USE_INV = forecast.INV_FLOW = True

    def tearDown(self):
        for n, v in self.saved.items():
            setattr(forecast, n, v)

    def frame(self):
        d = pd.DataFrame({"ASIN": "A", "postal_code": "DS01",
                          forecast.DATE: pd.date_range("2026-01-01", periods=6),
                          "rec": [0.0, 5.0, 0.0, 0.0, 4.0, 0.0],
                          forecast.TARGET: [0.0, 2.0, 3.0, 1.0, 1.0, 0.0]})
        d["rec_cum"], d["ship_cum"] = d["rec"].cumsum(), d[forecast.TARGET].cumsum()
        d["inv_end"] = d["rec_cum"] - d["ship_cum"]
        return d

    def test_values_and_no_look_ahead(self):
        full = forecast.add_features(self.frame())
        self.assertEqual(full["inventory_units"].tolist()[1:], [0, 3, 0, 0, 2])
        self.assertEqual(full["is_stockout"].tolist()[1:], [1, 0, 1, 1, 0])
        self.assertEqual(full["last_rec_qty"].tolist(), [0, 5, 5, 5, 4, 4])
        self.assertEqual(full["days_since_first_rec"].tolist(), [-1, 0, 1, 2, 3, 4])
        cols = ["inventory_units"] + forecast.INV_FLOW_FEATS
        for n in range(1, 6):
            cut = forecast.add_features(self.frame().iloc[:n])
            pd.testing.assert_frame_equal(cut[cols], full[cols].iloc[:n])


class LaggedPriceTests(unittest.TestCase):
    NAMES = ["KEY", "USE_HOLIDAYS", "USE_YEARLY", "LAG_PRICE", "DENSIFY_ALL"]

    def setUp(self):
        self.saved = {n: getattr(forecast, n) for n in self.NAMES}
        forecast.KEY = ["ASIN", "postal_code"]
        forecast.USE_HOLIDAYS = forecast.USE_YEARLY = False
        forecast.LAG_PRICE = forecast.DENSIFY_ALL = True

    def tearDown(self):
        for n, v in self.saved.items():
            setattr(forecast, n, v)

    def test_only_earlier_prices_are_used(self):
        agg = pd.DataFrame({
            "ASIN": ["A", "B", "B"], "postal_code": "DS01",
            forecast.DATE: pd.to_datetime(["2026-01-01", "2026-01-03", "2026-01-05"]),
            forecast.TARGET: [1.0, 2.0, 1.0],
            "avg_our_price": [10.0, 100.0, 80.0], "avg_discount_amt": [0.0, 0.0, 20.0]})
        agg.attrs["price_cols"] = ["avg_our_price", "avg_discount_amt"]
        dense = forecast.densify(agg, end_date=pd.Timestamp("2026-01-06"))
        f = forecast.add_features(dense)
        b = f[f["ASIN"] == "B"]
        self.assertTrue(b["last_our_price"].iloc[:3].isna().all())
        self.assertEqual(b["last_our_price"].tolist()[3:], [100.0, 100.0, 80.0])
        self.assertEqual(b["last_discount_amt"].tolist()[3:], [0.0, 0.0, 20.0])
        self.assertAlmostEqual(b["discount_frac"].iloc[5], 0.2, places=5)
        feats = forecast.feature_columns(f)
        self.assertIn("last_our_price", feats)
        self.assertNotIn("avg_our_price", feats)


if __name__ == "__main__":
    unittest.main()
