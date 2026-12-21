import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import pandas as pd

import combine_forecast
import forecast
import lambda_handler


class PlannedReceiptsTests(unittest.TestCase):
    def setUp(self):
        self.saved = forecast.KEY
        forecast.KEY = ["ASIN", "postal_code"]

    def tearDown(self):
        forecast.KEY = self.saved

    def calendar(self, rows):
        dense = pd.DataFrame({"ASIN": ["A", "A", "B", "B"], "postal_code": "S1",
                              forecast.DATE: pd.to_datetime(["2026-01-01", "2026-01-02"] * 2),
                              "rec_cum": [5.0, 7.0, 0.0, 1.0]})
        rc = pd.DataFrame(rows, columns=["ASIN", "postal_code", forecast.DATE, "rec"])
        rc[forecast.DATE] = pd.to_datetime(rc[forecast.DATE])
        return forecast.planned_receipts_calendar(rc, dense, horizon=3)

    def test_planned_units_and_running_total(self):
        cal = self.calendar([("A", "S1", "2026-01-02", 2.0),     # already in the history
                             ("A", "S1", "2026-01-04", 10.0),
                             ("A", "S1", "2026-01-09", 99.0),    # beyond the horizon
                             ("NEW", "S1", "2026-01-04", 50.0)]) # never sold: no forecast
        a, b = cal[cal["ASIN"] == "A"], cal[cal["ASIN"] == "B"]
        self.assertEqual(len(cal), 6)
        self.assertEqual(a["rec"].tolist(), [0.0, 10.0, 0.0])
        self.assertEqual(a["rec_cum"].tolist(), [7.0, 17.0, 17.0])
        self.assertEqual(b["rec_cum"].tolist(), [1.0, 1.0, 1.0])

    def test_none_when_nothing_is_planned(self):
        self.assertIsNone(self.calendar([("A", "S1", "2026-01-02", 2.0)]))


def raw_forecast(units):
    """Two SKUs at one site, 30 Nov (Monday) and 1 Dec: one week, two months."""
    return pd.DataFrame({"SKU": ["A", "A", "B", "B"], "postal_code": "S1",
                         "ship_day": ["2026-11-30", "2026-12-01"] * 2, "forecast_units": units})


class CombineTests(unittest.TestCase):
    def joined(self):
        def side(units, name):
            d = raw_forecast(units).rename(columns={"postal_code": "site", "ship_day": "date",
                                                    "forecast_units": name})
            return d.assign(date=pd.to_datetime(d["date"]))
        return (side([1.0, 2.0, 5.0, 0.0], "constrained_units"),
                side([4.0, 2.0, 1.0, 0.0], "demand_units"))

    def test_views_use_the_right_model(self):
        d = combine_forecast.join(*self.joined())
        week, month = combine_forecast.totals(d, "week"), combine_forecast.totals(d, "month")
        self.assertEqual(week["display_units"].tolist(), [8.0])
        self.assertEqual(week["days_covered"].tolist(), [2])
        self.assertEqual(month["period_start"].tolist(), ["2026-11-01", "2026-12-01"])
        self.assertEqual(month["display_units"].tolist(), [5.0, 2.0])

    def test_lost_sales_are_worked_out_per_level_and_never_negative(self):
        d = combine_forecast.join(*self.joined())
        self.assertEqual(combine_forecast.totals(d, "week")["lost_sales_est"].tolist(), [0.0])
        self.assertEqual(combine_forecast.totals(d, "week", ["SKU"])["lost_sales_est"].tolist(),
                         [3.0, 0.0])

    def test_mismatched_runs_are_rejected(self):
        a, b = self.joined()
        with self.assertRaises(ValueError):
            combine_forecast.join(a, b.iloc[:-1])


class FakeS3:
    """A folder that behaves like the two S3 calls the handler makes."""
    def __init__(self, root):
        self.root, self.uploads = root, []

    def path(self, key):
        return os.path.join(self.root, *key.split("/"))

    def download_file(self, bucket, key, path):
        shutil.copy(self.path(key), path)

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        os.makedirs(os.path.dirname(self.path(key)), exist_ok=True)
        shutil.copy(path, self.path(key))
        self.uploads.append(key)


class LambdaTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.s3 = FakeS3(self.tmp.name)
        for p in (mock.patch.dict(os.environ, {"FORECAST_BUCKET": "b"}),
                  mock.patch.object(lambda_handler, "s3_client", lambda: self.s3)):
            p.start()
            self.addCleanup(p.stop)

    def put(self, key, frame):
        os.makedirs(os.path.dirname(self.s3.path(key)), exist_ok=True)
        frame.to_csv(self.s3.path(key), sep="\t", index=False)

    def test_forecast_defaults_to_the_last_sales_day(self):
        self.put("input/with_price.tsv", pd.DataFrame({"ship_day": ["2026-11-25", "2026-11-26"]}))

        def fake_run(cmd):
            out = os.path.join(cmd[cmd.index("--outdir") + 1], "forecast_2026-11-26")
            os.makedirs(out)
            raw_forecast([1.0] * 4).to_csv(os.path.join(out, "forecast_output.tsv"), sep="\t")
            return 0
        with mock.patch.object(lambda_handler.subprocess, "call", fake_run):
            r = lambda_handler.handler({"step": "forecast", "pipeline": "demand"})
        self.assertEqual(r["as_of"], "2026-11-26")
        self.assertEqual(self.s3.uploads, ["forecasts/2026-11-26/raw/demand.tsv"])

    def test_failed_model_raises_and_publishes_nothing(self):
        self.put("input/with_price.tsv", pd.DataFrame({"ship_day": ["2026-11-26"]}))
        with mock.patch.object(lambda_handler.subprocess, "call", lambda cmd: 1):
            with self.assertRaises(RuntimeError):
                lambda_handler.handler({"step": "forecast", "pipeline": "demand"})
        self.assertEqual(self.s3.uploads, [])

    def test_combine_publishes_summary_last(self):
        for p in ("client", "demand"):
            self.put(f"forecasts/2026-11-29/raw/{p}.tsv", raw_forecast([1.0, 2.0, 3.0, 4.0]))
        lambda_handler.handler({"step": "combine", "as_of": "2026-11-29"})
        self.assertEqual(self.s3.uploads[-1], "forecasts/latest/summary.json")
        with open(self.s3.path("forecasts/latest/summary.json"), encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["company"]["week"][0]["constrained_units"], 10.0)

    def test_bad_events_are_rejected(self):
        for event in ({}, {"step": "forecast", "pipeline": "x"},
                      {"step": "combine", "as_of": "../secret"}):
            with self.assertRaises(ValueError):
                lambda_handler.handler(event)


if __name__ == "__main__":
    unittest.main()
