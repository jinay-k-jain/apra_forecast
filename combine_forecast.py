#!/usr/bin/env python3
"""Join the two forecasts into the files the website reads.

  constrained_units  pipeline "client": what is likely to ship, given stock and planned
                     deliveries. Shown in the day and week views.
  demand_units       pipeline "demand": no stock features, so not held down by stock.
                     Shown in the month view.
  lost_sales_est     max(demand - constrained, 0), worked out separately at each level, so
                     SKU rows do not add up to the site or company figure.

Usage
  python combine_forecast.py --as-of 2026-11-26            # run both models, then join
  python combine_forecast.py --as-of 2026-11-26 --constrained a.tsv --demand b.tsv
Writes daily.csv, weekly.csv, monthly.csv (SKU x site) and summary.json (company and site
totals) to --outdir. The fields are described in docs/FORECAST_FORMAT.md.
"""
import argparse
import json
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
UNITS = ["constrained_units", "demand_units"]
VIEWS = {"day": "constrained_units", "week": "constrained_units", "month": "demand_units"}
FILES = {"day": "daily.csv", "week": "weekly.csv", "month": "monthly.csv"}


def read_forecast(path, name):
    d = pd.read_csv(path, sep="\t", dtype={"SKU": str, "postal_code": str}, parse_dates=["ship_day"])
    return d.rename(columns={"ship_day": "date", "postal_code": "site", "forecast_units": name})


def join(constrained, demand):
    """One row per date x SKU x site. Both forecasts must cover exactly the same rows."""
    keys = ["date", "SKU", "site"]
    d = constrained.merge(demand, on=keys, how="outer", validate="one_to_one")
    if d[UNITS].isna().any().any():
        raise ValueError("The two forecasts cover different dates, SKUs or sites; "
                         "run both with the same data, --as-of and --horizon")
    return d[keys + UNITS].sort_values(keys).reset_index(drop=True)


def totals(d, view, by=()):
    """Units per period (day, Monday-Sunday week or calendar month) and `by` columns.

    days_covered is how many forecast days fall in the period: the first and last week or
    month are usually partial.
    """
    by = list(by)
    period = {"day": d["date"], "week": d["date"].dt.to_period("W-SUN").dt.start_time,
              "month": d["date"].dt.to_period("M").dt.start_time}[view]
    g = (d.assign(period_start=period).groupby(["period_start"] + by)
         .agg(days_covered=("date", "nunique"), **{u: (u, "sum") for u in UNITS}).reset_index())
    g["lost_sales_est"] = (g["demand_units"] - g["constrained_units"]).clip(lower=0)
    g["display_units"] = g[VIEWS[view]]
    cols = UNITS + ["lost_sales_est", "display_units"]
    g[cols] = g[cols].round(2)
    g["period_start"] = g["period_start"].dt.strftime("%Y-%m-%d")
    return g


def write_outputs(d, outdir, as_of):
    os.makedirs(outdir, exist_ok=True)
    for view, name in FILES.items():
        totals(d, view, ["SKU", "site"]).to_csv(os.path.join(outdir, name), index=False)
    summary = {
        "schema_version": 1,
        "as_of": str(as_of),
        "forecast_start": d["date"].min().strftime("%Y-%m-%d"),
        "forecast_end": d["date"].max().strftime("%Y-%m-%d"),
        "views": VIEWS,
        "company": {v: totals(d, v).to_dict("records") for v in VIEWS},
        "sites": {v: totals(d, v, ["site"]).to_dict("records") for v in VIEWS},
    }
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    return [*FILES.values(), "summary.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--as-of", required=True, help="Last day of known data (YYYY-MM-DD)")
    ap.add_argument("--horizon", type=int, default=28)
    ap.add_argument("--constrained", help="Existing forecast_output.tsv of the client pipeline")
    ap.add_argument("--demand", help="Existing forecast_output.tsv of the demand pipeline")
    ap.add_argument("--outdir", default=None, help="Default: forecast_runs/website/<as-of>")
    args = ap.parse_args()

    paths = {"client": args.constrained, "demand": args.demand}
    for pipeline, path in paths.items():
        if path is None:
            subprocess.run([sys.executable, os.path.join(HERE, "baseline.py"), "forecast",
                            "--pipeline", pipeline, "--as-of", args.as_of,
                            "--horizon", str(args.horizon)], check=True, cwd=HERE)
            paths[pipeline] = os.path.join(HERE, "forecast_runs", pipeline,
                                           f"forecast_{args.as_of}", "forecast_output.tsv")
    d = join(read_forecast(paths["client"], "constrained_units"),
             read_forecast(paths["demand"], "demand_units"))
    outdir = args.outdir or os.path.join(HERE, "forecast_runs", "website", args.as_of)
    files = write_outputs(d, outdir, args.as_of)
    print(f"[combine] {d['constrained_units'].sum():,.0f} constrained, "
          f"{d['demand_units'].sum():,.0f} demand units -> {outdir}: {', '.join(files)}")


if __name__ == "__main__":
    main()
