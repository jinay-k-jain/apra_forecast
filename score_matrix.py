#!/usr/bin/env python3
"""WAPE matrix: levels (total, site, SKU) x time buckets (day, ISO week, calendar month,
whole test period), from one or more backtest TSVs.

Usage
  python score_matrix.py --run "label=path.tsv" [--run ...]
The TSV needs ship_day, actual_units, forecast_units, and SKU (or ASIN) and
postal_code columns for the SKU / site levels (in an SKU x site run, postal_code
holds the site code). Levels whose columns are missing are skipped.
"""
import argparse

import numpy as np
import pandas as pd


def wape(g):
    a = g["actual_units"].sum()
    return np.abs(g["actual_units"] - g["forecast_units"]).sum() / a if a else np.nan


def matrix(b):
    b = b.copy()
    b["week"] = b["ship_day"].dt.to_period("W-SUN")
    b["month"] = b["ship_day"].dt.to_period("M")
    b["all"] = "all"
    sku = "SKU" if "SKU" in b.columns else ("ASIN" if "ASIN" in b.columns else None)
    levels = [("Total", [])]
    if "postal_code" in b.columns and b["postal_code"].nunique() <= 10:
        levels.append(("Site", ["postal_code"]))
    if sku:
        levels.append(("SKU", [sku]))
    rows = {}
    for name, keys in levels:
        r = {}
        for t in ["ship_day", "week", "month", "all"]:
            g = b.groupby(keys + [t])[["actual_units", "forecast_units"]].sum()
            r[{"ship_day": "Day", "week": "Week", "month": "Month", "all": "All"}[t]] = wape(g)
        rows[name] = r
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=path")
    args = ap.parse_args()
    for r in args.run:
        label, path = r.split("=", 1)
        b = pd.read_csv(path, sep="\t", parse_dates=["ship_day"], dtype={"postal_code": str})
        a, f = b["actual_units"].sum(), b["forecast_units"].sum()
        print(f"\n== {label}: {b['ship_day'].min().date()}..{b['ship_day'].max().date()} | "
              f"actual {a:,.0f} | forecast {f:,.0f} ({f / a - 1:+.1%})")
        print((100 * matrix(b)).round(1).to_string())


if __name__ == "__main__":
    main()
