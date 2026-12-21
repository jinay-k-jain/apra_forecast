#!/usr/bin/env python3
"""Baseline model (adopted 2026-12-12): reference run rec_r28c, with realistic inputs.

One global LightGBM model (tweedie 1.2) at SKU x site x day:
  series     every SKU x Site_Code pair, zero-filled from the first data day
             (--densify-all); the site code sits in the postal_code column
  features   lags 1-28, year-ago lags 364/365/371, ly_week_mean, yoy_ratio,
             rolling mean/std/max/active-rate over 7/14/28 days, burstiness,
             calendar (dow, weekend, day, month, weekofyear, dayofyear, time_idx),
             India public holidays (eve/next/distance), season flags,
             SKU and site ids, and receipt/stock features: rec_today, rec_7, rec_28,
             rec_cum, days_since_rec, stock_proxy (received - shipped, previous day)
  training   early stopping on the last 28 days, at least 200 boosting rounds
  forecast   recursive, lags re-seeded with actuals every 28 days, rolling
             calibration (actual / forecast of realized blocks, clipped 0.7-1.3)

Differences from rec_r28c, on purpose:
  - no price/discount features: test-period prices are not known in advance and
    they leak the target (they exist only on rows with a sale)
  - receipts only up to each forecast origin (--receipts-mode past); switch to
    --receipts known once the client sends planned deliveries (POs)

Second pipeline (--pipeline rec_r28c): that run exactly, for side-by-side tests.
Same model, plus the 7 price features (avg_our_price, avg_discount_amt,
discount_frac, discount_vs_tr28, deep_promo, promo_x_weekend, promo_x_holiday_eve)
with unit-weighted prices, and test-period prices AND receipts fed as known
(--known-prices, --receipts-mode known). Not usable in production as is: future
prices are not known, and prices exist only on days with a sale, so they leak the
target. Outputs go to forecast_runs/rec_r28c/.

Pipelines in use: client (stock-aware: day and week views) and demand (no stock features:
month view). See README.md; combine_forecast.py runs both and joins them.

Usage
  python baseline.py backtest --train-end 2026-08-25 [2026-07-25 ...]
  python baseline.py forecast --as-of 2026-11-26 --horizon 28
Outputs go to forecast_runs/baseline/<mode>_<date>/, and backtests are scored
with score_matrix.py (total / site / SKU x day / week / month WAPE).
"""
import argparse
import os
import subprocess
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

BASELINE_ARGS = [
    "--grain", "sku-zip",                 # SKU x site (site code in postal_code)
    "--objective", "tweedie",
    "--holidays", os.path.join(HERE, "data", "external", "holiday.tsv"),
    "--densify-all",
    "--force-yearly",
    "--season-flags",
    "--min-rounds", "200",
    "--calibrate",
]


PIPELINES = {
    # realistic: no price features, receipts only up to each origin
    "baseline": {"args": ["--no-price"], "receipts": "past",
                 "outdir": os.path.join(HERE, "forecast_runs", "baseline")},
    # the reference run as is: price features, future prices and receipts known
    "rec_r28c": {"args": ["--known-prices"], "receipts": "known",
               "outdir": os.path.join(HERE, "forecast_runs", "rec_r28c")},
    # CLIENT MODEL (2026-12-20): rec_r28c with the price features removed. Receipts stay a
    # known calendar (planned deliveries / POs from the client) and stockout days
    # (inventory.tsv start + inbound < 1) are left out of training.
    "client": {"args": ["--no-price"], "receipts": "known", "train_min_stock": 1.0,
               "outdir": os.path.join(HERE, "forecast_runs", "client")},
    # PRISTINE DEMAND (2026-12-21): the client model without receipt/stock features, so the
    # forecast is not held down by stock. Used for the month view; the client model
    # (constrained) is used for the day and week views. Trained on ALL days: with stockout
    # days dropped (--train-min-stock 1) and no stock features the recursive forecast runs
    # away (+260% at train<=08-25).
    "demand": {"args": ["--no-price"], "receipts": "none",
               "outdir": os.path.join(HERE, "forecast_runs", "demand")},
}


def build_input(sales, out):
    """One row per SKU x site x day (site code in postal_code): units summed,
    prices and discounts weighted by units (as in rec_r28c)."""
    if os.path.exists(out) and os.path.getmtime(out) >= os.path.getmtime(sales):
        print(f"[baseline] {out} is up to date")
        return
    d = pd.read_csv(sales, sep="\t", dtype={"SKU": str, "Site_Code": str, "postal_code": str})
    d["SKU"] = d["SKU"].str.strip()
    d["Site_Code"] = d["Site_Code"].str.strip()
    u = d["shipped_units"]
    d["_pu"] = d["avg_our_price"] * u
    d["_du"] = d["avg_discount_amt"] * u
    d["_w"] = u.where(d["avg_our_price"].notna(), 0.0)
    d["_wd"] = u.where(d["avg_discount_amt"].notna(), 0.0)
    g = (d.groupby(["ship_day", "SKU", "Site_Code", "Channel"], as_index=False)
         .agg(shipped_units=("shipped_units", "sum"), _pu=("_pu", "sum"), _du=("_du", "sum"),
              _w=("_w", "sum"), _wd=("_wd", "sum")))
    g["avg_our_price"] = g["_pu"] / g["_w"].where(g["_w"] > 0)
    g["avg_discount_amt"] = g["_du"] / g["_wd"].where(g["_wd"] > 0)
    g["postal_code"] = g["Site_Code"]
    g = g[["ship_day", "SKU", "postal_code", "Site_Code", "Channel", "shipped_units",
           "avg_our_price", "avg_discount_amt"]]
    g.to_csv(out, sep="\t", index=False)
    print(f"[baseline] {len(g):,} SKU x site x day rows, "
          f"{g.groupby(['SKU', 'postal_code']).ngroups:,} series -> {out}")


def run(cmd, log):
    print(f"[baseline] {' '.join(cmd)}\n           log: {log}")
    with open(log, "w", encoding="utf-8") as fh:
        code = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=HERE)
    if code:
        sys.exit(f"[baseline] failed (exit {code}), see {log}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["backtest", "forecast"])
    ap.add_argument("--train-end", nargs="+", default=["2026-08-25"],
                    help="backtest: one or more training cutoffs")
    ap.add_argument("--as-of", default=None, help="forecast: last day of known data")
    ap.add_argument("--horizon", type=int, default=28)
    ap.add_argument("--refresh-days", type=int, default=28)
    ap.add_argument("--pipeline", choices=list(PIPELINES), default="baseline",
                    help="baseline (realistic, default), rec_r28c (run rec_r28c as published) or "
                         "client (rec_r28c with realistic inputs + stock filter: the client model) or "
                         "demand (client without receipt/stock features: unconstrained demand)")
    ap.add_argument("--receipts", choices=["past", "known", "none"], default=None,
                    help="Override the pipeline's receipts mode. past: receipts only up to "
                         "each origin; known: test-period receipts treated as planned inbound; "
                         "none: no receipt/stock_proxy features")
    ap.add_argument("--sales", default=os.path.join(HERE, "data", "client", "with_price.tsv"))
    ap.add_argument("--receipts-file", default=os.path.join(HERE, "data", "client", "receipts.tsv"))
    ap.add_argument("--inventory-file", default=os.path.join(HERE, "data", "client", "inventory.tsv"),
                    help="Daily stock per site x SKU")
    ap.add_argument("--sku-site-file", default=os.path.join(HERE, "data", "client", "sku_site_day.tsv"),
                    help="Where the aggregated SKU x site input is written")
    ap.add_argument("--outdir", default=None, help="Default: the pipeline's own folder")
    ap.add_argument("--lag-prices", action="store_true",
                    help="Experiment: replace the pipeline's price setting with lagged prices "
                         "(last sale price known the day before). Give an --outdir")
    ap.add_argument("--inventory", choices=["snapshot", "asof", "sales", "flow", "forward"],
                    default=None,
                    help="Experiment: add start-of-day stock (inventory_units) as a feature. "
                         "snapshot: inventory.tsv as is (leaks test sales in a backtest); asof: "
                         "counted back from the stock at the cutoff (no leak); sales: the "
                         "inventory_units column of --sales (same leak); flow: inventory.tsv "
                         "with deliveries, plus stock features (still leaks); forward: same "
                         "features from received - shipped to date (no leak). Give an --outdir")
    ap.add_argument("--train-min-stock", type=float, default=None,
                    help="Leave days with stock (inventory.tsv start + inbound) below this out of "
                         "training, e.g. 1. Off by default.")
    ap.add_argument("--extra", default="", help="Extra forecast.py arguments (for experiments)")
    args = ap.parse_args()

    pipe = PIPELINES[args.pipeline]
    args.outdir = args.outdir or pipe["outdir"]
    receipts = args.receipts or pipe["receipts"]
    min_stock = args.train_min_stock if args.train_min_stock is not None else pipe.get("train_min_stock")
    os.makedirs(args.outdir, exist_ok=True)
    inp = args.sku_site_file
    build_input(args.sales, inp)
    common = ([PY, "-u", os.path.join(HERE, "forecast.py"), "--input", inp] + BASELINE_ARGS
              + (["--lag-prices"] if args.lag_prices else pipe["args"])
              + (["--receipts-feat", args.receipts_file, "--receipts-mode", receipts]
                 if receipts != "none" else [])
              + (["--inventory", args.inventory, "--inventory-file",
                  args.sales if args.inventory == "sales" else
                  args.inventory_file] if args.inventory else [])
              + (["--train-min-stock", str(min_stock), "--train-stock-file", args.inventory_file]
                 if min_stock is not None else [])
              + args.extra.split())

    if args.mode == "backtest":
        runs = []
        for te in args.train_end:
            out = os.path.join(args.outdir, f"backtest_{te}")
            run(common + ["--train-end", te, "--refresh-days", str(args.refresh_days),
                          "--outdir", out], out + ".log")
            runs += ["--run", f"train up to {te}={os.path.join(out, 'backtest_doc_pharma_2026.tsv')}"]
        subprocess.call([PY, os.path.join(HERE, "score_matrix.py")] + runs, cwd=HERE)
    else:
        if not args.as_of:
            ap.error("forecast needs --as-of")
        out = os.path.join(args.outdir, f"forecast_{args.as_of}")
        run(common + ["--as-of", args.as_of, "--horizon", str(args.horizon), "--outdir", out],
            out + ".log")
        print(f"[baseline] forecast written under {out}")


if __name__ == "__main__":
    main()
