#!/usr/bin/env python3
"""Rebuild daily stock on hand per site x SKU, and a daily summary for charts and the model.

The client data has ONE stock snapshot (inventory_snapshot.tsv, sheet 4 of the Excel,
26 Nov 2026), plus receipts (receipts.tsv) and shipments (with_price.tsv). Stock also
leaves through flows that are not recorded (transfers between stores, returns to
vendor, expiry): for 58% of site x SKU pairs, received - shipped exceeds the snapshot.
So daily stock can only be bounded:

  stock_upper  forward from zero: cumulative received - cumulative shipped.
               Ignores unrecorded outflows, so real stock is at most this.
               <= 0 means "out of stock as far as the records show" (it can also mean
               a receipt is missing, e.g. opening stock before the first receipt).
  stock_lower  backward from the snapshot: snapshot - (received - shipped) after day t.
               Ignores unrecorded outflows after t, so real stock is at least this.
Both are END-OF-DAY values. Negative values are clipped to 0 in the summary.

Outputs
  --sku-out    site_code, SKU, ship_day, received, shipped, stock_upper, stock_lower
               (from each pair's first receipt or shipment onward)
  --total-out  one row per day:
                 received, shipped              units that day, all sites
                 stock_upper, stock_lower       sum over pairs, clipped at 0
                 active_items                   site x SKU pairs that sold in the prior 28 days
                 oos_items                      ...of which stock_upper <= 0 at end of day
                 oos_demand_share               their share of those 28-day units
                 stock_cover_days               stock_upper / mean daily units of prior 28 days
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sales", default=os.path.join(HERE, "data", "client", "with_price.tsv"))
    ap.add_argument("--receipts", default=os.path.join(HERE, "data", "client", "receipts.tsv"))
    ap.add_argument("--snapshot", default=os.path.join(HERE, "data", "client", "inventory_snapshot.tsv"))
    ap.add_argument("--sku-out", default=os.path.join(HERE, "data", "client", "stock_daily.tsv"))
    ap.add_argument("--total-out", default=os.path.join(HERE, "data", "client", "stock_total_daily.tsv"))
    args = ap.parse_args()

    s = pd.read_csv(args.sales, sep="\t", dtype=str)
    r = pd.read_csv(args.receipts, sep="\t", dtype=str)
    snap = pd.read_csv(args.snapshot, sep="\t", dtype={"site_code": str, "SKU": str})
    if snap["snapshot_date"].nunique() != 1:
        raise ValueError("Expected exactly one snapshot date")
    snap_day = pd.Timestamp(snap["snapshot_date"].iloc[0])

    s = pd.DataFrame({"site": s["Site_Code"].str.strip(), "SKU": s["SKU"].str.strip(),
                      "day": pd.to_datetime(s["ship_day"]),
                      "u": pd.to_numeric(s["shipped_units"], errors="coerce")})
    r = pd.DataFrame({"site": r["site_code"].str.strip(), "SKU": r["SKU"].str.strip(),
                      "day": pd.to_datetime(r["receipt_date"]),
                      "u": pd.to_numeric(r["units_received"], errors="coerce")})
    s["k"] = s["site"] + "|" + s["SKU"]
    r["k"] = r["site"] + "|" + r["SKU"]
    snap["k"] = snap["site_code"].str.strip() + "|" + snap["SKU"].str.strip()

    days = pd.date_range(min(s["day"].min(), r["day"].min()), snap_day)
    S = s.pivot_table(index="day", columns="k", values="u", aggfunc="sum").reindex(days).fillna(0.0)
    R = r.pivot_table(index="day", columns="k", values="u", aggfunc="sum").reindex(days).fillna(0.0)
    cols = S.columns.union(R.columns).union(pd.Index(snap["k"]))
    S = S.reindex(columns=cols, fill_value=0.0)
    R = R.reindex(columns=cols, fill_value=0.0)
    net = R - S
    upper = net.cumsum()
    after = net[::-1].cumsum()[::-1] - net          # net flow strictly after day t
    lower = snap.set_index("k")["inventory_units"].reindex(cols).fillna(0.0) - after

    # Per site x SKU, from first activity onward.
    started = (R + S).cumsum() > 0
    long = pd.concat({"received": R, "shipped": S, "stock_upper": upper,
                      "stock_lower": lower}, axis=1)
    long = long.stack(level=1, future_stack=True)
    long = long[started.stack(future_stack=True).reindex(long.index).to_numpy()]
    long.index.names = ["ship_day", "k"]
    long = long.reset_index()
    long[["site_code", "SKU"]] = long["k"].str.split("|", n=1, expand=True)
    long = long[["site_code", "SKU", "ship_day", "received", "shipped", "stock_upper", "stock_lower"]]
    long.to_csv(args.sku_out, sep="\t", index=False, date_format="%Y-%m-%d")

    trail = S.rolling(28, min_periods=1).sum().shift(1).fillna(0.0)   # prior 28 days
    active = trail > 0
    oos = active & (upper <= 0)
    tot = pd.DataFrame({
        "received": R.sum(axis=1),
        "shipped": S.sum(axis=1),
        "stock_upper": upper.clip(lower=0).sum(axis=1),
        "stock_lower": lower.clip(lower=0).sum(axis=1),
        "active_items": active.sum(axis=1),
        "oos_items": oos.sum(axis=1),
        "oos_demand_share": trail.where(oos, 0.0).sum(axis=1) / trail.sum(axis=1).where(lambda x: x > 0),
    })
    tot["stock_cover_days"] = tot["stock_upper"] / (trail.sum(axis=1) / 28).where(lambda x: x > 0)
    tot.index.name = "ship_day"
    tot.reset_index().to_csv(args.total_out, sep="\t", index=False, date_format="%Y-%m-%d")
    print(f"wrote {len(long):,} rows -> {args.sku_out}")
    print(f"wrote {len(tot):,} rows -> {args.total_out}")
    print(tot.iloc[::30].round(3).to_string())


if __name__ == "__main__":
    main()
