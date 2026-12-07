#!/usr/bin/env python3
"""Top-down rolling-origin backtest at the SKU x postal_code x day grain.

Why top-down: in the India client data most SKU-ZIP pairs sell once a year and
~84% of post-May units come from SKU-ZIP pairs never seen before, so a
bottom-up per-series model forecasts ~0. Instead:

  Level 1  daily total      : forecast of total units per day
                              (--level1 mean28: mean of the last 28 known days
                               before each origin, flat over the block; or
                               --level1 <file>: a forecast.py --grain overall
                               backtest TSV, e.g. the LightGBM+holidays model)
  Level 2  SKU x day        : total x SKU share of units in the last
                              --sku-window days before the origin
  Level 3  SKU x ZIP x day  : SKU forecast x ZIP share of that SKU's units in
                              all history before the origin

Origins every --refresh-days from --test-start (same protocol as forecast.py
--train-end ... --refresh-days 28): only data strictly before each origin is
used. Days with no shipments in the whole dataset are real zeros by default
(--empty-days zero); with --empty-days missing they are excluded from
the output and scoring. The output holds every SKU x ZIP x day row where actual
> 0 or forecast > 0 (rows with both 0 do not affect WAPE).
"""
import argparse
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load(path):
    d = pd.read_csv(path, sep="\t", dtype={"postal_code": str, "SKU": str})
    d["ship_day"] = pd.to_datetime(d["ship_day"], format="%Y-%m-%d")
    return (d.groupby(["SKU", "postal_code", "ship_day"], as_index=False)
             ["shipped_units"].sum().rename(columns={"shipped_units": "actual_units"}))


AGE_BUCKETS = [(0, 30), (31, 60), (61, 120), (121, 10_000)]


def age_bucket(days):
    for lo, hi in AGE_BUCKETS:
        if lo <= days <= hi:
            return f"{lo}-{hi}"
    return "na"


class LaunchModel:
    """Expected daily units for SKUs that have received stock (receipts.tsv) but
    have not sold yet ("pending launches"). Rates are measured only on 28-day
    blocks that end on or before the origin (leakage-free): for each past block
    start o', the SKUs pending at o' and the units they sold in [o', o'+28).
    Rate groups: receipt-age bucket x Sub Category, shrunk toward the
    age-bucket rate (pseudo-count PRIOR_SKUS pending SKUs)."""
    PRIOR_SKUS = 50

    def __init__(self, sales, receipts, product_master, block_days,
                 group_by="subcat", max_age=None):
        self.group_by = group_by
        self.max_age = max_age
        self.sales = sales
        self.first_rec = receipts.groupby("SKU")["receipt_date"].min()
        self.rec = receipts
        self.subcat = product_master.set_index("SKU")["sub_category"]
        self.block = pd.Timedelta(days=block_days)

    def pending(self, origin):
        sold = set(self.sales.loc[self.sales["ship_day"] < origin, "SKU"])
        rec = self.first_rec[self.first_rec < origin]
        p = rec[~rec.index.isin(sold)].to_frame("first_rec")
        p["age"] = [age_bucket((origin - d).days) for d in p["first_rec"]]
        if self.group_by == "qty":
            qty = (self.rec[self.rec["receipt_date"] < origin]
                   .groupby("SKU")["units_received"].sum().reindex(p.index).fillna(0.0))
            # Quintile of quantity received among SKUs pending at this origin.
            p["subcat"] = (pd.qcut(qty.rank(method="first"), 5, labels=False).astype(str)
                           if len(p) >= 5 else "0")
        else:
            p["subcat"] = self.subcat.reindex(p.index).fillna("?").to_numpy()
        if self.max_age is not None:
            p = p[[(origin - d).days <= self.max_age for d in p["first_rec"]]]
        return p

    def rates(self, origin):
        obs = []
        o = origin - self.block
        while o >= self.sales["ship_day"].min():
            p = self.pending(o)
            nxt = self.sales[(self.sales["ship_day"] >= o) & (self.sales["ship_day"] < o + self.block)]
            u = nxt[nxt["SKU"].isin(p.index)].groupby("SKU")["actual_units"].sum()
            p["units"] = u.reindex(p.index).fillna(0.0).to_numpy()
            obs.append(p)
            o -= self.block
        if not obs:
            return None
        h = pd.concat(obs)
        days = self.block.days
        by_age = h.groupby("age")["units"].sum() / (h.groupby("age").size() * days)
        g = h.groupby(["age", "subcat"])["units"].agg(["sum", "size"])
        prior = by_age.reindex(g.index.get_level_values("age")).to_numpy()
        g["rate"] = (g["sum"] + self.PRIOR_SKUS * days * prior) / ((g["size"] + self.PRIOR_SKUS) * days)
        return by_age, g["rate"]

    def expected(self, origin):
        """DataFrame[SKU, rate, site] for SKUs pending at origin."""
        p = self.pending(origin)
        r = self.rates(origin)
        if r is None or p.empty:
            return pd.DataFrame(columns=["SKU", "rate", "site"])
        by_age, grp = r
        key = list(zip(p["age"], p["subcat"]))
        rate = pd.Series(grp.reindex(key).to_numpy(), index=p.index)
        rate = rate.fillna(pd.Series(by_age.reindex(p["age"]).to_numpy(), index=p.index)).fillna(0.0)
        rec = self.rec[(self.rec["receipt_date"] < origin) & self.rec["SKU"].isin(p.index)]
        site = rec.groupby(["SKU", "site_code"])["units_received"].sum().reset_index()
        site = site.sort_values("units_received").drop_duplicates("SKU", keep="last").set_index("SKU")["site_code"]
        return pd.DataFrame({"SKU": p.index, "rate": rate.to_numpy(),
                             "site": site.reindex(p.index).to_numpy()})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default=os.path.join(HERE, "data", "client", "with_price.tsv"))
    ap.add_argument("--test-start", default="2026-06-01")
    ap.add_argument("--refresh-days", type=int, default=28)
    ap.add_argument("--level1", default="mean28",
                    help="'mean28' or path to a forecast.py --grain overall backtest TSV")
    ap.add_argument("--sku-window", type=int, default=28)
    ap.add_argument("--empty-days", choices=["zero", "missing"], default="zero",
                    help="Days with no shipments in the whole dataset: 'zero' = real zero "
                         "demand (kept in level-1 history and in scoring); 'missing' = "
                         "data outage (skipped in level-1 history, excluded from scoring)")
    ap.add_argument("--receipts", default=None,
                    help="receipts.tsv: give pending-launch SKUs (stock received, no sale "
                         "yet) a forecast taken out of the daily total")
    ap.add_argument("--launch-group", choices=["subcat", "qty"], default="subcat",
                    help="Launch-rate groups: receipt age x Sub Category, or receipt age x "
                         "quintile of units received")
    ap.add_argument("--launch-max-age", type=int, default=None,
                    help="Ignore pending SKUs whose first receipt is older than this many days")
    ap.add_argument("--product-master", default=os.path.join(HERE, "data", "client", "product_master.tsv"))
    ap.add_argument("--launch-top-zips", type=int, default=10,
                    help="Pending SKUs are spread over this many top ZIPs of the receiving site")
    ap.add_argument("--region-map", default=None,
                    help="region_map.tsv (postal_code, region) from make_regions.py. Each "
                         "region's daily forecast is split over that region's SKU-ZIP pairs. "
                         "If --level1 is region-level (forecast.py --grain zip on region labels) "
                         "it is used as is; if it is a national total, it is first split into "
                         "regions by each region's share of the last --region-window days.")
    ap.add_argument("--region-window", type=int, default=28,
                    help="Days of recent history behind the region shares of a national --level1")
    ap.add_argument("--out", default=os.path.join(HERE, "outputs", "backtest_doc_pharma_2026.tsv"))
    args = ap.parse_args()
    if args.region_map and args.level1 == "mean28":
        ap.error("--region-map needs a region-level --level1 file")
    if args.region_map and args.receipts:
        ap.error("--region-map and --receipts cannot be combined")

    df = load(args.input)
    first, last = df["ship_day"].min(), df["ship_day"].max()
    total = (df.groupby("ship_day")["actual_units"].sum()
               .reindex(pd.date_range(first, last), fill_value=0.0))
    empty = set(total.index[total == 0])
    if args.empty_days == "missing":
        outage = empty
        total = total.where(total > 0)                  # NaN on outage days
    else:
        outage = set()                                  # empty days = real zeros
    print(f"[empty-days] {len(empty)} day(s) with no shipments treated as "
          f"{'MISSING' if outage else 'ZERO demand'}")
    test_start = pd.Timestamp(args.test_start)
    test_days = [d for d in pd.date_range(test_start, last) if d not in outage]
    print(f"[data] {first.date()}..{last.date()} | test {test_start.date()}..{last.date()} "
          f"({len(test_days)} scored days; outage days excluded: "
          f"{sorted(str(d.date()) for d in outage if d >= test_start)})")

    launch = None
    if args.receipts:
        rc = pd.read_csv(args.receipts, sep="\t", dtype={"SKU": str, "site_code": str})
        rc["receipt_date"] = pd.to_datetime(rc["receipt_date"], format="%Y-%m-%d")
        pm = pd.read_csv(args.product_master, sep="\t", dtype=str, keep_default_na=False)
        launch = LaunchModel(df, rc, pm, args.refresh_days,
                             group_by=args.launch_group, max_age=args.launch_max_age)
        raw = pd.read_csv(args.input, sep="\t", dtype={"postal_code": str, "SKU": str})
        raw["ship_day"] = pd.to_datetime(raw["ship_day"], format="%Y-%m-%d")

    l1_file = None
    region_of, l1_region = None, None
    if args.level1 != "mean28":
        l1 = pd.read_csv(args.level1, sep="\t", parse_dates=["ship_day"],
                         dtype={"postal_code": str})
        l1_file = l1.groupby("ship_day")["forecast_units"].sum()
        if args.region_map:
            rm = pd.read_csv(args.region_map, sep="\t", dtype=str)
            region_of = rm.set_index("postal_code")["region"]
            if "postal_code" in l1.columns:
                l1_region = l1.pivot_table(index="ship_day", columns="postal_code",
                                           values="forecast_units", aggfunc="sum")
                print(f"[regions] region-level level1: {list(l1_region.columns)}")
            else:
                print(f"[regions] national level1 split by region share of the last "
                      f"{args.region_window} days")

    chunks = []
    origin = test_start
    while origin <= last:
        block = [d for d in test_days if origin <= d < origin + pd.Timedelta(days=args.refresh_days)]
        hist = df[df["ship_day"] < origin]
        # Level 1: daily total.
        if l1_file is None:
            lvl = total[total.index < origin].dropna().iloc[-28:].mean()
            l1_fc = pd.Series(lvl, index=block)
        else:
            l1_fc = l1_file.reindex(block).fillna(0.0)
        # Level 2: SKU shares over the recent window.
        recent = hist[hist["ship_day"] >= origin - pd.Timedelta(days=args.sku_window)]
        sku_share = recent.groupby("SKU")["actual_units"].sum()
        sku_share = sku_share / sku_share.sum()
        # Level 3: ZIP shares within each SKU over all history before the origin.
        sz = hist[hist["SKU"].isin(sku_share.index)].groupby(["SKU", "postal_code"])["actual_units"].sum()
        zip_share = (sz / sz.groupby(level="SKU").transform("sum")).rename("zip_share").reset_index()
        weights = zip_share.merge(sku_share.rename("sku_share").reset_index(), on="SKU")
        weights["w"] = weights["sku_share"] * weights["zip_share"]
        n_pending, new_share = 0, 0.0
        if launch is not None and len(l1_fc):
            exp = launch.expected(origin)
            lvl_mean = float(l1_fc.mean())
            if len(exp) and lvl_mean > 0:
                # Volume for pending launches comes OUT of the daily total
                # (the total already contains it), capped at 50%.
                new_share = min(exp["rate"].sum() / lvl_mean, 0.5)
                exp["sku_w"] = exp["rate"] / exp["rate"].sum() * new_share
                # ZIP split: top ZIPs served by the receiving site (last 56 days).
                sh = raw[(raw["ship_day"] < origin)
                         & (raw["ship_day"] >= origin - pd.Timedelta(days=56))]
                site_zip = sh.groupby(["Site_Code", "postal_code"])["shipped_units"].sum()
                all_zip = sh.groupby("postal_code")["shipped_units"].sum()
                parts = []
                for site, grp in exp.groupby(exp["site"].fillna("?")):
                    z = site_zip.loc[site] if site in site_zip.index.get_level_values(0) else all_zip
                    z = z.nlargest(args.launch_top_zips)
                    z = (z / z.sum()).rename("zip_share").reset_index()
                    parts.append(grp[["SKU", "sku_w"]].merge(z, how="cross"))
                pend_w = pd.concat(parts, ignore_index=True)
                pend_w["w"] = pend_w["sku_w"] * pend_w["zip_share"]
                weights["w"] = weights["w"] * (1.0 - new_share)
                weights = pd.concat([weights[["SKU", "postal_code", "w"]],
                                     pend_w[["SKU", "postal_code", "w"]]], ignore_index=True)
                n_pending = len(exp)
        if region_of is not None and l1_region is None:
            # National level1 -> regions by recent share (falls back to all history
            # if the window is empty).
            rec = hist[hist["ship_day"] >= origin - pd.Timedelta(days=args.region_window)]
            src = rec if rec["actual_units"].sum() > 0 else hist
            rs = src.groupby(src["postal_code"].map(region_of))["actual_units"].sum()
            rs = rs / rs.sum()
            blk_reg = pd.DataFrame({r: l1_fc * s for r, s in rs.items()})
            print(f"[regions {origin.date()}] shares {rs.round(3).to_dict()}")
        else:
            blk_reg = None
        if region_of is not None:
            reg_src = blk_reg if blk_reg is not None else l1_region
            # Split each region's own forecast over that region's SKU-ZIP pairs.
            weights = weights[["SKU", "postal_code", "w"]].copy()
            weights["region"] = weights["postal_code"].map(region_of)
            # Regions whose SKUs all went quiet in the last window: fall back to
            # the region's all-history SKU-ZIP mix.
            hist_r = hist.assign(region=hist["postal_code"].map(region_of))
            have = weights.groupby("region")["w"].sum()
            for r in reg_src.columns:
                if have.get(r, 0) > 0:
                    continue
                fb = hist_r[hist_r["region"] == r].groupby(["SKU", "postal_code"])[
                    "actual_units"].sum().rename("w").reset_index()
                fb["region"] = r
                weights = pd.concat([weights, fb], ignore_index=True)
            weights["w"] = weights["w"] / weights.groupby("region")["w"].transform("sum")
            reg_fc = reg_src.reindex(block).fillna(0.0)
            for day in block:
                c = weights[["SKU", "postal_code"]].copy()
                c["ship_day"] = day
                c["forecast_units"] = (weights["w"]
                                       * weights["region"].map(reg_fc.loc[day]).fillna(0.0)).to_numpy()
                chunks.append(c)
        else:
            for day, lvl in l1_fc.items():
                c = weights[["SKU", "postal_code"]].copy()
                c["ship_day"] = day
                c["forecast_units"] = weights["w"].to_numpy() * lvl
                chunks.append(c)
        print(f"[origin {origin.date()}] {len(block)} days | level1 "
              f"{l1_fc.mean():.1f}/day | {len(sku_share)} SKUs, {len(weights)} SKU-ZIP pairs"
              + (f" | {n_pending} pending launches get {new_share:.1%} of the total"
                 if launch is not None else ""))
        origin += pd.Timedelta(days=args.refresh_days)

    fc = pd.concat(chunks, ignore_index=True)
    act = df[df["ship_day"].isin(test_days)]
    out = act.merge(fc, on=["SKU", "postal_code", "ship_day"], how="outer")
    out[["actual_units", "forecast_units"]] = out[["actual_units", "forecast_units"]].fillna(0.0)
    out = out[(out["actual_units"] > 0) | (out["forecast_units"] > 0)]
    out = out.sort_values(["SKU", "postal_code", "ship_day"])
    out["forecast_units"] = out["forecast_units"].round(4)
    out["ship_day"] = out["ship_day"].dt.strftime("%Y-%m-%d")
    out[["SKU", "postal_code", "ship_day", "actual_units", "forecast_units"]].to_csv(
        args.out, sep="\t", index=False)
    print(f"[out] {len(out):,} rows -> {args.out} | actual {out['actual_units'].sum():,.0f} "
          f"| forecast {out['forecast_units'].sum():,.0f}")


if __name__ == "__main__":
    main()
