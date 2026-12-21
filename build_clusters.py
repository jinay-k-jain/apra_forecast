#!/usr/bin/env python3
"""Group SKU x site series into clusters of similar products, for forecast.py --clusters.

Two groupings, combined into one cluster id:
  form          product form read from the product name (product_master.tsv sku_name):
                tablet, capsule, liquid, topical, injection, powder, wash, gift_set, other
  demand_class  how the series sold up to --train-end (Syntetos-Boylan classes on
                ADI = days per sale and CV2 = squared coefficient of variation of the
                sale sizes, from the series' first sale to --train-end):
                  smooth        ADI < 1.32, CV2 < 0.49   sells most days, steady amounts
                  erratic       ADI < 1.32, CV2 >= 0.49  sells most days, amounts jump
                  intermittent  ADI >= 1.32, CV2 < 0.49  sells now and then, steady amounts
                  lumpy         ADI >= 1.32, CV2 >= 0.49 rare, uneven orders
                  new           fewer than 2 sale days before --train-end
  cluster       form x demand_class, with clusters under --min-size series merged into
                "<demand_class>|other_form"
Only sales up to --train-end are used, so a backtest from that date has no leak.

Output columns: SKU, postal_code (= site), form, demand_class, cluster.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

FORMS = [   # first match wins
    ("gift_set", r"\bgift\b|\bset\b|\bkit\b|\bcombo\b|\bpack of\b"),
    ("injection", r"injection|\binj\b|\bvial\b|\bpen\b|prefilled|cartridge"),
    ("tablet", r"tablet|\btab\b"),
    ("capsule", r"capsule|\bcap\b|softgel|\bgems\b"),
    ("liquid", r"syrup|suspension|solution|\bdrops?\b|\boral\b|liquid|elixir|tonic"),
    ("powder", r"powder|sachet|granule"),
    ("wash", r"wash|soap|shampoo|bathing|bath|cleanser|conditioner"),
    ("topical", r"cream|gel|lotion|ointment|serum|sunscreen|\bspf\b|\boil\b|balm|moisturi|"
                r"spray|paste|mask|scrub|mist|toner|lip"),
]


def form_of(name: str) -> str:
    n = (name or "").lower()
    for form, pat in FORMS:
        if re.search(pat, n):
            return form
    return "other"


def demand_class(units: np.ndarray) -> str:
    sold = units[units > 0]
    if len(sold) < 2:
        return "new"
    adi = len(units) / len(sold)
    cv2 = (sold.std() / sold.mean()) ** 2 if sold.mean() > 0 else 0.0
    if adi < 1.32:
        return "smooth" if cv2 < 0.49 else "erratic"
    return "intermittent" if cv2 < 0.49 else "lumpy"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sales", default=os.path.join(HERE, "data", "client", "sku_site.tsv"),
                    help="SKU x site sales (postal_code = site), as built by baseline.py")
    ap.add_argument("--product-master",
                    default=os.path.join(HERE, "data", "client", "product_master.tsv"))
    ap.add_argument("--train-end", required=True)
    ap.add_argument("--min-size", type=int, default=20)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    s = pd.read_csv(args.sales, sep="\t", dtype={"SKU": str, "postal_code": str},
                    parse_dates=["ship_day"])
    s["SKU"] = s["SKU"].str.strip()
    te = pd.Timestamp(args.train_end)
    series = s[["SKU", "postal_code"]].drop_duplicates()
    hist = s[s["ship_day"] <= te]
    daily = hist.groupby(["SKU", "postal_code", "ship_day"])["shipped_units"].sum()
    classes = {}
    for key, g in daily.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        idx = pd.date_range(g.index.min(), te)
        classes[key] = demand_class(g.reindex(idx, fill_value=0.0).to_numpy())
    series["demand_class"] = [classes.get(k, "new")
                              for k in zip(series["SKU"], series["postal_code"])]

    pm = pd.read_csv(args.product_master, sep="\t", dtype=str, keep_default_na=False)
    names = pm.assign(SKU=pm["SKU"].str.strip()).set_index("SKU")["sku_name"]
    series["form"] = [form_of(names.get(k, "")) for k in series["SKU"]]
    series["cluster"] = series["form"] + "|" + series["demand_class"]
    size = series["cluster"].map(series["cluster"].value_counts())
    small = size < args.min_size
    series.loc[small, "cluster"] = "other_form|" + series.loc[small, "demand_class"]

    series[["SKU", "postal_code", "form", "demand_class", "cluster"]].to_csv(
        args.out, sep="\t", index=False)
    print(f"[clusters] {len(series):,} series, train <= {te.date()} -> {args.out}")
    print(series["form"].value_counts().to_string())
    print(series["demand_class"].value_counts().to_string())
    print(f"{series['cluster'].nunique()} clusters")


if __name__ == "__main__":
    main()
