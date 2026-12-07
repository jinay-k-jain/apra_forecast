#!/usr/bin/env python3
"""
Collapse PINs into a few demand regions so local weather can be used.

A model per PIN forecasts ~0 (most PIN-days have no sale), so instead:
  region = BLR (560xxx) | NCR (110/121/122/201xxx) | REST (everything else)
Each region gets its own daily weather: the PIN weather from weather_india.tsv
averaged over the region's PINs, weighted by units shipped up to --weight-end
(keep it <= the train end so no test sales leak in).

Outputs
  --sales-out    with_price.tsv rows with postal_code replaced by the region label
                 (feed to forecast.py --grain zip)
  --weather-out  region x day weather (feed to forecast.py --weather)
  --map-out      postal_code -> region (feed to topdown_backtest.py --region-map)
"""
import argparse
import os

import pandas as pd

from fetch_weather_india import PARAMS, add_derived

HERE = os.path.dirname(os.path.abspath(__file__))
REGIONS = {"BLR": ("560",), "NCR": ("110", "121", "122", "201")}


def region_of(pin: str) -> str:
    for name, prefixes in REGIONS.items():
        if pin[:3] in prefixes:
            return name
    return "REST"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(HERE, "data", "client", "with_price.tsv"))
    ap.add_argument("--weather", default=os.path.join(HERE, "data", "external", "weather_india.tsv"))
    ap.add_argument("--weight-end", required=True)
    ap.add_argument("--sales-out", default=os.path.join(HERE, "data", "client", "with_price_regions.tsv"))
    ap.add_argument("--weather-out", default=os.path.join(HERE, "data", "external", "weather_regions.tsv"))
    ap.add_argument("--map-out", default=os.path.join(HERE, "data", "client", "region_map.tsv"))
    args = ap.parse_args()

    d = pd.read_csv(args.input, sep="\t", dtype={"postal_code": str, "SKU": str})
    d["postal_code"] = d["postal_code"].str.strip()
    rmap = pd.DataFrame({"postal_code": sorted(d["postal_code"].unique())})
    rmap["region"] = rmap["postal_code"].map(region_of)
    rmap.to_csv(args.map_out, sep="\t", index=False)

    reg = d.copy()
    reg["postal_code"] = reg["postal_code"].map(region_of)
    reg.to_csv(args.sales_out, sep="\t", index=False)

    wx = pd.read_csv(args.weather, sep="\t", dtype={"postal_code": str}, parse_dates=["ship_day"])
    raw = list(PARAMS.values())
    wts = (d[d["ship_day"] <= args.weight_end].groupby("postal_code")["shipped_units"].sum()
           .rename("w").reset_index())
    wx = wx.merge(wts, on="postal_code", how="inner").merge(rmap, on="postal_code")
    out = (wx[raw].mul(wx["w"], axis=0).groupby([wx["region"], wx["ship_day"]]).sum()
           .div(wx.groupby(["region", "ship_day"])["w"].sum(), axis=0).reset_index()
           .rename(columns={"region": "postal_code"}))
    out = add_derived(out, "postal_code")
    out["ship_day"] = out["ship_day"].dt.date
    out.to_csv(args.weather_out, sep="\t", index=False, float_format="%.3f")

    share = reg.groupby("postal_code")["shipped_units"].sum()
    print(f"regions (unit share): {(share / share.sum()).round(3).to_dict()}")
    print(out.groupby("postal_code")[["temp_max", "precip_mm", "humidity"]].mean().round(1).to_string())
    print(f"wrote {args.sales_out}, {args.weather_out}, {args.map_out}")


if __name__ == "__main__":
    main()
