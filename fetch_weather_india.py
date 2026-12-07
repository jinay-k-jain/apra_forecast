#!/usr/bin/env python3
"""
Fetch historical daily weather for the Indian PIN codes in with_price.tsv.

  - Geocoding: OFFLINE, from india_postal_codes.csv (GeoNames IN.zip, CC-BY 4.0).
    Unmatched PINs fall back to the centroid of their 5-, 4-, 3- then 2-digit
    PIN prefix. No postal code ever leaves this machine.
  - Weather : NASA POWER daily point API (public domain, no API key, commercial
    use allowed). PINs are snapped to POWER's native 0.5 x 0.625 degree grid and
    only the grid-cell centres are sent, one request per cell.

Outputs
  --output          one row per postal_code x ship_day (native grain)
  --overall-output  one row per ship_day with postal_code="ALL": the average over
                    PINs weighted by units shipped up to --weight-end, for
                    forecast.py --grain overall (an unweighted mean of 1,208 PINs
                    would overweight places that barely buy anything)

Columns: temp_mean, temp_max, temp_min, precip_mm, humidity, is_hot,
         is_heavy_rain, precip_roll7, rain_days7
"""

import argparse
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMS = {"T2M": "temp_mean", "T2M_MAX": "temp_max", "T2M_MIN": "temp_min",
          "PRECTOTCORR": "precip_mm", "RH2M": "humidity"}
LAT_STEP, LON_STEP = 0.5, 0.625      # POWER meteorology grid (MERRA-2 / GEOS-IT)
HOT_C = 38.0                          # Indian plains: hot day threshold (max temp)
HEAVY_RAIN_MM = 15.0                  # IMD "moderate+" rain in a day


def geocode(pins, table_path):
    g = pd.read_csv(table_path, dtype={"postal_code": str})
    g = g.dropna(subset=["latitude", "longitude"])
    exact = g.set_index("postal_code")[["latitude", "longitude"]]
    out, how = {}, {}
    for pin in pins:
        if pin in exact.index:
            out[pin] = tuple(exact.loc[pin]); how[pin] = "exact"
            continue
        for k in (5, 4, 3, 2):
            sub = g[g["postal_code"].str[:k] == pin[:k]]
            if len(sub):
                out[pin] = (sub.latitude.mean(), sub.longitude.mean())
                how[pin] = f"prefix{k}"
                break
        else:
            how[pin] = "none"
    return out, how


def cell_of(lat, lon):
    """Centre of the POWER grid cell containing (lat, lon)."""
    clat = (np.floor(lat / LAT_STEP) + 0.5) * LAT_STEP
    clon = (np.floor(lon / LON_STEP) + 0.5) * LON_STEP
    return round(float(clat), 4), round(float(clon), 4)


def fetch_cell(lat, lon, start, end, retries=4):
    qs = urllib.parse.urlencode({
        "parameters": ",".join(PARAMS), "community": "AG",
        "latitude": lat, "longitude": lon,
        "start": start.replace("-", ""), "end": end.replace("-", ""),
        "format": "JSON", "time-standard": "LST"})
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{POWER_URL}?{qs}", timeout=90) as r:
                data = json.loads(r.read().decode("utf-8"))
            p = data["properties"]["parameter"]
            df = pd.DataFrame({PARAMS[k]: pd.Series(v) for k, v in p.items()})
            df.index = pd.to_datetime(df.index, format="%Y%m%d")
            return df.replace(-999.0, np.nan).rename_axis("ship_day").reset_index()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"POWER request failed for cell ({lat}, {lon}): {last}")


def add_derived(wx, key):
    wx = wx.sort_values([key, "ship_day"]).copy()
    wx["is_hot"] = (wx["temp_max"] >= HOT_C).astype("int8")
    wx["is_heavy_rain"] = (wx["precip_mm"] >= HEAVY_RAIN_MM).astype("int8")
    g = wx.groupby(key, sort=False)
    wx["precip_roll7"] = g["precip_mm"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    wx["rain_days7"] = (wx["precip_mm"] >= 2.5).astype(float).groupby(wx[key]).transform(
        lambda s: s.rolling(7, min_periods=1).sum())
    return wx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(HERE, "data", "client", "with_price.tsv"))
    ap.add_argument("--postal-table", default=os.path.join(HERE, "data", "external", "india_postal_codes.csv"))
    ap.add_argument("--output", default=os.path.join(HERE, "data", "external", "weather_india.tsv"))
    ap.add_argument("--overall-output", default=os.path.join(HERE, "data", "external", "weather_india_overall.tsv"))
    ap.add_argument("--start", default=None, help="Default: first ship_day minus 30 days")
    ap.add_argument("--end", default=None, help="Default: last ship_day")
    ap.add_argument("--weight-end", default="2026-05-31",
                    help="Units shipped up to this day weight the overall series "
                         "(kept at/before the earliest train end so no test sales leak in)")
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "forecast_runs", "weather_cache"))
    args = ap.parse_args()

    d = pd.read_csv(args.input, sep="\t", dtype={"postal_code": str}, parse_dates=["ship_day"])
    d["postal_code"] = d["postal_code"].str.strip()
    start = args.start or str((d.ship_day.min() - pd.Timedelta(days=30)).date())
    end = args.end or str(d.ship_day.max().date())
    pins = sorted(d["postal_code"].dropna().unique())

    coords, how = geocode(pins, args.postal_table)
    counts = pd.Series(how).value_counts().to_dict()
    print(f"Geocoded {len(coords)}/{len(pins)} PINs offline: {counts}")

    pin_cell = {p: cell_of(*coords[p]) for p in coords}
    cells = sorted(set(pin_cell.values()))
    print(f"{len(cells)} weather grid cells, {start}..{end}")

    os.makedirs(args.cache_dir, exist_ok=True)
    frames = {}
    for i, (lat, lon) in enumerate(cells, 1):
        path = os.path.join(args.cache_dir, f"{lat}_{lon}_{start}_{end}.tsv")
        if os.path.exists(path):
            wx = pd.read_csv(path, sep="\t", parse_dates=["ship_day"])
        else:
            wx = fetch_cell(lat, lon, start, end)
            wx.to_csv(path, sep="\t", index=False)
            time.sleep(0.5)
        frames[(lat, lon)] = wx
        if i % 25 == 0 or i == len(cells):
            print(f"  {i}/{len(cells)} cells")

    rows = []
    for pin, c in pin_cell.items():
        w = frames[c].copy()
        w.insert(0, "postal_code", pin)
        rows.append(w)
    wx = pd.concat(rows, ignore_index=True)
    raw_cols = list(PARAMS.values())
    miss = wx[raw_cols].isna().mean().round(4).to_dict()
    print(f"Missing share per variable: {miss}")
    wx[raw_cols] = wx.groupby("postal_code")[raw_cols].transform(lambda s: s.ffill().bfill())

    # Demand-weighted overall series (weights from history up to --weight-end).
    wts = d[d.ship_day <= args.weight_end].groupby("postal_code")["shipped_units"].sum()
    wts = wts[wts.index.isin(pin_cell)]
    ov = wx[wx.postal_code.isin(wts.index)].copy()
    ov["w"] = ov.postal_code.map(wts)
    overall = (ov[raw_cols].mul(ov["w"], axis=0).groupby(ov["ship_day"]).sum()
               .div(ov.groupby("ship_day")["w"].sum(), axis=0).reset_index())
    overall.insert(0, "postal_code", "ALL")

    wx = add_derived(wx, "postal_code")
    overall = add_derived(overall, "postal_code")
    wx["ship_day"] = wx["ship_day"].dt.date
    overall["ship_day"] = overall["ship_day"].dt.date
    wx.to_csv(args.output, sep="\t", index=False, float_format="%.2f")
    overall.to_csv(args.overall_output, sep="\t", index=False, float_format="%.3f")
    print(f"Wrote {len(wx):,} rows ({wx.postal_code.nunique()} PINs) -> {args.output}")
    print(f"Wrote {len(overall):,} rows (demand-weighted) -> {args.overall_output}")
    print(overall[raw_cols].describe().round(1).to_string())


if __name__ == "__main__":
    main()
