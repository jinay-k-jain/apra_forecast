#!/usr/bin/env python3
"""
Daily air quality (PM2.5, PM10, Indian AQI) for the PIN codes in with_price.tsv.

  - Source : Copernicus Atmosphere Monitoring Service (CAMS) global atmospheric
    composition forecasts, via the Atmosphere Data Store (ADS). Free, commercial
    use allowed (Copernicus licence). Needs a free ADS account and its API key in
    ~/.cdsapirc:
        url: https://ads.atmosphere.copernicus.eu/api
        key: <your personal access token>
    and the dataset's licence accepted once on its ADS page.
  - Request: one India bounding box per month (cached); only the box is sent, no
    PIN codes or sales. PINs are geocoded offline (india_postal_codes.csv) and
    take the nearest CAMS grid point (~0.4 degrees).
  - AQI    : India National AQI (CPCB) sub-indices for 24-h PM2.5 and PM10; AQI
    is the larger of the two. (The official AQI also uses gases when measured,
    so this is a PM-based AQI; PM drives it in Indian cities on most days.)

Outputs (all keyed by postal_code, ship_day; feed any of them to forecast.py
--weather together with the matching weather file):
  --output          per PIN
  --overall-output  postal_code="ALL", average weighted by units up to --weight-end
  --region-output   per region of --region-map (make_regions.py), same weighting
"""
import argparse
import glob
import os
import zipfile

import numpy as np
import pandas as pd

from fetch_weather_india import geocode

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET = "cams-global-atmospheric-composition-forecasts"
IST = pd.Timedelta(hours=5, minutes=30)
# CPCB National AQI breakpoints: (conc_lo, conc_hi, aqi_lo, aqi_hi), 24-h ug/m3.
PM25_BP = [(0, 30, 0, 50), (30, 60, 50, 100), (60, 90, 100, 200), (90, 120, 200, 300),
           (120, 250, 300, 400), (250, 500, 400, 500)]
PM10_BP = [(0, 50, 0, 50), (50, 100, 50, 100), (100, 250, 100, 200), (250, 350, 200, 300),
           (350, 430, 300, 400), (430, 1000, 400, 500)]


def sub_index(conc, bps):
    c = np.asarray(conc, float)
    out = np.full(c.shape, np.nan)
    for lo, hi, alo, ahi in bps:
        m = (c >= lo) & (c <= hi) & np.isnan(out)
        out[m] = alo + (c[m] - lo) * (ahi - alo) / (hi - lo)
    out[c > bps[-1][1]] = bps[-1][3]
    return out


def india_aqi(pm25, pm10):
    return np.fmax(sub_index(pm25, PM25_BP), sub_index(pm10, PM10_BP))


def month_ranges(start, end):
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        m_end = min(s + pd.offsets.MonthEnd(0), e)
        yield s, m_end
        s = m_end + pd.Timedelta(days=1)


def download(start, end, area, cache_dir):
    import cdsapi
    client = cdsapi.Client()
    files = []
    for s, e in month_ranges(start, end):
        target = os.path.join(cache_dir, f"cams_pm_{s.date()}_{e.date()}.zip")
        if not os.path.exists(target):
            print(f"  requesting {s.date()}..{e.date()} (ADS queue can take minutes)")
            client.retrieve(DATASET, {
                "variable": ["particulate_matter_2.5um", "particulate_matter_10um"],
                "date": [f"{s.date()}/{e.date()}"],
                "time": ["00:00"],
                "leadtime_hour": [str(h) for h in range(0, 24, 3)],
                "type": ["forecast"],
                "data_format": "netcdf_zip",
                "area": area,
            }).download(target)
        files.append(target)
    return files


def open_nc(path, cache_dir):
    import xarray as xr
    if zipfile.is_zipfile(path):
        out = os.path.join(cache_dir, os.path.splitext(os.path.basename(path))[0])
        if not os.path.isdir(out):
            with zipfile.ZipFile(path) as z:
                z.extractall(out)
        paths = sorted(glob.glob(os.path.join(out, "*.nc")))
        return xr.merge([xr.open_dataset(p) for p in paths])
    return xr.open_dataset(path)


def to_daily(ds, lats, lons):
    """Nearest-grid-point PM series for each (lat, lon) -> daily IST means in ug/m3."""
    import xarray as xr
    lat_name = "latitude" if "latitude" in ds.dims else "lat"
    lon_name = "longitude" if "longitude" in ds.dims else "lon"
    pts = ds.sel({lat_name: xr.DataArray(lats, dims="p"),
                  lon_name: xr.DataArray(lons, dims="p")}, method="nearest")
    names = {"pm25": next(v for v in ds.data_vars if "2p5" in v or "2.5" in v),
             "pm10": next(v for v in ds.data_vars if v.startswith("pm10"))}
    frames = []
    for key, var in names.items():
        da = pts[var]
        if "valid_time" in da.coords:
            vt = da["valid_time"]
        else:
            vt = da["forecast_reference_time"] + da["forecast_period"]
        df = (da.assign_coords(vt=vt).to_dataframe(name=key).reset_index())
        df["ship_day"] = (pd.to_datetime(df["vt"]) + IST).dt.normalize()
        frames.append(df.groupby(["p", "ship_day"])[key].mean() * 1e9)  # kg/m3 -> ug/m3
    return pd.concat(frames, axis=1).reset_index()


def weighted(df, group, weights, cols):
    df = df.merge(weights, on="postal_code", how="inner")
    out = (df[cols].mul(df["w"], axis=0).groupby([df[group], df["ship_day"]]).sum()
           .div(df.groupby([group, "ship_day"])["w"].sum(), axis=0).reset_index())
    return out.rename(columns={group: "postal_code"})


def add_derived(df):
    df = df.sort_values(["postal_code", "ship_day"]).copy()
    df["aqi"] = india_aqi(df["pm25"], df["pm10"])
    df["aqi_roll7"] = df.groupby("postal_code")["aqi"].transform(
        lambda s: s.rolling(7, min_periods=1).mean())
    df["aqi_poor"] = (df["aqi"] > 200).astype("int8")        # CPCB "Poor" or worse
    df["aqi_very_poor"] = (df["aqi"] > 300).astype("int8")   # "Very Poor" or worse
    df["ship_day"] = df["ship_day"].dt.date
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(HERE, "data", "client", "with_price.tsv"))
    ap.add_argument("--postal-table", default=os.path.join(HERE, "data", "external", "india_postal_codes.csv"))
    ap.add_argument("--start", default=None, help="Default: first ship_day minus 30 days")
    ap.add_argument("--end", default=None, help="Default: last ship_day")
    ap.add_argument("--weight-end", required=True,
                    help="Units up to this day weight the overall/region series (<= train end)")
    ap.add_argument("--region-map", default=None, help="region_map.tsv from make_regions.py")
    ap.add_argument("--output", default=os.path.join(HERE, "data", "external", "aqi_india.tsv"))
    ap.add_argument("--overall-output", default=os.path.join(HERE, "data", "external", "aqi_india_overall.tsv"))
    ap.add_argument("--region-output", default=os.path.join(HERE, "data", "external", "aqi_regions.tsv"))
    ap.add_argument("--cache-dir", default=os.path.join(HERE, "forecast_runs", "aqi_cache"))
    args = ap.parse_args()

    d = pd.read_csv(args.input, sep="\t", dtype={"postal_code": str}, parse_dates=["ship_day"])
    d["postal_code"] = d["postal_code"].str.strip()
    start = args.start or str((d.ship_day.min() - pd.Timedelta(days=30)).date())
    end = args.end or str(d.ship_day.max().date())
    pins = sorted(d["postal_code"].unique())
    coords, how = geocode(pins, args.postal_table)
    print(f"Geocoded {len(coords)}/{len(pins)} PINs offline: {pd.Series(how).value_counts().to_dict()}")

    lat = np.array([c[0] for c in coords.values()])
    lon = np.array([c[1] for c in coords.values()])
    area = [float(np.ceil(lat.max()) + 1), float(np.floor(lon.min()) - 1),
            float(np.floor(lat.min()) - 1), float(np.ceil(lon.max()) + 1)]  # N, W, S, E
    print(f"CAMS area (N, W, S, E) {area}, {start}..{end}")
    os.makedirs(args.cache_dir, exist_ok=True)
    files = download(start, end, area, args.cache_dir)

    pin_list = list(coords)
    parts = [to_daily(open_nc(f, args.cache_dir), lat, lon) for f in files]
    daily = pd.concat(parts, ignore_index=True)
    daily = daily[(daily.ship_day >= start) & (daily.ship_day <= end)]
    daily["postal_code"] = daily["p"].map(dict(enumerate(pin_list)))
    daily = daily.drop(columns="p").groupby(["postal_code", "ship_day"], as_index=False).mean()
    print(f"Missing share: {daily[['pm25', 'pm10']].isna().mean().round(4).to_dict()}")

    cols = ["pm25", "pm10"]
    wts = (d[d.ship_day <= args.weight_end].groupby("postal_code")["shipped_units"].sum()
           .rename("w").reset_index())
    overall = weighted(daily.assign(grp="ALL"), "grp", wts, cols)
    add_derived(daily).to_csv(args.output, sep="\t", index=False, float_format="%.2f")
    add_derived(overall).to_csv(args.overall_output, sep="\t", index=False, float_format="%.2f")
    print(f"wrote {args.output} and {args.overall_output}")
    if args.region_map:
        rm = pd.read_csv(args.region_map, sep="\t", dtype=str)
        reg = weighted(daily.merge(rm, on="postal_code"), "region", wts, cols)
        reg = add_derived(reg)
        reg.to_csv(args.region_output, sep="\t", index=False, float_format="%.2f")
        print(f"wrote {args.region_output}")
        print(reg.groupby("postal_code")[["pm25", "aqi", "aqi_poor"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
