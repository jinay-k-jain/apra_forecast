#!/usr/bin/env python3
"""
Forecast shipped units at a selectable daily grain.

Pipeline
--------
1. Load shipment-level data and aggregate at the selected grain.
2. Densify each series from its first observation to the final history date
   (zero-fill no-ship days) so lag/rolling features represent daily history.
3. Engineer lag, rolling-window, calendar, trend, and price features.
4. Train a single GLOBAL LightGBM regressor across all series.
5. Backtest with a time-based holdout and compare against
   Seasonal-Naive (lag-7) and Croston/TSB baselines.
6. Refit on all data and produce a forward forecast for HORIZON days.

Why this model
--------------
EDA showed 217 heterogeneous series (smooth -> lumpy), strong lag-1/lag-7
autocorrelation, weekly + annual seasonality, and ~25%/yr upward trend.
A single global gradient-boosted model shares strength across series,
handles intermittency via zero-valued targets, and captures trend +
seasonality through engineered features. See README docstring for rationale.

Usage
-----
    python forecast.py --grain sku --outdir forecast_runs/sku
    python forecast.py --grain sku-zip --outdir forecast_runs/sku_zip
    python forecast.py --grain sku-zip-site --outdir forecast_runs/sku_zip_site
    python forecast.py --grain overall --outdir forecast_runs/overall
"""

from __future__ import annotations

import argparse
import json
import os
import re
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

import lightgbm as lgb

from mem_utils import reduce_mem_usage

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
KEY = ["ASIN", "postal_code"]
OVERALL_KEY = "__overall"
TARGET = "shipment_units"
DATE = "ship_day"
PRODUCT_ID_OUTPUT_NAME = "ASIN"


HERE = os.path.dirname(os.path.abspath(__file__))
# Set by --train-min-stock: SKU x site x day rows left out of training (stockout days).
STOCKOUT_IDX: pd.MultiIndex | None = None
FEATURE_CACHE_DIR = os.path.join(HERE, "forecast_runs", "feature_cache")
# Arguments that only affect what is done with the features, not the features themselves.
_CACHE_IGNORE_ARGS = {"outdir", "backtest_out", "refresh_days", "best_iter", "explain",
                      "no_feature_cache", "feature_cache_dir",
                      "train_min_stock", "train_stock_file"}


def feature_cache_path(args) -> str:
    """Cache file for the feature frame, keyed on everything that can change it.

    The key covers every other CLI argument, the size and mtime of every input file an
    argument points to, and the source of forecast.py and mem_utils.py. Changing the data,
    a flag or the feature code therefore builds a new cache entry automatically.
    """
    import hashlib
    h = hashlib.sha256()
    for name in sorted(vars(args)):
        if name in _CACHE_IGNORE_ARGS:
            continue
        value = getattr(args, name)
        h.update(f"{name}={value!r};".encode())
        for v in (value if isinstance(value, (list, tuple)) else [value]):
            if isinstance(v, str) and os.path.isfile(v):
                st = os.stat(v)
                h.update(f"{os.path.abspath(v)}:{st.st_size}:{st.st_mtime_ns};".encode())
    for src in ("forecast.py", "mem_utils.py"):
        with open(os.path.join(HERE, src), "rb") as fh:
            h.update(fh.read())
    return os.path.join(args.feature_cache_dir, f"features_{h.hexdigest()[:16]}.pkl")


def output_key_columns() -> list[str]:
    return [column for column in KEY if column != OVERALL_KEY]


def display_column_name(column: str) -> str:
    return PRODUCT_ID_OUTPUT_NAME if column == "ASIN" else column


def rename_output_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.rename(columns={
        column: display_column_name(column)
        for column in output_key_columns()
        if display_column_name(column) != column
    })


LAGS = [1, 2, 3, 7, 14, 21, 28]
# Yearly-seasonality lags: same day / same weekday window one year back.
# These point at prior-year ACTUALS, so they anchor annual seasonality and
# the YoY growth trend that short lags + dayofyear cannot reconstruct well.
YEAR_LAGS = [364, 365, 371]
ROLL_WINDOWS = [7, 14, 28]
# --far-lags (opt-in, from the M5 LightGBM setup): lags 29-34 and rolling means whose
# window ends 28/35/42 days back (rmean_<shift>_<window>). They anchor the recursive
# forecast to older actuals once the short lags are built from the model's own output.
FAR_LAGS = [29, 30, 31, 32, 33, 34]
FAR_ROLLS = [(28, 7), (28, 28), (35, 7), (35, 28), (42, 7), (42, 28)]
USE_FAR = False
DEFAULT_HORIZON = 28          # days to forecast forward
DEFAULT_BACKTEST_DAYS = 28    # length of the holdout window

# Holiday / calendar features derived from the India holiday TSV.
HOLIDAY_COLS = ["is_holiday", "is_holiday_eve", "is_holiday_next",
                "days_to_holiday", "days_from_holiday"]
# Seasonal window flags from the original (Japan) pipeline, kept for the baseline
# kept from the reference run rec_r28c (--season-flags). Golden Week and Obon do not
# exist in India and are fixed at 0, as in that run; the New Year window is real.
SEASON_COLS = ["is_golden_week", "is_obon", "is_year_end_new_year"]
USE_SEASON = False
FORCE_YEARLY = False   # --force-yearly: keep yearly features on short histories

# Payday / long-weekend features (opt-in: --paydays, --long-weekends).
PAYDAY_COLS = ["is_payday", "workdays_since_payday", "days_to_month_end"]
LONG_WEEKEND_COLS = ["off_run_len", "is_long_weekend", "is_bridge_day",
                     "long_weekend_eve", "long_weekend_next"]
USE_PAYDAY = False
USE_LONG_WEEKEND = False

# Growth features (opt-in, each separately: --momentum, --pin-growth,
# --recency-halflife).
MOMENTUM_COLS = ["ratio_7_28", "ratio_14_28", "ratio_28_56"]
PIN_GROWTH_COLS = ["pins_active_28", "pins_new_28", "pins_new_share_28", "pins_growth"]
PIN_LAG = 28          # PIN features only use sales at least this many days old
USE_MOMENTUM = False
PIN_DAILY: pd.DataFrame | None = None   # date-indexed PIN_GROWTH_COLS, built in main()
RECENCY_HALFLIFE: float | None = None

# Stock features (opt-in: --stock stock_total_daily.tsv from build_inventory.py).
# Each day's row holds the value at the END OF THE PREVIOUS DAY. During a forecast
# block they are exogenous and carried forward from the last known day (like price
# without --known-prices), or with --stock-future zero the out-of-stock share is set
# to 0, i.e. the model forecasts demand as if everything were in stock.
STOCK_FEATURES = ["oos_demand_share", "stock_cover_days"]
STOCK_COLS: list[str] = []
STOCK_FUTURE = "hold"

# Per-series receipt / stock features (opt-in: --receipts-feat receipts.tsv, grain
# sku-zip with postal_code = site). Raw columns: rec (units received that day),
# rec_cum (cumulative received), ship_cum (cumulative shipped). ship_cum is rebuilt
# from the model's own predictions during a forecast block. REC_MODE "known" feeds
# test-period receipts as a known calendar (needs planned inbound / POs in
# production); "past" assumes no receipts after the origin.
REC_RAW = ["rec", "rec_cum"]
REC_FEATS = ["rec_today", "rec_7", "rec_28", "rec_cum", "days_since_rec", "stock_proxy"]
USE_REC = False
REC_MODE = "known"
# Stock on hand at the start of the day, per series (opt-in: --inventory, grain sku-zip
# with postal_code = site). The raw column inv_end is end-of-day stock; during a forecast
# block it is depleted by the model's own predictions, with no inbound assumed.
USE_INV = False
# --inventory flow / forward: stock also rises with deliveries (the rec column). inv_end
# then holds the unfloored balance, and the features see it floored at 0. Adds:
INV_FLOW = False
INV_FLOW_FEATS = ["is_stockout", "days_of_supply", "instock_rate_28",
                  "last_rec_qty", "rec_90", "days_since_first_rec"]
REC_SHIP_ACTUAL = False   # --stock-proxy-actual: LEAKY test-only diagnostic
# Product clusters (opt-in: --clusters, from build_clusters.py). Static labels per
# series plus cluster-level demand features (average units per series per day over
# the cluster, and the cluster's share of series-days with a sale), from the
# previous days only.
CLUSTER_COLS = ["cluster", "form", "demand_class"]
CLUSTER_FEATS = ["grp_mean_7", "grp_mean_28", "grp_active_28"]
USE_CLUSTERS = False
# --lag-prices: price/discount features use only the last sale price known at the end of
# the previous day (empty before a series' first sale), so they do not leak the target.
LAG_PRICE = False
LAG_PRICE_NAMES = {"avg_our_price": "last_our_price", "avg_discount_amt": "last_discount_amt"}
DENSIFY_ALL = False   # --densify-all: every series zero-filled from the first data day
MIN_ROUNDS = 0        # --min-rounds: retrain with at least this many rounds

# Peak-anticipation feature names. Created in add_features when their inputs
# are present; feature_columns includes only those actually built. These target
# the high-demand contexts the model was found to under-forecast.
PEAK_COLS = ["burstiness", "discount_frac", "discount_vs_tr28", "deep_promo",
             "promo_x_weekend", "promo_x_holiday_eve", "promo_x_hot",
             "hot_x_weekend"]


# --------------------------------------------------------------------------- #
# 1. Load & aggregate
# --------------------------------------------------------------------------- #
def load_ad_spend_calendar(path: str) -> pd.DataFrame:
    """Parses a --ad-spend TSV (ASIN/asin, postal_code, ship_day, ad_spend_yen)
    — same column-normalization as the --future-prices loader in main(), kept
    as its own function since this file is read twice (once to merge into the
    historical training frame as a real feature, once as part of the forward
    price_calendar for the recursive forecast)."""
    adx = pd.read_csv(path, sep="\t", dtype={
        "asin": "string", "postal_code": "string", "ASIN": "string",
        "site_code": "string", "Site_Code": "string",
    })
    adx.columns = [c.strip() for c in adx.columns]
    if "asin" in adx.columns and "ASIN" not in adx.columns:
        adx = adx.rename(columns={"asin": "ASIN"})
    if "site_code" in adx.columns and "Site_Code" not in adx.columns:
        adx = adx.rename(columns={"site_code": "Site_Code"})
    adx[DATE] = pd.to_datetime(adx["ship_day"], errors="coerce").dt.normalize()
    entity_keys = output_key_columns()
    missing_keys = [column for column in entity_keys if column not in adx.columns]
    if missing_keys:
        raise ValueError(f"--ad-spend input is missing grain columns: {missing_keys}")
    for c in entity_keys:
        adx[c] = adx[c].astype("string").str.strip()
    if OVERALL_KEY in KEY:
        adx[OVERALL_KEY] = "overall"
    adx["ad_spend_yen"] = pd.to_numeric(adx["ad_spend_yen"], errors="coerce")
    adx = adx.dropna(subset=[DATE] + KEY + ["ad_spend_yen"])
    return adx.groupby(KEY + [DATE], as_index=False)["ad_spend_yen"].sum()


def parse_ship_days(raw: pd.Series, source: str) -> pd.Series:
    """Parse ship_day strictly as ISO YYYY-MM-DD.

    Fails loudly instead of silently dropping rows: the client's source Excel
    once had DD-MM-YYYY text partly auto-converted by Excel into swapped
    month/day dates, so any non-ISO value means the TSV export went wrong."""
    text = raw.astype("string").str.strip()
    parsed = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    bad = parsed.isna()
    if bad.any():
        examples = text[bad].drop_duplicates().head(5).tolist()
        raise ValueError(f"{source}: {int(bad.sum()):,} ship_day value(s) are not "
                         f"YYYY-MM-DD, e.g. {examples}. Re-export the data with ISO dates.")
    return parsed.dt.normalize()


def load_and_aggregate(input_path: str, use_price: bool) -> pd.DataFrame:
    """Read shipment-level TSV and aggregate to the configured grain and day.

    If the file is already aggregated (has shipment_units), it is used as-is.
    """
    df = pd.read_csv(input_path, sep="\t", dtype={
        "asin": "string", "postal_code": "string", "ASIN": "string",
        "site_code": "string", "Site_Code": "string",
    })
    df.columns = [c.strip() for c in df.columns]

    # Keep ASIN as the internal key while preserving the source label in outputs.
    global PRODUCT_ID_OUTPUT_NAME
    product_alias = next(
        (alias for alias in ("asin", "SKU", "sku")
         if alias in df.columns and "ASIN" not in df.columns),
        None,
    )
    PRODUCT_ID_OUTPUT_NAME = (
        "SKU" if product_alias in ("SKU", "sku") else "ASIN"
    )
    if product_alias is not None:
        df = df.rename(columns={product_alias: "ASIN"})
    if "site_code" in df.columns and "Site_Code" not in df.columns:
        df = df.rename(columns={"site_code": "Site_Code"})
    if OVERALL_KEY in KEY:
        df[OVERALL_KEY] = "overall"
    missing_keys = [column for column in output_key_columns() if column not in df.columns]
    if missing_keys:
        raise ValueError(f"Input is missing columns required for this grain: {missing_keys}")
    unit_col = "shipped_units" if "shipped_units" in df.columns else TARGET
    df = df.rename(columns={unit_col: TARGET})

    df[DATE] = parse_ship_days(df[DATE], input_path)
    for c in KEY:
        df[c] = df[c].astype("string").str.strip()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")

    df = df.dropna(subset=[DATE] + KEY + [TARGET])
    for c in KEY:
        df = df[df[c] != ""]
    df = df[df[TARGET] > 0]

    agg_map = {TARGET: "sum"}
    # Carry price/discount as demand drivers if present and requested.
    price_cols = []
    if use_price:
        for c in ["avg_our_price", "avg_discount_amt"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
                agg_map[c] = "mean"
                price_cols.append(c)

    agg = df.groupby(KEY + [DATE], as_index=False).agg(agg_map)
    agg.attrs["price_cols"] = price_cols
    print(f"[load] aggregated to {len(agg):,} rows | price features: {price_cols or 'none'}")
    return agg


# --------------------------------------------------------------------------- #
# 2. Densify each series onto a daily calendar
# --------------------------------------------------------------------------- #
def densify(agg: pd.DataFrame, end_date: pd.Timestamp | None = None) -> pd.DataFrame:
    """Zero-fill no-shipment days from each series' first observation onward."""
    price_cols = agg.attrs.get("price_cols", [])
    start, end = agg[DATE].min(), agg[DATE].max()
    if end_date is not None:
        end = max(end, pd.Timestamp(end_date).normalize())

    frames = []
    for key_vals, g in agg.groupby(KEY, sort=False):
        if not isinstance(key_vals, tuple):
            key_vals = (key_vals,)
        series_idx = pd.date_range(start if DENSIFY_ALL else g[DATE].min(), end, freq="D",
                                   name=DATE)
        g = g.set_index(DATE).reindex(series_idx)
        g[TARGET] = g[TARGET].fillna(0.0)
        for col, val in zip(KEY, key_vals):
            g[col] = val
        if price_cols:
            # Price persists on no-ship days; forward/back fill then default.
            # (bfill looks ahead: it gives days before the first sale a later price.)
            g[price_cols] = g[price_cols].ffill() if LAG_PRICE else g[price_cols].ffill().bfill()
        frames.append(g.reset_index())

    dense = pd.concat(frames, ignore_index=True)
    dense.attrs["price_cols"] = price_cols
    dense.attrs["origin"] = start
    print(f"[densify] {dense[KEY].drop_duplicates().shape[0]} series x "
          f"{len(dense):,} series-days")
    return dense


# --------------------------------------------------------------------------- #
# 3. Feature engineering
# --------------------------------------------------------------------------- #
def _holiday_slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def load_holiday_calendar(path: str) -> pd.DataFrame:
    """Load and validate event rows from a forecast-compatible holiday TSV."""
    calendar = pd.read_csv(path, sep="\t", dtype="string")
    calendar.columns = [column.strip() for column in calendar.columns]
    required = {DATE, "holiday_name", "holiday_type"}
    missing = required - set(calendar.columns)
    if missing:
        raise ValueError(f"Holiday TSV is missing required columns: {sorted(missing)}")

    calendar[DATE] = pd.to_datetime(
        calendar[DATE].str.strip(), format="%Y-%m-%d", errors="coerce"
    ).dt.normalize()
    for column in ("holiday_name", "holiday_type"):
        calendar[column] = calendar[column].str.strip()
    invalid = calendar[[DATE, "holiday_name", "holiday_type"]].isna().any(axis=1)
    invalid |= calendar["holiday_name"].eq("") | calendar["holiday_type"].eq("")
    if invalid.any():
        rows = (calendar.index[invalid] + 2).tolist()
        raise ValueError(f"Holiday TSV has invalid event data on rows: {rows[:10]}")

    calendar = calendar[[DATE, "holiday_name", "holiday_type"]].drop_duplicates()
    for column in ("holiday_name", "holiday_type"):
        slugs = calendar[column].drop_duplicates().map(_holiday_slug)
        if slugs.duplicated().any():
            raise ValueError(f"Holiday {column} values map to duplicate feature names")
    if calendar.empty:
        raise ValueError(f"Holiday TSV contains no events: {path}")
    return calendar.sort_values([DATE, "holiday_name"]).reset_index(drop=True)


def _build_holiday_features(
    dates: pd.Series | pd.DatetimeIndex,
    holiday_calendar: pd.DataFrame,
) -> pd.DataFrame:
    """Encode holiday dates, event names/types, adjacent days, and distances."""
    uniq = pd.DatetimeIndex(sorted(pd.unique(dates)))
    out = pd.DataFrame({DATE: uniq})
    ordinals = holiday_calendar[DATE].map(lambda value: value.toordinal())
    hol_set = set(ordinals)
    hol_ord = np.array(sorted(hol_set), dtype="int64")
    holiday_names = {
        _holiday_slug(name): set(
            holiday_calendar.loc[holiday_calendar["holiday_name"] == name, DATE]
            .map(lambda value: value.toordinal())
        )
        for name in holiday_calendar["holiday_name"].drop_duplicates()
    }
    holiday_types = {
        _holiday_slug(kind): set(
            holiday_calendar.loc[holiday_calendar["holiday_type"] == kind, DATE]
            .map(lambda value: value.toordinal())
        )
        for kind in holiday_calendar["holiday_type"].drop_duplicates()
    }

    def _days_to(o):  # next holiday on/after o
        i = np.searchsorted(hol_ord, o, side="left")
        return int(hol_ord[i] - o) if i < len(hol_ord) else 99

    def _days_from(o):  # last holiday on/before o
        i = np.searchsorted(hol_ord, o, side="right") - 1
        return int(o - hol_ord[i]) if i >= 0 else 99

    recs = []
    for d in uniq:
        o = d.toordinal()
        record = {
            "is_holiday": int(o in hol_set),
            "is_holiday_eve": int((o + 1) in hol_set),
            "is_holiday_next": int((o - 1) in hol_set),
            "days_to_holiday": min(_days_to(o), 99),
            "days_from_holiday": min(_days_from(o), 99),
        }
        record.update({
            f"is_holiday_name_{slug}": int(o in event_dates)
            for slug, event_dates in holiday_names.items()
        })
        record.update({
            f"is_holiday_type_{slug}": int(o in type_dates)
            for slug, type_dates in holiday_types.items()
        })
        recs.append(record)
    feat = pd.DataFrame(recs)
    return pd.concat([out, feat], axis=1)


def _build_workday_features(
    dates: pd.Series | pd.DatetimeIndex,
    holiday_calendar: pd.DataFrame | None,
) -> pd.DataFrame:
    """Payday and long-weekend features, derived from dates alone.

    Days off = Saturday, Sunday and every date in the holiday calendar; every
    other day is a working day. All features are known in advance, so they are
    valid for the recursive forecast.
      payday: salaries land on the last working day of the month (moved back
              past weekends/holidays when month-end is a day off).
      long weekend: a run of >= 3 consecutive days off; a bridge day is a single
              working day with days off on both sides.
    """
    uniq = pd.DatetimeIndex(sorted(pd.unique(dates)))
    # Pad so runs, month-ends and paydays near the edges are computed correctly.
    span = pd.date_range(uniq.min() - pd.Timedelta(days=45),
                         uniq.max() + pd.Timedelta(days=45), freq="D")
    holidays = set() if holiday_calendar is None else set(holiday_calendar[DATE])
    off = pd.Series(
        [(d.dayofweek >= 5) or (d in holidays) for d in span], index=span)

    # Length of the run of consecutive days off containing each day (0 = workday).
    run_id = (off != off.shift()).cumsum()
    run_len = off.groupby(run_id).transform("size").where(off, 0)
    is_long = run_len >= 3
    is_bridge = (~off) & off.shift(1, fill_value=False) & off.shift(-1, fill_value=False)
    # Working day immediately before / after a long weekend.
    lw_eve = (~off) & is_long.shift(-1, fill_value=False)
    lw_next = (~off) & is_long.shift(1, fill_value=False)

    work = span[~off.to_numpy()]
    paydays = set(pd.Series(work).groupby(work.to_period("M")).max())
    is_payday = pd.Series([d in paydays for d in span], index=span)
    # Working days elapsed since the most recent payday (0 on payday).
    workday_count = (~off).cumsum()
    last_payday_count = workday_count.where(is_payday).ffill()
    wd_since = (workday_count - last_payday_count).clip(upper=31)

    out = pd.DataFrame({
        DATE: span,
        "is_payday": is_payday.astype("int8").to_numpy(),
        "workdays_since_payday": wd_since.to_numpy(),
        "days_to_month_end": (span.days_in_month - span.day).to_numpy(),
        "off_run_len": run_len.to_numpy(),
        "is_long_weekend": is_long.astype("int8").to_numpy(),
        "is_bridge_day": is_bridge.astype("int8").to_numpy(),
        "long_weekend_eve": lw_eve.astype("int8").to_numpy(),
        "long_weekend_next": lw_next.astype("int8").to_numpy(),
    })
    return out[out[DATE].isin(uniq)].reset_index(drop=True)


def build_pin_growth(input_path: str, as_of: pd.Timestamp | None) -> pd.DataFrame:
    """Daily PIN-reach features from the raw sales file, lagged by PIN_LAG days.

    For day t, using only sales in [t-PIN_LAG-27, t-PIN_LAG]:
      pins_active_28    distinct PINs with a sale in that 28-day window
      pins_new_28       PINs whose first-ever sale falls in that window
      pins_new_share_28 pins_new_28 / pins_active_28
      pins_growth       pins_active_28 / the same count 28 days earlier
    The lag makes them known for every day of a forecast block of <= PIN_LAG days.
    """
    raw = pd.read_csv(input_path, sep="\t", dtype={"postal_code": "string"})
    raw.columns = [c.strip() for c in raw.columns]
    unit_col = "shipped_units" if "shipped_units" in raw.columns else TARGET
    raw[DATE] = parse_ship_days(raw[DATE], input_path)
    raw["postal_code"] = raw["postal_code"].str.strip()
    raw = raw[pd.to_numeric(raw[unit_col], errors="coerce") > 0].dropna(subset=[DATE, "postal_code"])
    if as_of is not None:
        raw = raw[raw[DATE] <= as_of]
    days = pd.date_range(raw[DATE].min(), raw[DATE].max() + pd.Timedelta(days=PIN_LAG + 60), freq="D")
    # Day x PIN activity matrix (small: ~1 year x ~1.2k PINs).
    act = (raw.groupby([DATE, "postal_code"]).size().unstack(fill_value=0) > 0).reindex(days, fill_value=False)
    first = raw.groupby("postal_code")[DATE].min()
    new_per_day = first.value_counts().reindex(days, fill_value=0)
    active_28 = act.astype("int8").rolling(28, min_periods=1).max().sum(axis=1)
    new_28 = new_per_day.rolling(28, min_periods=1).sum()
    out = pd.DataFrame({
        "pins_active_28": active_28,
        "pins_new_28": new_28,
        "pins_new_share_28": new_28 / active_28.clip(lower=1),
        "pins_growth": (active_28 + 1) / (active_28.shift(28) + 1),
    }).shift(PIN_LAG)
    out.index.name = DATE
    return out.reset_index()


def _group_roll(values: pd.Series, gid: np.ndarray, shift: int, window: int,
                how: str, min_periods: int = 1) -> pd.Series:
    """Per-series values.shift(shift).rolling(window).<how>(), vectorised.

    Equivalent to groupby(KEY).transform(lambda v: v.shift(s).rolling(w).how())
    but uses pandas' cythonised groupby-shift / groupby-rolling instead of a
    Python call per series (~50x faster on ~19k series; this runs once per
    forecast day inside the recursive roller)."""
    shifted = values.groupby(gid, sort=False).shift(shift)
    rolled = getattr(shifted.groupby(gid, sort=False)
                     .rolling(window, min_periods=min_periods), how)()
    return rolled.reset_index(level=0, drop=True).sort_index()


def add_features(
    dense: pd.DataFrame,
    holiday_calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    price_cols = dense.attrs.get("price_cols", [])
    # Fixed trend origin so features computed on a small recursive buffer
    # match those computed on the full training frame.
    origin = dense.attrs.get("origin", dense[DATE].min())
    df = dense.sort_values(KEY + [DATE]).reset_index(drop=True)
    grp = df.groupby(KEY, sort=False)[TARGET]
    gid = df.groupby(KEY, sort=False).ngroup().to_numpy()
    y = df[TARGET]

    # Lag features (short-horizon autocorrelation + weekly cycle).
    for lag in LAGS:
        df[f"lag_{lag}"] = grp.shift(lag)
    if USE_FAR:
        for lag in FAR_LAGS:
            df[f"lag_{lag}"] = grp.shift(lag)
        for s, w in FAR_ROLLS:
            df[f"rmean_{s}_{w}"] = _group_roll(y, gid, s, w, "mean")

    # Yearly-seasonality lags: same day/week one year back (prior-year actuals).
    if USE_YEARLY:
        for lag in YEAR_LAGS:
            df[f"lag_{lag}"] = grp.shift(lag)
        # Same-week-last-year level: mean of the 7 days ending ~1 year ago.
        df["ly_week_mean"] = _group_roll(y, gid, 365, 7, "mean")

    # Rolling stats computed on lagged values (shift(1) avoids leakage).
    for w in ROLL_WINDOWS:
        df[f"roll_mean_{w}"] = _group_roll(y, gid, 1, w, "mean")
        df[f"roll_std_{w}"] = _group_roll(y, gid, 1, w, "std")
        df[f"roll_max_{w}"] = _group_roll(y, gid, 1, w, "max")
        # Demand frequency: share of active days in the window (intermittency).
        active = y.gt(0).astype("float64").where(y.notna())
        df[f"active_rate_{w}"] = _group_roll(active, gid, 1, w, "mean")

    # YoY growth ratio: trailing-28d level now vs ~1 year ago (carries trend).
    if USE_YEARLY:
        ly_level = _group_roll(y, gid, 365, 28, "mean", min_periods=7)
        df["yoy_ratio"] = (df["roll_mean_28"] + 1.0) / (ly_level + 1.0)

    # Calendar / seasonality features
    d = df[DATE].dt
    df["dow"] = d.dayofweek
    df["is_weekend"] = (d.dayofweek >= 5).astype("int8")
    df["day"] = d.day
    df["month"] = d.month
    df["weekofyear"] = d.isocalendar().week.astype("int32")
    df["dayofyear"] = d.dayofyear
    # Trend index (days since global start) captures YoY growth.
    df["time_idx"] = (df[DATE] - origin).dt.days

    # Remove stale holiday columns before rebuilding on recursive buffers.
    holiday_prefixes = ("is_holiday_name_", "is_holiday_type_")
    stale_holiday_cols = [
        column for column in df.columns
        if column in HOLIDAY_COLS or column.startswith(holiday_prefixes)
    ]
    df = df.drop(columns=stale_holiday_cols)
    holiday_cols = []
    if USE_HOLIDAYS:
        if holiday_calendar is None:
            raise ValueError("A holiday calendar is required unless --no-holidays is set")
        hol = _build_holiday_features(df[DATE], holiday_calendar)
        if not HOLIDAY_DETAIL:
            hol = hol[[DATE] + HOLIDAY_COLS]
        holiday_cols = [column for column in hol.columns if column != DATE]
        df = df.merge(hol, on=DATE, how="left")

    df = df.drop(columns=[c for c in SEASON_COLS if c in df.columns])
    if USE_SEASON:
        df["is_golden_week"] = 0
        df["is_obon"] = 0
        dd = df[DATE].dt
        df["is_year_end_new_year"] = (((dd.month == 12) & (dd.day >= 28))
                                      | ((dd.month == 1) & (dd.day <= 5))).astype("int8")

    # Growth features (opt-in). Drop stale copies first.
    df = df.drop(columns=[c for c in MOMENTUM_COLS + PIN_GROWTH_COLS if c in df.columns])
    if USE_MOMENTUM:
        # Scale-free momentum: recent level vs longer level (>1 = accelerating).
        roll_56 = _group_roll(y, gid, 1, 56, "mean")
        df["ratio_7_28"] = (df["roll_mean_7"] + 1.0) / (df["roll_mean_28"] + 1.0)
        df["ratio_14_28"] = (df["roll_mean_14"] + 1.0) / (df["roll_mean_28"] + 1.0)
        df["ratio_28_56"] = (df["roll_mean_28"] + 1.0) / (roll_56 + 1.0)
    if PIN_DAILY is not None:
        df = df.merge(PIN_DAILY, on=DATE, how="left")

    # Payday / long-weekend features (opt-in). Drop stale copies first.
    df = df.drop(columns=[c for c in PAYDAY_COLS + LONG_WEEKEND_COLS if c in df.columns])
    if USE_PAYDAY or USE_LONG_WEEKEND:
        wd = _build_workday_features(df[DATE], holiday_calendar)
        keep = (PAYDAY_COLS if USE_PAYDAY else []) + (LONG_WEEKEND_COLS if USE_LONG_WEEKEND else [])
        df = df.merge(wd[[DATE] + keep], on=DATE, how="left")

    # --- Peak-anticipation features --------------------------------------- #
    # Target the high-demand days the model under-forecasts. Drop any stale
    # copies first so re-running on a feature frame stays clean.
    df = df.drop(columns=[c for c in PEAK_COLS if c in df.columns])
    # Demand burstiness: recent 7-day peak relative to 28-day level.
    df["burstiness"] = (df["roll_max_7"] + 1.0) / (df["roll_mean_28"] + 1.0)
    if {"avg_discount_amt", "avg_our_price"}.issubset(df.columns):
        if LAG_PRICE:
            for raw_col, lag_col in LAG_PRICE_NAMES.items():
                df[lag_col] = df[raw_col].astype(float).groupby(gid).shift(1)
        disc = df["last_discount_amt" if LAG_PRICE else "avg_discount_amt"].fillna(0.0)
        price = df["last_our_price" if LAG_PRICE else "avg_our_price"].astype(float)
        # Promo depth: discount as a fraction of list (price + discount).
        df["discount_frac"] = disc / (price.abs() + disc.abs() + 1e-6)
        # Promo intensity: today's discount vs the series' trailing-28d discount.
        tr_disc = _group_roll(df["avg_discount_amt"], gid, 1, 28, "mean")
        df["discount_vs_tr28"] = (disc + 1.0) / (tr_disc.fillna(0.0) + 1.0)
        df["deep_promo"] = (df["discount_frac"] >= 0.15).astype("int8")
        # Interactions: promos amplify demand on weekends / holiday-eves / heat.
        df["promo_x_weekend"] = df["discount_frac"] * df["is_weekend"]
        if USE_HOLIDAYS:
            df["promo_x_holiday_eve"] = df["discount_frac"] * df["is_holiday_eve"]
        if "is_hot" in df.columns:
            df["promo_x_hot"] = df["discount_frac"] * df["is_hot"].fillna(0.0)
    if "is_hot" in df.columns:
        df["hot_x_weekend"] = df["is_hot"].fillna(0.0) * df["is_weekend"]

    df = df.drop(columns=[c for c in CLUSTER_FEATS if c in df.columns])
    if USE_CLUSTERS:
        g = (df.assign(_sold=df[TARGET].gt(0).astype("float64").where(df[TARGET].notna()))
             .groupby(["cluster", DATE], observed=True)
             .agg(_u=(TARGET, "sum"), _n=(TARGET, "size"), _a=("_sold", "mean"))
             .reset_index().sort_values(["cluster", DATE]))
        g["_m"] = g["_u"] / g["_n"]
        cid = g.groupby("cluster", observed=True).ngroup().to_numpy()
        g["grp_mean_7"] = _group_roll(g["_m"], cid, 1, 7, "mean").to_numpy()
        g["grp_mean_28"] = _group_roll(g["_m"], cid, 1, 28, "mean").to_numpy()
        g["grp_active_28"] = _group_roll(g["_a"], cid, 1, 28, "mean").to_numpy()
        df = df.merge(g[["cluster", DATE] + CLUSTER_FEATS], on=["cluster", DATE], how="left")
        for c in CLUSTER_COLS:
            df[c] = df[c].astype("category")

    if USE_REC:
        rec = df["rec"].fillna(0.0)
        df["rec_today"] = rec
        df["rec_7"] = _group_roll(rec, gid, 0, 7, "sum", min_periods=1)
        df["rec_28"] = _group_roll(rec, gid, 0, 28, "sum", min_periods=1)
        # Days since the last receipt, capped at 60 (the recursive buffer is ~61 days).
        last = df[DATE].where(rec > 0).groupby(gid).ffill()
        df["days_since_rec"] = (df[DATE] - last).dt.days.clip(upper=60).fillna(60)
        # Stock proxy: cumulative received - cumulative shipped, end of previous day.
        net = df["rec_cum"] - df["ship_cum"]
        df["stock_proxy"] = net.groupby(gid).shift(1)

    if USE_INV:
        df["inv_start_raw"] = df["inv_end"].groupby(gid).shift(1)
        df["inventory_units"] = (df["inv_start_raw"].clip(lower=0) if INV_FLOW
                                 else df["inv_start_raw"])
    if USE_INV and INV_FLOW:
        # All known at the start of the day, except deliveries, which follow --receipts-mode.
        inv, rec = df["inventory_units"], df["rec"].fillna(0.0)
        df["is_stockout"] = (inv <= 0).astype("float64").where(inv.notna())
        rate = df["roll_mean_28"].fillna(0.0)
        cover = (inv / rate.where(rate > 0)).clip(upper=365)
        df["days_of_supply"] = cover.fillna(365.0).where(inv > 0, 0.0).where(inv.notna())
        df["instock_rate_28"] = _group_roll((inv > 0).astype("float64").where(inv.notna()),
                                            gid, 0, 28, "mean")
        df["last_rec_qty"] = rec.where(rec > 0).groupby(gid).ffill().fillna(0.0)
        df["rec_90"] = _group_roll(rec, gid, 0, 90, "sum")
        # Days since the first delivery, capped at 120; -1 before any delivery.
        first = df[DATE].where(rec > 0).groupby(gid).transform("min")
        age = (df[DATE] - first).dt.days
        df["days_since_first_rec"] = age.where(age >= 0).clip(upper=120).fillna(-1)

    # Categorical keys for the global model.
    for c in KEY:
        df[c] = df[c].astype("category")

    if NORMALIZE:
        df["scale"] = df["roll_mean_28"].fillna(0.0) + SCALE_EPS
        level_cols = [c for c in df.columns
                      if c.startswith(LEVEL_PREFIXES) and not c.startswith("n_")]
        norm = df[level_cols].div(df["scale"], axis=0)
        norm.columns = [f"n_{c}" for c in level_cols]
        df = pd.concat([df.drop(columns=[c for c in norm.columns if c in df.columns]),
                        norm], axis=1)

    df.attrs["price_cols"] = price_cols
    df.attrs["origin"] = origin
    df.attrs["holiday_cols"] = holiday_cols
    return df


def asof_inventory_end(dense: pd.DataFrame, cutoff) -> pd.Series:
    """End-of-day stock per series without using any data after `cutoff` for rows up to it.

    Same method as inventory.tsv (count back from one known stock level, adding back units
    sold, ignoring inbound), but starting from the stock the records show at the cutoff
    (received - shipped, floored at 0) instead of the 26 Nov 2026 snapshot. Rows after the
    cutoff hold received - shipped up to that day; a forecast block only reads the value
    of the day before it starts. Needs rec_cum / ship_cum (--receipts-feat).
    """
    cutoff = pd.Timestamp(cutoff).normalize()
    on_hand = (dense["rec_cum"] - dense["ship_cum"]).clip(lower=0)
    keys = [dense[c].astype("string") for c in KEY]
    at = dense[DATE] == cutoff
    stock_at = on_hand.where(at).groupby(keys).transform("max").fillna(0.0)
    shipped_at = dense["ship_cum"].where(at).groupby(keys).transform("max").fillna(0.0)
    back = stock_at + shipped_at - dense["ship_cum"]
    return back.where(dense[DATE] <= cutoff, on_hand)


def predict_units(model, frame: pd.DataFrame, feats, best_iter) -> np.ndarray:
    """Model prediction converted to units (undoes --normalize-target)."""
    pred = np.clip(model.predict(frame[feats], num_iteration=best_iter), 0, None)
    if NORMALIZE:
        pred = pred * frame["scale"].to_numpy()
    return pred


def feature_columns(df: pd.DataFrame) -> list[str]:
    price_cols = df.attrs.get("price_cols", [])
    weather_cols = df.attrs.get("weather_cols", [])
    feats = (
        [f"lag_{l}" for l in LAGS]
        + ([f"lag_{l}" for l in FAR_LAGS] + [f"rmean_{s}_{w}" for s, w in FAR_ROLLS]
           if USE_FAR else [])
        + ([f"lag_{l}" for l in YEAR_LAGS] + ["ly_week_mean", "yoy_ratio"]
           if USE_YEARLY else [])
        + [f"roll_mean_{w}" for w in ROLL_WINDOWS]
        + [f"roll_std_{w}" for w in ROLL_WINDOWS]
        + [f"roll_max_{w}" for w in ROLL_WINDOWS]
        + [f"active_rate_{w}" for w in ROLL_WINDOWS]
        + ["dow", "is_weekend", "day"]
        + (["month", "weekofyear", "dayofyear"] if USE_YEARLY else [])
        + ["time_idx"]
        + (df.attrs.get("holiday_cols", []) if USE_HOLIDAYS else [])
        + (SEASON_COLS if USE_SEASON else [])
        + (PAYDAY_COLS if USE_PAYDAY else [])
        + (LONG_WEEKEND_COLS if USE_LONG_WEEKEND else [])
        + (MOMENTUM_COLS if USE_MOMENTUM else [])
        + (PIN_GROWTH_COLS if PIN_DAILY is not None else [])
        + [c for c in PEAK_COLS
           if c in df.columns and (USE_HOLIDAYS or c != "promo_x_holiday_eve")]
        + output_key_columns()
        + ([LAG_PRICE_NAMES.get(c, c) for c in price_cols] if LAG_PRICE else price_cols)
        + weather_cols
        + STOCK_COLS
        + (REC_FEATS if USE_REC else [])
        + (["inventory_units"] if USE_INV else [])
        + (INV_FLOW_FEATS if USE_INV and INV_FLOW else [])
        + (CLUSTER_COLS + CLUSTER_FEATS if USE_CLUSTERS else [])
    )
    if NORMALIZE:
        feats = [f"n_{c}" if c.startswith(LEVEL_PREFIXES) else c
                 for c in feats if c != "time_idx"]
    return feats


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def wape(y_true, y_pred):
    denom = np.sum(np.abs(y_true))
    return np.sum(np.abs(y_true - y_pred)) / denom if denom else np.nan


def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def bias(y_true, y_pred):
    return np.sum(y_pred - y_true) / np.sum(y_true) if np.sum(y_true) else np.nan


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def seasonal_naive(df_hist: pd.DataFrame, eval_df: pd.DataFrame, season=7) -> np.ndarray:
    """Predict each holdout day with the value 'season' days earlier."""
    hist = df_hist.set_index(KEY + [DATE])[TARGET]
    preds = []
    for _, r in eval_df.iterrows():
        key = tuple(r[c] for c in KEY) + (r[DATE] - pd.Timedelta(days=season),)
        preds.append(hist.get(key, 0.0))
    return np.array(preds, dtype=float)


def croston_tsb(series: np.ndarray, alpha=0.1, beta=0.1) -> float:
    """TSB (Teunter-Syntetos-Babai) one-step intermittent-demand forecast.
    Returns the steady-state demand-rate estimate (units/day)."""
    p = np.mean(series > 0) if len(series) else 0.0  # prob of demand
    nz = series[series > 0]
    z = nz.mean() if len(nz) else 0.0                 # demand size
    for x in series:
        if x > 0:
            z = z + alpha * (x - z)
            p = p + beta * (1 - p)
        else:
            p = p + beta * (0 - p)
    return p * z


# --------------------------------------------------------------------------- #
# 4-5. Train + backtest
# --------------------------------------------------------------------------- #
# Runtime toggles (set from CLI in main()). Both default OFF: on this data
# volume sample-weighting and monotone price/discount constraints each
# regressed WAPE (they push the model to over-forecast), so they are opt-in.
USE_WEIGHTS = False      # volume sample-weighting toward high-volume series
USE_MONOTONE = False     # monotone: discount up -> demand up, price up -> down
USE_HOLIDAYS = True      # disable with --no-holidays for non-holiday baselines
# Per-holiday-name / per-holiday-type one-hot flags. Off by default: with only
# ~1 year of history each named holiday occurs once, so a name flag can only
# memorise a single day in training and is never seen =1 for a test holiday.
HOLIDAY_DETAIL = False   # enable with --holiday-detail
# Yearly features (lag_364/365/371, ly_week_mean, yoy_ratio, month,
# weekofyear, dayofyear) need >1 year of history; disable with
# --no-yearly-features for short histories (also shrinks the recursive buffer).
USE_YEARLY = True
# Level-normalised target (--normalize-target): the model predicts
# y / scale with scale = trailing 28-day mean + SCALE_EPS (leakage-free: built
# from shift(1) values). Level features (lags, rolling mean/std/max) are fed as
# ratios to the same scale and time_idx is dropped, so the model is scale-free
# and can forecast volume levels never seen in training (fast-growing series;
# plain trees cannot extrapolate above their training range). Training rows
# are weighted by scale so the loss stays in real units.
NORMALIZE = False
REFIT_FULL = False       # --refit-full: refit on train+val after early stopping
SCALE_EPS = 0.05
LEVEL_PREFIXES = ("lag_", "roll_mean_", "roll_std_", "roll_max_", "ly_week_mean", "rmean_")
# Days with no shipments at all in any series (data outages) — their target
# is set to NaN: excluded from training labels and from backtest scoring.
MISSING_DAYS: set = set()


def trainable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable as training labels: known target and >= max(LAGS) days of
    series history (replaces a lag_28-notna filter, which would also drop
    every row whose lag window touches a missing/outage day)."""
    first = df.groupby(KEY, sort=False)[DATE].transform("min")
    age = (df[DATE] - first).dt.days
    keep = df[TARGET].notna() & (age >= max(LAGS))
    if STOCKOUT_IDX is not None:
        out = pd.MultiIndex.from_frame(df[KEY + [DATE]].astype({c: "string" for c in KEY})
                                       ).isin(STOCKOUT_IDX)
        dropped = int((keep & out).sum())
        keep &= ~out
        print(f"[train-stock] dropped {dropped:,} stockout rows, training on {int(keep.sum()):,}")
    return df[keep]


def load_stockout_index(path: str, min_stock: float) -> pd.MultiIndex:
    """(ASIN, postal_code, ship_day) rows whose available stock that day is below min_stock.

    Available stock = inventory_start + inbound from inventory.tsv. Only valid at the
    SKU x site grain (postal_code = Site_Code), which is what baseline.py runs.
    """
    if KEY != ["ASIN", "postal_code"]:
        raise SystemExit("--train-min-stock needs --grain sku-zip with postal_code = Site_Code")
    iv = pd.read_csv(path, sep="\t", dtype={"SKU": "string", "site_code": "string"},
                     usecols=["date", "site_code", "SKU", "inbound", "inventory_start"])
    low = iv[(iv["inventory_start"] + iv["inbound"]) < min_stock]
    idx = pd.MultiIndex.from_arrays(
        [low["SKU"].str.strip(), low["site_code"].str.strip(),
         pd.to_datetime(low["date"]).dt.normalize()],
        names=KEY + [DATE])
    print(f"[train-stock] {len(idx):,} of {len(iv):,} SKU x site x days have stock < {min_stock:g} "
          f"(from {path}); they are left out of training only")
    return idx


def _monotone_constraints(feats: list[str]) -> list[int]:
    """+1 = non-decreasing in feature, -1 = non-increasing, 0 = unconstrained."""
    pos = {"avg_discount_amt"}
    neg = {"avg_our_price"}
    return [1 if f in pos else (-1 if f in neg else 0) for f in feats]


def _sample_weights(train_df: pd.DataFrame) -> np.ndarray:
    """Per-row weight = series mean daily volume (sqrt-damped).

    WAPE is volume-weighted, so steering training toward high-volume series
    aligns the loss with the evaluation metric without letting a few huge
    series dominate entirely (sqrt damping)."""
    series_mean = train_df.groupby(KEY)[TARGET].transform("mean")
    w = np.sqrt(series_mean.to_numpy() + 1e-6) if USE_WEIGHTS else np.ones(len(train_df))
    if RECENCY_HALFLIFE:
        # Exponential decay: a row RECENCY_HALFLIFE days older counts half as much.
        age = (train_df[DATE].max() - train_df[DATE]).dt.days.to_numpy()
        w = w * 0.5 ** (age / RECENCY_HALFLIFE)
    # Normalize to mean 1 for stable learning rates.
    return w / w.mean()


OBJECTIVE = "tweedie"   # set from --objective in main()


def lgb_params(monotone=None) -> dict:
    p = dict(
        objective=OBJECTIVE,          # tweedie: non-negative, zero-inflated counts
        metric="mae",
        learning_rate=0.05,
        num_leaves=63,
        min_data_in_leaf=50,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        lambda_l2=1.0,
        num_threads=0,
        verbose=-1,
    )
    if OBJECTIVE == "tweedie":
        p["tweedie_variance_power"] = 1.2
    if monotone is not None and any(monotone):
        p["monotone_constraints"] = monotone
        p["monotone_constraints_method"] = "advanced"
    return p


def _categorical(feats):
    return output_key_columns() + [c for c in CLUSTER_COLS if USE_CLUSTERS and c in feats]


def train_lgb(train_df, feats, valid_df=None, num_boost_round=1500):
    monotone = _monotone_constraints(feats) if USE_MONOTONE else None
    weights = _sample_weights(train_df) if USE_WEIGHTS or RECENCY_HALFLIFE else None
    label = train_df[TARGET]
    if NORMALIZE:
        label = label / train_df["scale"]
        weights = train_df["scale"].to_numpy() * (1.0 if weights is None else weights)
    dtrain = lgb.Dataset(train_df[feats], label=label,
                         weight=weights,
                         categorical_feature=_categorical(feats),
                         free_raw_data=False)
    callbacks = [lgb.log_evaluation(period=0)]
    valid_sets = [dtrain]
    if valid_df is not None:
        vweights = _sample_weights(valid_df) if USE_WEIGHTS or RECENCY_HALFLIFE else None
        vlabel = valid_df[TARGET]
        if NORMALIZE:
            vlabel = vlabel / valid_df["scale"]
            vweights = valid_df["scale"].to_numpy() * (1.0 if vweights is None else vweights)
        dvalid = lgb.Dataset(valid_df[feats], label=vlabel,
                             weight=vweights,
                             reference=dtrain,
                             categorical_feature=_categorical(feats),
                             free_raw_data=False)
        valid_sets.append(dvalid)
        callbacks.append(lgb.early_stopping(stopping_rounds=100, verbose=False))
    model = lgb.train(lgb_params(monotone), dtrain, num_boost_round=num_boost_round,
                      valid_sets=valid_sets, callbacks=callbacks)
    return model


def print_model_weights(model, feats: list[str], out_path: str | None = None) -> pd.DataFrame:
    """Print and optionally save LightGBM feature importances (gain & split)."""
    gain = model.feature_importance(importance_type="gain")
    split = model.feature_importance(importance_type="split")
    total_gain = float(gain.sum()) or 1.0
    total_split = float(split.sum()) or 1.0
    wdf = pd.DataFrame({
        "feature": [display_column_name(feature) for feature in feats],
        "gain": gain,
        "gain_pct": 100.0 * gain / total_gain,
        "split": split,
        "split_pct": 100.0 * split / total_split,
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    print("\n========== MODEL WEIGHTS (LightGBM Feature Importance) ==========")
    print(f"{'feature':<24}{'gain_pct':>10}{'split':>10}{'split_pct':>11}")
    for _, row in wdf.head(20).iterrows():
        print(f"{row['feature']:<24}{row['gain_pct']:>9.2f}%{int(row['split']):>10d}{row['split_pct']:>10.2f}%")
    if out_path:
        wdf.to_csv(out_path, sep="\t", index=False)
        print(f"[weights] wrote {len(wdf)} feature weights -> {out_path}")
    return wdf


BUFFER_DAYS = max(LAGS + YEAR_LAGS) + max(ROLL_WINDOWS) + 5  # history for features


def buffer_days() -> int:
    need = (max(LAGS + YEAR_LAGS) if USE_YEARLY else max(LAGS)) + max(ROLL_WINDOWS)
    if USE_FAR:
        need = max(need, max(FAR_LAGS), max(s + w for s, w in FAR_ROLLS))
    return need + 5

# forecast_future()'s calibration curve: a real, uninterrupted 365-day
# forward forecast has no future actuals to periodically reseed lags with
# (unlike backtest_period()'s --refresh-days mode), so the model's short-
# term lag_*/roll_* features become entirely self-referential after ~28-56
# days and settle into a persistently-biased-low equilibrium — the model's
# feature importance is dominated by those short-term features, not the
# YEAR_LAGS features meant to carry YoY growth forward, so growth visible
# in the actuals largely doesn't make it into the forward forecast.
#
# Measured directly (2026-09-04) by truncating With_Price.tsv to
# 2024-12-31 and calling forecast_future() for the next 365 days — i.e.
# reproducing forecast_future()'s exact handicap (trained on everything
# available, no future price/weather calendar, single uninterrupted
# recursive walk) — then scoring that forecast against the real, known
# 2025 actuals it never saw. Result (month of horizon -> actual/forecast):
# month 1 needed the least correction (+24%), growing to a plateau around
# +55-65% by months 6-12. These are MONTHLY buckets, not a smoothed daily
# curve, because the raw day-level actual/forecast ratio is far too noisy
# (217 heterogeneous, sometimes-lumpy series x lands-on-a-given-day) for a
# per-day lookup to be anything but overfit to that noise.
#
# Only valid for the "no real future exogenous data" case this was measured
# under — see forecast_future()'s own calibrate handling for why it's
# skipped whenever a real --future-prices calendar is supplied instead.
# Re-measure periodically as the underlying data/features drift (rerun the
# same truncate-and-score methodology) rather than assuming this stays
# accurate indefinitely.
MONTHLY_BIAS_CURVE = [1.239, 1.306, 1.316, 1.346, 1.479,
                      1.553, 1.567, 1.486, 1.499, 1.550, 1.629, 1.623]


def recursive_forecast(model, dense_history, feats, start_day, end_day,
                       best_iter, future_price=None, price_calendar=None,
                       explain=False, calibrate_factor=1.0,
                       holiday_calendar=None):
    """Roll the model forward day-by-day from start_day..end_day inclusive.

    Each day's prediction is written back into the history so it feeds the
    lag/rolling features of subsequent days (true multi-step forecast — no
    future actuals are used). Only a trailing BUFFER_DAYS window is retained
    per step for speed, which is sufficient because every feature depends on
    at most ~max(LAGS)+max(ROLL_WINDOWS) prior days.

    calibrate_factor: a multiplicative bias correction applied ONLY to the
    returned/reported forecast_units — never to what's written back into
    the buffer, which stays the model's raw, uncorrected prediction. Either
    a single float (flat correction for the whole call) or a sequence
    indexed by day-offset-from-start_day (0-based; an index past the end of
    the sequence reuses its last value), for a horizon-dependent correction
    like forecast_future()'s own calibration curve.

    IMPORTANT: this must NOT be applied before the buf write-back. Tried
    that first (2026-09-04) reasoning it would also fix the compounding
    decay at its source, not just cosmetically rescale the output — instead
    it created a WORSE, opposite compounding problem: day N's inflated
    prediction becomes day N+1's dominant lag_1 feature, so day N+1 already
    predicts higher before its own factor is even applied, then gets
    multiplied again on top of that — a sustained >1 factor compounds like
    daily interest across the whole walk (a ~1.2-1.6x monthly factor this
    way produced +18% by month 1 growing to +103% by month 12). Output-only
    calibration matches how backtest_period()'s own calibration already
    works safely (it scales the completed block's output column, never
    feeds back into that block's own buffer) and matches how
    MONTHLY_BIAS_CURVE was actually measured (comparing raw model OUTPUT
    against real actuals, not a self-correcting walk).

    explain: if True, also computes LightGBM's exact per-feature contribution
    to each row's prediction (model.predict(..., pred_contrib=True) — exact
    for tree ensembles, not an approximation) and keeps the top 5 by absolute
    contribution per row. Real added per-step cost (roughly doubles each
    day's predict call), so it's off by default and meant for the forward
    horizon, not a 365-day backtest.

    IMPORTANT: this model uses objective="tweedie" (log link), so pred_contrib
    values are additive in LOG-space, not in forecast units — sum(contrib) ==
    log(raw_prediction), NOT raw_prediction itself (verified: exp(sum(contrib))
    matches the unclipped raw prediction to float precision). Reporting the raw
    log-space numbers as if they were unit contributions would be quantitatively
    wrong (e.g. -1.6 doesn't mean "-1.6 units"). Instead each feature's effect is
    converted to a multiplicative pct_effect = exp(contribution) - 1, which is
    exact and composable: raw_prediction == exp(base_value) * prod(1 + pct_effect_j)
    over ALL features j (not just the persisted top 5) — i.e. "this feature alone
    scaled the forecast by roughly (1 + pct_effect)x, holding every other factor's
    effect fixed."

    Returns (forecast_df, explain_dict) — explain_dict is None when
    explain=False, otherwise {ASIN: {ship_day_str: [{postal_code, units,
    features: [{feature, pct_effect}, ...top 5 by |log-space contribution|]},
    ...]}}. `units` is that row's own predicted volume (see note above on
    why it's needed to aggregate pct_effect across postal codes correctly).
    """
    price_cols = dense_history.attrs.get("price_cols", [])
    weather_cols = dense_history.attrs.get("weather_cols", [])
    exog_cols = (price_cols + weather_cols + STOCK_COLS + (REC_RAW if USE_REC else [])
                 + (CLUSTER_COLS if USE_CLUSTERS else [])
                 + (["ship_cum"] if REC_SHIP_ACTUAL else []))
    origin = dense_history.attrs.get("origin", dense_history[DATE].min())
    keys = dense_history[KEY].drop_duplicates().reset_index(drop=True)
    explain_out = {} if explain else None

    # Seed the working buffer with the tail of real history before start_day.
    buf = dense_history[dense_history[DATE] >= start_day - pd.Timedelta(days=buffer_days())].copy()

    # Fallback for future rows: last-known exog value per series (carry forward).
    if exog_cols and future_price is None:
        future_price = (dense_history.sort_values(DATE).groupby(KEY)[exog_cols]
                        .last().to_dict("index"))
        if STOCK_FUTURE == "zero" and "oos_demand_share" in STOCK_COLS:
            for values in future_price.values():
                values["oos_demand_share"] = 0.0
        if USE_REC:
            for values in future_price.values():
                values["rec"] = 0.0     # no receipts unless the calendar says so
    # Known covariate calendar (actual/planned price + actual weather) by day:
    # {Timestamp -> DataFrame[KEY + cal_cols]}.
    price_by_day, cal_cols = {}, []
    if exog_cols and price_calendar is not None:
        cal_cols = [c for c in exog_cols if c in price_calendar.columns]
        price_by_day = {ts: sub[KEY + cal_cols]
                        for ts, sub in price_calendar.groupby(DATE)}

    # calibrate_factor may be a flat float or a per-horizon-day sequence
    # (see docstring) — normalize lookup into one closure either way.
    if isinstance(calibrate_factor, (int, float)):
        _cal_factor_for = lambda day_idx: calibrate_factor
    else:
        _cal_curve = calibrate_factor
        _cal_factor_for = lambda day_idx: _cal_curve[min(day_idx, len(_cal_curve) - 1)]

    out_rows = []
    day = start_day
    day_idx = 0
    while day <= end_day:
        block = keys.copy()
        block[DATE] = day
        block[TARGET] = np.nan
        if exog_cols:
            # Start from last-known value (carry-forward fallback).
            key_tuples = [k if len(KEY) > 1 else k[0]
                          for k in zip(*(block[col] for col in KEY))]
            for c in exog_cols:
                block[c] = [future_price.get(k, {}).get(c, np.nan)
                            for k in key_tuples]
            # Override with the day's known covariate values where available.
            pday = price_by_day.get(day)
            if pday is not None:
                block = block.merge(pday, on=KEY, how="left", suffixes=("", "_plan"))
                for c in cal_cols:
                    pc = f"{c}_plan"
                    if pc in block.columns:
                        block[c] = block[pc].combine_first(block[c])
                        block = block.drop(columns=[pc])
        buf = pd.concat([buf, block], ignore_index=True)
        buf.attrs["price_cols"] = price_cols
        buf.attrs["origin"] = origin

        fe = add_features(buf, holiday_calendar=holiday_calendar)
        mask = fe[DATE] == day
        # pred stays RAW (uncalibrated) — it's what gets written back into
        # buf below to feed subsequent days' lag_*/roll_* features, and it
        # must stay genuine model output for that. A day_factor != 1.0
        # applied here compounds: day N's inflated pred becomes day N+1's
        # dominant lag_1 feature, day N+1 predicts higher BEFORE its own
        # factor is even applied, then gets multiplied again — a sustained
        # >1 (or <1) factor compounds like daily interest across the whole
        # walk (confirmed 2026-09-04: a ~1.2-1.6x monthly factor applied
        # this way produced +18% by month 1 growing to +103% by month 12,
        # nowhere near the intended correction). The reported value is
        # calibrated separately, below, from this same raw pred.
        pred = predict_units(model, fe.loc[mask], feats, best_iter)
        day_factor = _cal_factor_for(day_idx)
        reported_pred = pred * day_factor if day_factor != 1.0 else pred

        if explain:
            # pred_contrib columns are in `feats` order, with one extra final
            # column (the base/expected value) — exclude it, since we only
            # want per-feature attribution, not the base itself. These are
            # additive in LOG-space (tweedie's link function) — see the
            # docstring for why they're converted to a multiplicative
            # pct_effect before being persisted, rather than reported raw.
            contrib = model.predict(fe.loc[mask, feats], num_iteration=best_iter, pred_contrib=True)
            rows_meta = fe.loc[mask, KEY + [DATE]].reset_index(drop=True)
            for i in range(contrib.shape[0]):
                row_contrib = contrib[i, :-1]
                top_idx = np.argsort(-np.abs(row_contrib))[:5]
                top = [{"feature": display_column_name(feats[j]),
                        "pct_effect": round(float(np.expm1(row_contrib[j])) * 100, 1)}
                       for j in top_idx]
                entity = rows_meta.loc[i, "ASIN"] if "ASIN" in rows_meta else "overall"
                day_str = rows_meta.loc[i, DATE].strftime("%Y-%m-%d")
                # units = this row's own predicted volume (postal_code x day),
                # carried alongside pct_effect so a consumer aggregating
                # multiple postal codes for the same SKU+day can convert each
                # ZIP's log-space percentage back to a real unit delta
                # (units - units / (1 + pct_effect/100)) BEFORE summing —
                # percentages themselves aren't additive across postal codes
                # since each ZIP has a different base prediction.
                explain_entry = {"units": round(float(pred[i]), 3), "features": top}
                for column in ("postal_code", "Site_Code"):
                    if column in rows_meta.columns:
                        explain_entry[column] = rows_meta.loc[i, column]
                explain_out.setdefault(entity, {}).setdefault(day_str, []).append(explain_entry)

        # Write the RAW prediction back so it feeds future lags — see the
        # comment above pred's computation for why this must not be the
        # calibrated value.
        buf.loc[buf[DATE] == day, TARGET] = pred
        if USE_REC and not REC_SHIP_ACTUAL:
            # Cumulative shipped = yesterday's + today's predicted units.
            prev = buf.loc[buf[DATE] == day - pd.Timedelta(days=1), KEY + ["ship_cum"]]
            today = buf.loc[buf[DATE] == day, KEY].merge(prev, on=KEY, how="left")
            today = today.merge(fe.loc[mask, KEY].assign(p=pred).astype({c: "string" for c in KEY}),
                                on=KEY, how="left")
            buf.loc[buf[DATE] == day, "ship_cum"] = (today["ship_cum"].fillna(0.0)
                                                    + today["p"].fillna(0.0)).to_numpy()
        if USE_INV:
            # End-of-day stock = start-of-day stock - predicted units, never below 0.
            # With INV_FLOW, deliveries are added and the unfloored balance is kept.
            if INV_FLOW:
                end = (fe.loc[mask, "inv_start_raw"].to_numpy(dtype=float)
                       + fe.loc[mask, "rec"].fillna(0.0).to_numpy(dtype=float) - pred)
            else:
                end = np.clip(fe.loc[mask, "inventory_units"].to_numpy(dtype=float) - pred, 0, None)
            left = fe.loc[mask, KEY].astype({c: "string" for c in KEY}).assign(_left=end)
            today = buf.loc[buf[DATE] == day, KEY].astype({c: "string" for c in KEY})
            buf.loc[buf[DATE] == day, "inv_end"] = (today.merge(left, on=KEY, how="left")["_left"]
                                                    .to_numpy())
        out = fe.loc[mask, KEY + [DATE]].copy()
        out["forecast_units"] = reported_pred
        out_rows.append(out)

        # Trim buffer to a trailing window to keep each step cheap.
        buf = buf[buf[DATE] > day - pd.Timedelta(days=buffer_days())].copy()
        day += pd.Timedelta(days=1)
        day_idx += 1

    return pd.concat(out_rows, ignore_index=True), (explain_out if explain else None)


def _metric_table(y_true, preds: dict):
    print(f"{'model':<20}{'WAPE':>9}{'MAE':>9}{'RMSE':>9}{'BIAS':>9}")
    for name, pred in preds.items():
        print(f"{name:<20}{wape(y_true, pred):>9.3f}{mae(y_true, pred):>9.3f}"
              f"{rmse(y_true, pred):>9.3f}{bias(y_true, pred):>9.3f}")


def backtest_period(df, feats, train_end, out_path, refresh_days=0, known_prices=False,
                    calibrate=False, holiday_calendar=None):
    """Train on data <= train_end, forecast every day after it, and score
    against held-out actuals (e.g. train 2023-24, test all 2025).

    refresh_days = 0  -> single-shot recursive forecast for the whole horizon
                         (predictions feed their own lags; error compounds).
    refresh_days = N  -> rolling-origin: model stays trained on <=train_end,
                         but every N days the lag state is re-seeded with the
                         ACTUAL values up to that origin, then the next N days
                         are forecast recursively. Realistic operational backtest.
    """
    train_end = pd.Timestamp(train_end).normalize()
    test = df[(df[DATE] > train_end) & df[TARGET].notna()].copy()
    if MISSING_DAYS:
        n_miss = sum(1 for d in MISSING_DAYS if d > train_end)
        print(f"[backtest] excluding {n_miss} missing (outage) day(s) from test scoring")
    if test.empty:
        raise SystemExit(f"No data after train_end={train_end.date()} to backtest.")
    test_start, test_end = test[DATE].min(), test[DATE].max()

    train = trainable_rows(df[df[DATE] <= train_end])
    val_cut = train_end - pd.Timedelta(days=28)
    tr, val = train[train[DATE] <= val_cut], train[train[DATE] > val_cut]

    mode = "single-shot recursive" if not refresh_days else f"rolling-origin (refresh {refresh_days}d)"
    print(f"\n[backtest] train <= {train_end.date()} ({len(tr):,} rows) | "
          f"val ({len(val):,}) | TEST {test_start.date()}..{test_end.date()} "
          f"({len(test):,} rows, {mode})")

    model = train_lgb(tr, feats, val)
    best_iter = model.best_iteration or model.current_iteration()
    if MIN_ROUNDS and best_iter < MIN_ROUNDS:
        print(f"[backtest] early stopping kept {best_iter} rounds; retraining with "
              f"--min-rounds {MIN_ROUNDS}")
        model = train_lgb(tr, feats, None, num_boost_round=MIN_ROUNDS)
        best_iter = MIN_ROUNDS
    if REFIT_FULL:
        # Short histories: the 28-day validation window is the most recent
        # (and most relevant) data — refit on train+val at the chosen size.
        model = train_lgb(train, feats, None, num_boost_round=best_iter)
        print(f"[backtest] refit on all {len(train):,} rows <= {train_end.date()} "
              f"with best_iter={best_iter}")

    base_attrs = {"price_cols": df.attrs.get("price_cols", []),
                  "weather_cols": df.attrs.get("weather_cols", []),
                  "origin": df.attrs.get("origin", df[DATE].min())}
    price_cols = df.attrs.get("price_cols", [])
    weather_cols = df.attrs.get("weather_cols", [])

    # Covariate calendar: weather is always supplied as a known signal (we have
    # the historical actuals); price is supplied only with --known-prices,
    # otherwise it is carried forward flat.
    cal_cols = list(weather_cols)
    if known_prices and price_cols:
        cal_cols += price_cols
    if USE_REC and REC_MODE == "known":
        cal_cols += REC_RAW
    if USE_REC and REC_SHIP_ACTUAL:
        cal_cols += ["ship_cum"]   # LEAK: actual test-period shipments
    price_cal = test[KEY + [DATE] + cal_cols].copy() if cal_cols else None
    if cal_cols:
        print(f"[backtest] known covariate calendar: {cal_cols}")

    if not refresh_days:
        hist = df[df[DATE] <= train_end].copy()
        hist.attrs.update(base_attrs)
        fc, _ = recursive_forecast(model, hist, feats, test_start, test_end, best_iter,
                                   price_calendar=price_cal,
                                   holiday_calendar=holiday_calendar)
    else:
        # Walk origins through the test window, re-seeding lags with actuals.
        chunks = []
        origin = test_start
        cum_a = cum_f = 0.0   # cumulative realized actual vs RAW forecast
        while origin <= test_end:
            block_end = min(origin + pd.Timedelta(days=refresh_days - 1), test_end)
            seed = df[df[DATE] < origin].copy()      # ACTUALS up to this origin
            seed.attrs.update(base_attrs)
            bf, _ = recursive_forecast(model, seed, feats, origin, block_end,
                                       best_iter, price_calendar=price_cal,
                                       holiday_calendar=holiday_calendar)
            # Only days with known actuals count toward calibration.
            raw_sum = float(bf.loc[~bf[DATE].isin(MISSING_DAYS), "forecast_units"].sum())
            # Rolling calibration: scale by the bias seen on already-realized
            # blocks only (leakage-free — uses past actuals, like real ops).
            if calibrate and cum_f > 0:
                factor = float(np.clip(cum_a / cum_f, 0.7, 1.3))
                bf["forecast_units"] = bf["forecast_units"] * factor
            chunks.append(bf)
            # Accumulate this block's realized actual vs its RAW forecast.
            blk_actual = float(df[(df[DATE] >= origin) & (df[DATE] <= block_end)][TARGET].sum())
            cum_a += blk_actual
            cum_f += raw_sum
            origin = block_end + pd.Timedelta(days=1)
        fc = pd.concat(chunks, ignore_index=True)

    # Align predictions to actuals.
    merged = test[KEY + [DATE, TARGET]].merge(fc, on=KEY + [DATE], how="left")
    merged["forecast_units"] = merged["forecast_units"].fillna(0.0)
    y_true = merged[TARGET].to_numpy()
    p_lgb = merged["forecast_units"].to_numpy()

    # Baseline 1: same-day-last-year (lag-365) — natural for a 1-year horizon.
    hist_idx = df.set_index(KEY + [DATE])[TARGET]
    p_ly = np.array([hist_idx.get(tuple(vals) + (d - pd.Timedelta(days=365),), 0.0)
                     for *vals, d in zip(*(merged[c] for c in KEY), merged[DATE])])

    # Baseline 2: Croston/TSB flat rate from training history.
    hist_by_key = {k: g.sort_values(DATE)[TARGET].to_numpy()
                   for k, g in df[df[DATE] <= train_end].groupby(KEY, sort=False)}
    tsb_rate = {k: croston_tsb(v) for k, v in hist_by_key.items()}
    p_tsb = np.array([tsb_rate.get(k if len(KEY) > 1 else k[0], 0.0)
                      for k in zip(*(merged[c] for c in KEY))])

    print(f"\n========== DAILY-LEVEL BACKTEST ({test_start.date()}..{test_end.date()}) ==========")
    baselines = {"LightGBM (global)": p_lgb}
    if USE_YEARLY:   # a year-ago baseline is meaningless on <1 year of history
        baselines["LastYear(lag365)"] = p_ly
    baselines["Croston/TSB"] = p_tsb
    _metric_table(y_true, baselines)
    tot_a, tot_f = y_true.sum(), p_lgb.sum()
    print(f"\nTotal actual units : {tot_a:,.0f}")
    print(f"Total forecast units (LGBM): {tot_f:,.0f}  "
          f"(total-volume error {100*(tot_f-tot_a)/tot_a:+.1f}%)")

    # Monthly-aggregated accuracy (per series -> month), more stable than daily.
    merged["month"] = merged[DATE].dt.to_period("M").astype(str)
    m = merged.groupby(KEY + ["month"]).agg(
        actual=(TARGET, "sum"), fcst=("forecast_units", "sum")).reset_index()
    print(f"\nMonthly-aggregated WAPE (per series x month): "
          f"{wape(m['actual'].to_numpy(), m['fcst'].to_numpy()):.3f}")

    # Month-by-month totals: actual vs forecast.
    mt = merged.groupby("month").agg(actual=(TARGET, "sum"),
                                     forecast=("forecast_units", "sum"))
    mt["err_%"] = (100 * (mt["forecast"] - mt["actual"]) / mt["actual"]).round(1)
    mt["wape"] = [round(wape(merged.loc[merged["month"] == mo, TARGET].to_numpy(),
                             merged.loc[merged["month"] == mo, "forecast_units"].to_numpy()), 3)
                  for mo in mt.index]
    mt["actual"] = mt["actual"].round(0)
    mt["forecast"] = mt["forecast"].round(0)
    print("\nMonth-by-month (totals):")
    print(mt.to_string())

    # Feature importance.
    imp = pd.DataFrame({"feature": [display_column_name(name)
                                    for name in model.feature_name()],
                        "gain": model.feature_importance("gain")}
                       ).sort_values("gain", ascending=False).head(15)
    print("\nTop 15 features by gain:")
    print(imp.to_string(index=False))

    # Save daily forecast vs actual for inspection.
    merged = merged.sort_values(KEY + [DATE])
    merged["forecast_units"] = merged["forecast_units"].round(2)
    backtest_output = merged[output_key_columns() + [DATE, TARGET, "forecast_units"]]
    backtest_output = backtest_output.rename(
        columns={TARGET: "actual_units"})
    rename_output_keys(backtest_output).to_csv(out_path, sep="\t", index=False)
    print(f"\n[backtest] wrote daily forecast vs actual -> {out_path}")

    # Sidecar with the actual run config, so downstream report generators can
    # describe what was really used instead of assuming a fixed methodology.
    meta_path = out_path[:-4] + ".meta.json" if out_path.endswith(".tsv") else out_path + ".meta.json"
    meta = {
        "model": f"LightGBM (global, {OBJECTIVE})",
        "train_end": str(train_end.date()),
        "test_start": str(test_start.date()),
        "test_end": str(test_end.date()),
        "mode": mode,
        "refresh_days": refresh_days,
        "known_prices": bool(known_prices and price_cols),
        "calibrate": bool(calibrate),
        "price_cols": price_cols,
        "weather_cols": weather_cols,
        # Lets a later --forecast-future-only invocation (e.g. a dedicated
        # --explain pass) pass --best-iter <this value> to reuse the same
        # refit-on-all-data model this run already produced, instead of
        # deriving its own (possibly slightly different) best_iter.
        "best_iter": int(best_iter),
    }
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[backtest] wrote run metadata -> {meta_path}")
    print_model_weights(model, feats, os.path.join(os.path.dirname(out_path), "model_weights.tsv"))
    return best_iter


def backtest_trailing(df, feats, backtest_days):
    """One-step-ahead holdout over the last `backtest_days` (uses actual lags)."""
    cutoff = df[DATE].max() - pd.Timedelta(days=backtest_days)
    train = trainable_rows(df[df[DATE] <= cutoff])
    test = df[(df[DATE] > cutoff) & df[TARGET].notna()]
    val_cut = cutoff - pd.Timedelta(days=backtest_days)
    tr, val = train[train[DATE] <= val_cut], train[train[DATE] > val_cut]
    print(f"\n[backtest] (trailing 1-step) train<= {val_cut.date()} | "
          f"test> {cutoff.date()} ({len(test):,})")
    model = train_lgb(tr, feats, val)
    best_iter = model.best_iteration or model.current_iteration()
    y_true = test[TARGET].to_numpy()
    p_lgb = predict_units(model, test, feats, best_iter)
    p_sn = seasonal_naive(df[df[DATE] <= cutoff], test, season=7)
    print("\n========== 1-STEP-AHEAD BACKTEST ==========")
    _metric_table(y_true, {"LightGBM (global)": p_lgb, "SeasonalNaive(7)": p_sn})
    print_model_weights(model, feats)
    return best_iter


# --------------------------------------------------------------------------- #
# 6. Recursive forward forecast (future, beyond all data)
# --------------------------------------------------------------------------- #
def planned_receipts_calendar(receipts: pd.DataFrame, dense: pd.DataFrame,
                              horizon: int) -> pd.DataFrame | None:
    """Deliveries dated after the last history day, as a KEY x day calendar for the forecast.

    One row per series and horizon day, with that day's units (rec) and the running total
    received so far (rec_cum). None when nothing is planned for a known series; deliveries
    of SKU x site pairs that have never sold are ignored, as those pairs get no forecast.
    """
    last_day = dense[DATE].max()
    days = pd.date_range(last_day + pd.Timedelta(days=1), periods=horizon)
    base = dense.loc[dense[DATE] == last_day, KEY + ["rec_cum"]].astype({c: "string" for c in KEY})
    plan = receipts[receipts[DATE].isin(days)].astype({c: "string" for c in KEY})
    plan = plan.merge(base[KEY], on=KEY)
    if plan.empty:
        return None
    cal = (base.rename(columns={"rec_cum": "_received"})
           .merge(pd.DataFrame({DATE: days}), how="cross")
           .merge(plan[KEY + [DATE, "rec"]], on=KEY + [DATE], how="left")
           .sort_values(KEY + [DATE]))
    cal["rec"] = cal["rec"].fillna(0.0)
    cal["rec_cum"] = cal["_received"] + cal.groupby(KEY)["rec"].cumsum()
    return cal[KEY + [DATE] + REC_RAW].reset_index(drop=True)


def forecast_future(df, feats, horizon, best_iter, out_path, price_calendar=None,
                    explain=False, explain_path=None, calibrate=False,
                    holiday_calendar=None, receipts_calendar=None):
    """Refit on all history, then roll forward `horizon` days recursively.

    price_calendar (optional): known/planned price+discount rows for dates
    within the forward horizon, same shape backtest_period() already builds
    for its own known-prices mode (KEY + ship_day + avg_our_price/
    avg_discount_amt). Without it, recursive_forecast() carries the last
    historical value forward flat for the whole horizon.

    explain (optional): also compute and write real per-feature contribution
    data (top 5 per SKU x postal_code x day) to explain_path — see
    recursive_forecast()'s own docstring. Deliberately only offered here,
    not in backtest_period(): a year of backtest days at full catalog scale
    would multiply the already-real cost of this by ~10x for no proven need.

    calibrate (optional): apply MONTHLY_BIAS_CURVE (see its own module-level
    docstring for what it corrects and how it was measured) to every day of
    this call's recursive walk, indexed by month-of-horizon. Skipped even
    when True if price_calendar is given — a real future price/discount
    plan changes the model's information enough that the curve (measured
    with no such plan) no longer applies; use it un-recalibrated in that
    case rather than apply a correction measured for a different situation.

    receipts_calendar (optional): planned deliveries from planned_receipts_calendar().
    Unlike price_calendar it does not switch MONTHLY_BIAS_CURVE off.
    """
    train_full = trainable_rows(df)
    model = train_lgb(train_full, feats, valid_df=None,
                      num_boost_round=max(best_iter, 200))
    last_day = df[DATE].max()

    calibrate_factor = 1.0
    if calibrate and not USE_YEARLY:
        # The curve was measured on the multi-year Japan backtest; it does not
        # transfer to a short (<~400-day) history such as the India client's.
        print("[forecast] --calibrate: skipping MONTHLY_BIAS_CURVE (measured on the "
              "multi-year Japan history; not valid for this short history)")
    elif calibrate and price_calendar is None:
        # One MONTHLY_BIAS_CURVE value per ~30-day bucket of the horizon,
        # reused (via recursive_forecast()'s "past the end" clamp) for any
        # day beyond the last bucket.
        calibrate_factor = [MONTHLY_BIAS_CURVE[min(d // 30, len(MONTHLY_BIAS_CURVE) - 1)]
                            for d in range(horizon)]
        print(f"[forecast] applying MONTHLY_BIAS_CURVE ({calibrate_factor[0]:.3f} -> "
              f"{calibrate_factor[-1]:.3f} over the horizon) to the forward forecast")
    elif calibrate and price_calendar is not None:
        print("[forecast] --calibrate requested but a --future-prices calendar was "
              "supplied — skipping MONTHLY_BIAS_CURVE (measured without one, doesn't apply here)")

    if receipts_calendar is not None:
        price_calendar = (receipts_calendar if price_calendar is None else
                          price_calendar.merge(receipts_calendar, on=KEY + [DATE], how="outer"))

    fc, explain_data = recursive_forecast(model, df, feats,
                            last_day + pd.Timedelta(days=1),
                            last_day + pd.Timedelta(days=horizon), best_iter,
                            price_calendar=price_calendar, explain=explain,
                            calibrate_factor=calibrate_factor,
                            holiday_calendar=holiday_calendar)
    fc = fc.sort_values(KEY + [DATE])
    fc["forecast_units"] = fc["forecast_units"].round(2)
    forecast_output = rename_output_keys(
        fc[output_key_columns() + [DATE, "forecast_units"]]
    )
    forecast_output.to_csv(out_path, sep="\t", index=False)
    print(f"\n[forecast] wrote {len(fc):,} rows ({horizon} days x "
          f"{df[KEY].drop_duplicates().shape[0]} series) -> {out_path}")
    if explain and explain_data is not None:
        ep = explain_path or (os.path.join(os.path.dirname(out_path), "forecast_explain.json")
                               if os.path.dirname(out_path) else "forecast_explain.json")
        with open(ep, "w") as fh:
            json.dump(explain_data, fh)
        print(f"[forecast] wrote per-day explainability -> {ep}")
    print("\nForecast sample:")
    print(forecast_output.head(10).to_string(index=False))
    print_model_weights(model, feats, os.path.join(os.path.dirname(out_path), "model_weights.tsv"))
    return forecast_output


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "client", "with_price.tsv"),
                    help="Shipment-level or pre-aggregated TSV "
                         "(defaults to data/client/with_price.tsv)")
    ap.add_argument("--outdir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"),
                    help="Directory for output files")
    ap.add_argument("--backtest-out", default="backtest_doc_pharma_2026.tsv",
                    help="Output filename (inside --outdir) for --train-end backtest TSV "
                         "(defaults to backtest_doc_pharma_2026.tsv)")
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON,
                    help="Forecast horizon in days")
    ap.add_argument("--backtest-days", type=int, default=DEFAULT_BACKTEST_DAYS,
                    help="Holdout window length for backtest")
    ap.add_argument("--no-price", action="store_true",
                    help="Ignore price/discount columns as features")
    ap.add_argument("--no-reduce-mem", action="store_true",
                    help="Keep float64/int64 feature columns (skip reduce_mem_usage downcasting)")
    ap.add_argument("--feature-cache-dir", default=FEATURE_CACHE_DIR,
                    help="Where the built (and downcast) feature frame is saved and reused")
    ap.add_argument("--no-feature-cache", action="store_true",
                    help="Always rebuild features; do not read or write the feature cache")
    ap.add_argument("--train-min-stock", type=float, default=None,
                    help="Leave SKU x site x days with available stock (inventory_start + inbound) "
                         "below this out of TRAINING (e.g. 1). Features and scoring use every day.")
    ap.add_argument("--train-stock-file", default=os.path.join(HERE, "data", "client", "inventory.tsv"),
                    help="Daily stock per site x SKU for --train-min-stock")
    ap.add_argument("--as-of", default=None,
                    help="Exclude shipment rows after this date and include zero-shipment "
                         "days through it (YYYY-MM-DD)")
    ap.add_argument("--start-date", default=None,
                    help="Exclude shipment rows before this date (YYYY-MM-DD)")
    ap.add_argument("--missing-empty-days", action="store_true",
                    help="Treat calendar days with zero shipments across ALL series "
                         "(data outages) as missing: excluded from training and scoring")
    ap.add_argument("--no-yearly-features", action="store_true",
                    help="Drop year-ago lags, yoy_ratio, month, weekofyear, dayofyear "
                         "(applied automatically when history < ~400 days)")
    ap.add_argument("--normalize-target", action="store_true",
                    help="Predict demand relative to each series' trailing 28-day mean "
                         "(scale-free; lets the model follow strong growth)")
    ap.add_argument("--refit-full", action="store_true",
                    help="In --train-end backtests, refit on train+validation after "
                         "early stopping (useful for short histories)")
    ap.add_argument("--holiday-detail", action="store_true",
                    help="Also add per-holiday-name and per-holiday-type one-hot flags")
    ap.add_argument("--no-holidays", action="store_true",
                    help="Exclude holiday calendar and holiday-interaction features")
    ap.add_argument("--holidays",
                    default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                         "data", "external", "holiday.tsv"),
                    help="Tab-separated holiday calendar with ship_day, holiday_name, "
                         "and holiday_type columns (defaults to data/external/holiday.tsv)")
    ap.add_argument("--paydays", action="store_true",
                    help="Add payday features: last working day of the month, working "
                         "days since it, days to month end")
    ap.add_argument("--long-weekends", action="store_true",
                    help="Add long-weekend features (runs of >= 3 days off = Sat/Sun + "
                         "--holidays dates, bridge days, working day before/after)")
    ap.add_argument("--momentum", action="store_true",
                    help="Add momentum ratios: rolling mean 7/28, 14/28 and 28/56 days")
    ap.add_argument("--pin-growth", action="store_true",
                    help="Add PIN-reach features from the raw input (active PINs, new PINs, "
                         "new share, growth), lagged 28 days so they never see the "
                         "forecast block. Needs --refresh-days 1..28 and --horizon <= 28.")
    ap.add_argument("--recency-halflife", type=float, default=None,
                    help="Down-weight old training rows: weight halves every N days of age")
    ap.add_argument("--stock", default=None,
                    help="stock_total_daily.tsv from build_inventory.py: adds out-of-stock "
                         "demand share and stock cover (days) as features, as of the end of "
                         "the previous day")
    ap.add_argument("--stock-future", choices=["hold", "zero"], default="hold",
                    help="Stock features on forecast days: hold the last known value "
                         "(default) or set the out-of-stock share to 0 (unconstrained demand)")
    ap.add_argument("--train-end", default=None,
                    help="Train on data <= this date, recursively backtest all "
                         "data after it (e.g. 2024-12-31 to backtest 2025). "
                         "When set, overrides the trailing --backtest-days mode.")
    ap.add_argument("--forecast-future", action="store_true",
                    help="Also refit on ALL data and forecast --horizon days beyond it")
    ap.add_argument("--refresh-days", type=int, default=0,
                    help="Rolling-origin re-seed cadence for --train-end backtest "
                         "(e.g. 28). 0 = single-shot recursive over the whole horizon.")
    ap.add_argument("--known-prices", action="store_true",
                    help="Feed actual test-period prices as a known promo calendar "
                         "during the --train-end backtest (instead of flat carry-forward).")
    ap.add_argument("--weather", default=None, nargs="+",
                    help="Path(s) to weather-like TSVs keyed by (postal_code, ship_day), joined "
                         "together (e.g. weather + AQI from fetch_aqi_india.py). Columns: temp_*, precip_mm, "
                         "is_hot, is_cold) to add as exogenous signals. See fetch_weather.py "
                         "(Japan) and fetch_weather_india.py (India).")
    ap.add_argument("--objective", default="tweedie", choices=["tweedie", "poisson"],
                    help="LightGBM loss (default tweedie, power 1.2; poisson = tweedie power 1.0)")
    ap.add_argument("--hot-temp", type=float, default=28.0,
                    help="Max-temperature threshold (C) for the derived heatwave flag "
                         "(3+ consecutive days at/above it). 28 suits Japan; use ~38 for India.")
    ap.add_argument("--future-prices", default=None,
                    help="Path to a TSV of known/planned price+discount rows for dates within "
                         "the --forecast-future horizon (ASIN/asin, postal_code, ship_day, and "
                         "avg_our_price and/or avg_discount_amt). Without this, the forward "
                         "forecast carries the last historical price/discount forward flat.")
    ap.add_argument("--weights", action="store_true",
                    help="Enable volume sample-weighting during training "
                         "(off by default; regressed WAPE on this data).")
    ap.add_argument("--monotone", action="store_true",
                    help="Enable monotone price/discount constraints "
                         "(off by default; regressed WAPE on this data).")
    ap.add_argument("--calibrate", action="store_true",
                    help="Rolling leakage-free bias correction: scale each "
                         "refresh block by the actual/forecast ratio of "
                         "already-realized blocks. Removes systematic volume bias.")
    ap.add_argument("--explain", action="store_true",
                    help="Also compute real per-feature contributions (LightGBM "
                         "pred_contrib, exact for tree ensembles) for each day of "
                         "the --forecast-future horizon, top 5 by |contribution| "
                         "per SKU x postal_code x day. Written to "
                         "forecast_explain.json alongside the forecast output. "
                         "Off by default — real added cost, and only applies to "
                         "the forward horizon, not the backtest.")
    ap.add_argument("--best-iter", type=int, default=None,
                    help="Skip backtesting (both --train-end and the trailing "
                         "default) and use this exact boosting-round count. For "
                         "a fast --forecast-future-only run (e.g. a dedicated "
                         "--explain pass) that reuses a prior run's best_iter "
                         "(see backtest_2025.meta.json's \"best_iter\" field) so "
                         "the refit-on-all-data model matches what that prior "
                         "run already produced, instead of drifting from an "
                         "independently-recomputed best_iter.")
    ap.add_argument("--ad-spend", default=None,
                    help="Path to a TSV of ad spend rows (ASIN/asin, postal_code, "
                         "ship_day, ad_spend_yen) — Amplify's real-money feedback "
                         "loop: ad spend becomes a known covariate the model trains "
                         "on and conditions the forward forecast on, the same "
                         "mechanism --future-prices already uses for planned price/ "
                         "discount (this merges rows for both historical AND forward "
                         "dates from the same file; historical rows with no match "
                         "get ad_spend_yen=0). Off by default: there is currently "
                         "ZERO historical ad-spend data (Amplify is brand new), so "
                         "the model can train with this but cannot yet learn a real "
                         "ad-spend effect — whether this feature should be default-on "
                         "is a dedicated future validation step once real campaign "
                         "history accumulates, same as --weights/--monotone's history.")
    ap.add_argument("--grain",
                    choices=["sku", "zip", "sku-zip", "sku-zip-site", "overall"],
                    default="sku-zip",
                    help="Forecast grain: sku (SKU x day), zip (postal x day, all SKUs; "
                         "lets --weather join per PIN), sku-zip (SKU x postal x day), "
                         "sku-zip-site (SKU x postal x site x day), or overall (day total).")
    ap.add_argument("--receipts-feat", default=None,
                    help="receipts.tsv (receipt_date, site_code, SKU, units_received): add "
                         "per-series receipt and stock-proxy features. Needs --grain sku-zip "
                         "with postal_code = site code (one series per SKU x site)")
    ap.add_argument("--receipts-mode", choices=["known", "past"], default="known",
                    help="known: test-period receipts are a known calendar (planned "
                         "inbound); past: no receipts assumed after each origin")
    ap.add_argument("--lag-prices", action="store_true",
                    help="Price/discount features from the last sale price known at the end of "
                         "the previous day; forecast days keep the last price before the origin")
    ap.add_argument("--inventory", choices=["snapshot", "asof", "sales", "flow", "forward"],
                    default=None,
                    help="Add start-of-day stock (inventory_units) as a feature (asof "
                         "needs --receipts-feat). snapshot: --inventory-file as is (LEAKS THE TARGET in "
                         "a backtest: it is counted back from 26 Nov 2026 by adding later "
                         "sales); asof: same method counted back from the stock at the cutoff; "
                         "sales: inventory_units column of a sales file (--inventory-file "
                         "with_price.tsv), carried forward between sale days (same leak); "
                         "flow: inventory_end_raw of --inventory-file (counted back from 26 Nov "
                         "with deliveries and sales, so it still knows later ones), plus stock "
                         "cover / stockout / restock features; forward: same features from "
                         "received - shipped to date (no leak)")
    ap.add_argument("--inventory-file", default="data/client/inventory.tsv",
                    help="date, site_code, SKU, inventory_end (used by --inventory snapshot)")
    ap.add_argument("--stock-proxy-actual", action="store_true",
                    help="DIAGNOSTIC, LEAKS THE TARGET: build stock_proxy in the test period "
                         "from actual shipments instead of the model's own forecasts")
    ap.add_argument("--densify-all", action="store_true",
                    help="Zero-fill every series from the first data day (not from its own first "
                         "sale). Series that first sell in the test period are then forecast too, "
                         "which tells the model in advance which series will exist")
    ap.add_argument("--force-yearly", action="store_true",
                    help="Keep yearly features (lag_364/365/371, ly_week_mean, yoy_ratio, "
                         "month, weekofyear, dayofyear) even when history is under ~400 days")
    ap.add_argument("--season-flags", action="store_true",
                    help="Add is_year_end_new_year (28 Dec - 5 Jan) and the Japan-only "
                         "is_golden_week / is_obon flags fixed at 0, as in the baseline run")
    ap.add_argument("--clusters", default=None,
                    help="build_clusters.py output (SKU, postal_code, form, demand_class, "
                         "cluster): add cluster labels and cluster-level demand features")
    ap.add_argument("--min-rounds", type=int, default=0,
                    help="If early stopping keeps fewer boosting rounds, retrain with this many")
    ap.add_argument("--far-lags", action="store_true",
                    help="Add lags 29-34 and rolling means rmean_{28,35,42}_{7,28} "
                         "(window ending 28/35/42 days back), as in the M5 LightGBM setup")
    args = ap.parse_args()
    global OBJECTIVE, USE_FAR
    OBJECTIVE = args.objective
    USE_FAR = args.far_lags
    global DENSIFY_ALL, FORCE_YEARLY, USE_SEASON
    DENSIFY_ALL = args.densify_all
    FORCE_YEARLY = args.force_yearly
    USE_SEASON = args.season_flags

    global KEY, USE_WEIGHTS, USE_MONOTONE, USE_HOLIDAYS, HOLIDAY_DETAIL, USE_YEARLY
    global MISSING_DAYS, NORMALIZE, REFIT_FULL
    KEY = {
        "sku": ["ASIN"],
        "zip": ["postal_code"],
        "sku-zip": ["ASIN", "postal_code"],
        "sku-zip-site": ["ASIN", "postal_code", "Site_Code"],
        "overall": [OVERALL_KEY],
    }[args.grain]
    USE_WEIGHTS = args.weights
    USE_MONOTONE = args.monotone
    USE_HOLIDAYS = not args.no_holidays
    HOLIDAY_DETAIL = args.holiday_detail
    NORMALIZE = args.normalize_target
    REFIT_FULL = args.refit_full
    USE_YEARLY = not args.no_yearly_features
    os.makedirs(args.outdir, exist_ok=True)
    global LAG_PRICE
    LAG_PRICE = args.lag_prices
    if LAG_PRICE and (args.no_price or args.known_prices or args.future_prices):
        raise SystemExit("--lag-prices cannot be combined with --no-price, --known-prices "
                         "or --future-prices")
    agg = load_and_aggregate(args.input, use_price=not args.no_price)
    print(f"[data] {args.input}: ship_day {agg[DATE].min().date()}..{agg[DATE].max().date()} "
          f"({agg[DATE].nunique()} days with shipments)")
    print(f"[config] grain={args.grain} key="
          f"{[display_column_name(column) for column in output_key_columns()] or ['overall']} "
          f"sample_weights={USE_WEIGHTS} "
          f"monotone={USE_MONOTONE} holidays={USE_HOLIDAYS}")
    global USE_MOMENTUM, PIN_DAILY, RECENCY_HALFLIFE
    USE_MOMENTUM = args.momentum
    RECENCY_HALFLIFE = args.recency_halflife
    if args.pin_growth:
        if args.train_end and not 1 <= args.refresh_days <= PIN_LAG:
            raise ValueError(f"--pin-growth needs --refresh-days 1..{PIN_LAG} with --train-end "
                             "(longer blocks would see PIN activity from the test period)")
        if args.horizon > PIN_LAG:
            raise ValueError(f"--pin-growth needs --horizon <= {PIN_LAG}")
        PIN_DAILY = build_pin_growth(
            args.input, pd.to_datetime(args.as_of).normalize() if args.as_of else None)
        print(f"[growth] PIN features {PIN_GROWTH_COLS} (lag {PIN_LAG}d)")
    global USE_PAYDAY, USE_LONG_WEEKEND
    USE_PAYDAY = args.paydays
    USE_LONG_WEEKEND = args.long_weekends
    # Long weekends need the holiday dates even when holiday features are off.
    holiday_calendar = (load_holiday_calendar(args.holidays)
                        if USE_HOLIDAYS or USE_PAYDAY or USE_LONG_WEEKEND else None)
    if holiday_calendar is not None:
        print(f"[holidays] loaded {len(holiday_calendar)} events "
              f"({holiday_calendar[DATE].min().date()}.."
              f"{holiday_calendar[DATE].max().date()}) from {args.holidays}")
    start_date = pd.to_datetime(args.start_date).normalize() if args.start_date else None
    as_of = pd.to_datetime(args.as_of).normalize() if args.as_of else None
    if start_date is not None and as_of is not None and start_date > as_of:
        raise ValueError("--start-date must be on or before --as-of")
    if start_date is not None or as_of is not None:
        price_cols = agg.attrs.get("price_cols", [])
        before = len(agg)
        date_mask = pd.Series(True, index=agg.index)
        if start_date is not None:
            date_mask &= agg[DATE] >= start_date
        if as_of is not None:
            date_mask &= agg[DATE] <= as_of
        agg = agg.loc[date_mask].copy()
        agg.attrs["price_cols"] = price_cols
        if agg.empty:
            raise ValueError("The requested --start-date/--as-of range leaves no shipment rows")
        print(f"[data] range {agg[DATE].min().date()}..{agg[DATE].max().date()} "
              f"excluded {before - len(agg):,} out-of-range rows")
    span_days = (agg[DATE].max() - agg[DATE].min()).days + 1
    min_yearly_span = max(YEAR_LAGS) + max(ROLL_WINDOWS)
    if USE_YEARLY and span_days < min_yearly_span and FORCE_YEARLY:
        print(f"[config] history spans only {span_days} days (< {min_yearly_span}); "
              f"yearly features kept on (--force-yearly): year-ago lags are mostly empty")
    elif USE_YEARLY and span_days < min_yearly_span:
        USE_YEARLY = False
        print(f"[config] history spans only {span_days} days (< {min_yearly_span}): "
              f"yearly features (year-ago lags, yoy_ratio, month, weekofyear, "
              f"dayofyear) disabled automatically")
    dense = densify(agg, end_date=as_of)
    if args.missing_empty_days:
        all_days = pd.date_range(agg[DATE].min(), dense[DATE].max(), freq="D")
        empty = all_days.difference(pd.DatetimeIndex(agg[DATE].unique()))
        MISSING_DAYS = set(empty)
        saved_attrs = dict(dense.attrs)
        dense.loc[dense[DATE].isin(MISSING_DAYS), TARGET] = np.nan
        dense.attrs.update(saved_attrs)
        print(f"[missing] {len(empty)} empty day(s) set to NaN target: "
              f"{[str(d.date()) for d in empty]}")

    # Merge weather (exogenous, known by postal_code x day) if provided.
    weather_cols = []
    if args.weather:
        wx = None
        for path in args.weather:
            part = pd.read_csv(path, sep="\t", dtype={"postal_code": "string"})
            part["postal_code"] = part["postal_code"].str.strip()
            part["ship_day"] = pd.to_datetime(part["ship_day"]).dt.normalize()
            wx = part if wx is None else wx.merge(part, on=["postal_code", "ship_day"],
                                                  how="outer")
        wx[DATE] = pd.to_datetime(wx["ship_day"]).dt.normalize()
        wx = wx.sort_values(["postal_code", DATE])

        # Derived temperature signals (functions of known weather only, so they
        # remain valid "known" covariates during the recursive forecast).
        if "temp_max" in wx.columns:
            g = wx.groupby("postal_code", sort=False)["temp_max"]
            wx["temp_max_roll7"] = g.transform(lambda s: s.rolling(7, min_periods=1).mean())
            wx["temp_max_lag1"] = g.shift(1)
            # Sustained heat: 3+ consecutive days at/above --hot-temp.
            hot = (wx["temp_max"] >= args.hot_temp).astype("float")
            hot3 = hot.groupby(wx["postal_code"]).transform(
                lambda s: s.rolling(3, min_periods=3).sum())
            wx["heatwave"] = (hot3 >= 3).fillna(False).astype("int8")
        if {"temp_max", "temp_min"}.issubset(wx.columns):
            wx["temp_range"] = wx["temp_max"] - wx["temp_min"]

        weather_cols = [c for c in wx.columns if c not in ("postal_code", "ship_day", DATE)]
        price_cols_saved = dense.attrs.get("price_cols", [])
        origin_saved = dense.attrs.get("origin", dense[DATE].min())
        if "postal_code" in KEY:
            dense = dense.merge(wx[["postal_code", DATE] + weather_cols],
                                on=["postal_code", DATE], how="left")
        else:
            wx_day = wx.groupby(DATE, as_index=False)[weather_cols].mean()
            dense = dense.merge(wx_day, on=DATE, how="left")
        dense.attrs["price_cols"] = price_cols_saved
        dense.attrs["origin"] = origin_saved
        dense.attrs["weather_cols"] = weather_cols
        miss = 100 * dense[weather_cols[0]].isna().mean()
        print(f"[weather] merged {len(weather_cols)} signals "
              f"({weather_cols}); {miss:.1f}% rows missing weather")

    # Merge stock features (by day; previous day's end-of-day values).
    if args.stock:
        global STOCK_COLS, STOCK_FUTURE
        STOCK_FUTURE = args.stock_future
        st = pd.read_csv(args.stock, sep="	", parse_dates=[DATE])
        st = st.set_index(DATE)[STOCK_FEATURES].sort_index()
        st = st.reindex(pd.date_range(st.index.min(), st.index.max())).shift(1)
        st["stock_cover_days"] = st["stock_cover_days"].clip(upper=365)
        st.index.name = DATE
        saved = dict(dense.attrs)
        dense = dense.merge(st.reset_index(), on=DATE, how="left")
        dense.attrs.update(saved)
        STOCK_COLS = list(STOCK_FEATURES)
        print(f"[stock] merged {STOCK_COLS} from {args.stock} (future: {STOCK_FUTURE})")

    # Merge ad spend (exogenous, known by ASIN x postal_code x day) if
    # provided — opt-in, reuses the exact same "exogenous calendar merged
    # onto dense, becomes a real feature via price_cols" mechanism as
    # weather/price above (feature_columns() just unions price_cols +
    # weather_cols, so appending here is the only change needed — no new
    # plumbing in feature_columns() or recursive_forecast()'s calendar
    # threading). See the --ad-spend argparse help for why this is
    # deliberately opt-in: there is currently ZERO historical ad-spend data
    # (Amplify is brand new), so every historical row's left-join miss
    # fills to 0 below — real, not missing, but with no variation for the
    # model to learn a genuine ad-spend effect from yet.
    ad_spend_cal = None
    if args.ad_spend:
        ad_spend_cal = load_ad_spend_calendar(args.ad_spend)
        price_cols_saved = dense.attrs.get("price_cols", [])
        weather_cols_saved = weather_cols
        origin_saved = dense.attrs.get("origin", dense[DATE].min())
        dense = dense.merge(ad_spend_cal, on=KEY + [DATE], how="left")
        dense["ad_spend_yen"] = dense["ad_spend_yen"].fillna(0.0)
        dense.attrs["price_cols"] = price_cols_saved + ["ad_spend_yen"]
        dense.attrs["weather_cols"] = weather_cols_saved
        dense.attrs["origin"] = origin_saved
        nonzero = int((dense["ad_spend_yen"] > 0).sum())
        print(f"[ad-spend] merged ad_spend_yen ({nonzero:,}/{len(dense):,} rows non-zero) "
              f"from {args.ad_spend}")

    global USE_REC, REC_MODE, MIN_ROUNDS, REC_SHIP_ACTUAL
    planned_receipts = None
    MIN_ROUNDS = args.min_rounds
    REC_SHIP_ACTUAL = args.stock_proxy_actual
    if args.receipts_feat:
        if KEY != ["ASIN", "postal_code"]:
            raise SystemExit("--receipts-feat needs --grain sku-zip with postal_code = site code")
        USE_REC, REC_MODE = True, args.receipts_mode
        rc = pd.read_csv(args.receipts_feat, sep="\t", dtype=str)
        rc = pd.DataFrame({"ASIN": rc["SKU"].str.strip(), "postal_code": rc["site_code"].str.strip(),
                           DATE: pd.to_datetime(rc["receipt_date"]),
                           "rec": pd.to_numeric(rc["units_received"], errors="coerce")})
        rc = rc.groupby(["ASIN", "postal_code", DATE], as_index=False)["rec"].sum()
        saved = dict(dense.attrs)
        for c in KEY:
            dense[c] = dense[c].astype("string")
        dense = dense.merge(rc, on=["ASIN", "postal_code", DATE], how="left")
        dense["rec"] = dense["rec"].fillna(0.0)
        dense = dense.sort_values(KEY + [DATE]).reset_index(drop=True)
        # Receipts before a series' first day count toward its cumulative total.
        first = dense.groupby(KEY)[DATE].min().rename("first").reset_index()
        pre = rc.merge(first, on=KEY)
        pre = (pre[pre[DATE] < pre["first"]].groupby(KEY)["rec"].sum()
               .rename("pre").reset_index())
        dense = dense.merge(pre, on=KEY, how="left")
        keys = [dense[c] for c in KEY]
        dense["rec_cum"] = dense["rec"].groupby(keys, sort=False).cumsum() + dense["pre"].fillna(0.0)
        dense["ship_cum"] = dense[TARGET].fillna(0.0).groupby(keys, sort=False).cumsum()
        dense = dense.drop(columns=["pre"])
        dense.attrs.update(saved)
        print(f"[receipts] {rc['rec'].sum():,.0f} units received; "
              f"{(dense['rec'] > 0).sum():,} series-days with receipts (mode: {REC_MODE})")
        if REC_MODE == "known" and (args.forecast_future or not args.train_end):
            planned_receipts = planned_receipts_calendar(rc, dense, args.horizon)
            units = 0 if planned_receipts is None else planned_receipts["rec"].sum()
            print(f"[receipts] {units:,.0f} units planned in the {args.horizon}-day horizon"
                  + ("" if units else " - WARNING: no planned deliveries, so the forecast "
                                      "assumes none arrive"))

    global USE_INV, INV_FLOW
    if args.inventory:
        if KEY != ["ASIN", "postal_code"]:
            raise SystemExit("--inventory needs --grain sku-zip with postal_code = site code")
        if args.inventory in ("asof", "flow", "forward") and not USE_REC:
            raise SystemExit(f"--inventory {args.inventory} needs --receipts-feat")
        INV_FLOW = args.inventory in ("flow", "forward")
        USE_INV = True
        saved = dict(dense.attrs)
        for c in KEY:
            dense[c] = dense[c].astype("string")
        if args.inventory == "asof":
            cutoff = args.train_end or dense[DATE].max()
            dense["inv_end"] = asof_inventory_end(dense, cutoff)
        elif args.inventory == "forward":
            dense["inv_end"] = dense["rec_cum"] - dense["ship_cum"]
        elif args.inventory == "sales":
            # The column exists only on sale rows: stock left after a sale day is carried
            # forward to the next one. Empty until the series' first sale.
            iv = pd.read_csv(args.inventory_file, sep="\t",
                             dtype={"SKU": "string", "Site_Code": "string"},
                             usecols=["ship_day", "Site_Code", "SKU", "inventory_units"])
            iv = pd.DataFrame({"ASIN": iv["SKU"].str.strip(),
                               "postal_code": iv["Site_Code"].str.strip(),
                               DATE: pd.to_datetime(iv["ship_day"]),
                               "_start": iv["inventory_units"].astype(float)})
            per_day = iv.groupby(KEY + [DATE])["_start"]
            if per_day.nunique().max() > 1:
                raise ValueError("inventory_units differs within one SKU x site x day")
            dense = dense.merge(per_day.first().reset_index(), on=KEY + [DATE], how="left",
                                validate="one_to_one").sort_values(KEY + [DATE])
            dense["inv_end"] = ((dense["_start"] - dense[TARGET]).clip(lower=0)
                                .groupby([dense[c] for c in KEY]).ffill())
            dense = dense.drop(columns="_start").reset_index(drop=True)
        else:
            end_col = "inventory_end_raw" if INV_FLOW else "inventory_end"
            iv = pd.read_csv(args.inventory_file, sep="\t",
                             dtype={"SKU": "string", "site_code": "string"},
                             usecols=["date", "site_code", "SKU", end_col])
            iv = pd.DataFrame({"ASIN": iv["SKU"].str.strip(),
                               "postal_code": iv["site_code"].str.strip(),
                               DATE: pd.to_datetime(iv["date"]),
                               "inv_end": iv[end_col].astype(float)})
            dense = dense.merge(iv, on=KEY + [DATE], how="left", validate="one_to_one")
            if INV_FLOW:
                dense = dense.sort_values(KEY + [DATE]).reset_index(drop=True)
                step = dense["inv_end"].groupby([dense[c] for c in KEY]).diff()
                off = (step - (dense["rec"] - dense[TARGET].fillna(0.0))).abs() > 0.01
                print(f"[inventory] {int(off.sum()):,} series-days where the stock change differs "
                      f"from received - shipped")
        dense.attrs.update(saved)
        print(f"[inventory] mode {args.inventory}: {dense['inv_end'].isna().mean():.1%} rows "
              f"without a value"
              + (" | WARNING: counted back from the 26 Nov 2026 snapshot, so it contains "
                 "test-period sales" if args.inventory not in ("asof", "forward") and args.train_end else ""))

    global USE_CLUSTERS
    if args.clusters:
        cl = pd.read_csv(args.clusters, sep="\t", dtype=str)
        cl = cl.rename(columns={"SKU": "ASIN"})[["ASIN", "postal_code"] + CLUSTER_COLS]
        saved = dict(dense.attrs)
        for c in KEY:
            dense[c] = dense[c].astype("string")
        dense = dense.merge(cl.astype({"ASIN": "string", "postal_code": "string"}),
                            on=["ASIN", "postal_code"], how="left")
        for c in CLUSTER_COLS:
            dense[c] = dense[c].fillna("unknown")
        dense.attrs.update(saved)
        USE_CLUSTERS = True
        print(f"[clusters] {dense['cluster'].nunique()} clusters merged from {args.clusters}")

    global STOCKOUT_IDX
    if args.train_min_stock is not None:
        STOCKOUT_IDX = load_stockout_index(args.train_stock_file, args.train_min_stock)
    cache_path = None if args.no_feature_cache else feature_cache_path(args)
    if cache_path and os.path.exists(cache_path):
        feat_df = pd.read_pickle(cache_path)
        print(f"[cache] loaded features from {cache_path} ({len(feat_df):,} rows)")
    else:
        feat_df = add_features(dense, holiday_calendar=holiday_calendar)
        # Preserve metadata that pandas drops across operations.
        feat_df.attrs["price_cols"] = dense.attrs.get("price_cols", [])
        feat_df.attrs["weather_cols"] = weather_cols
        feat_df.attrs["origin"] = dense.attrs.get("origin", dense[DATE].min())
        if not args.no_reduce_mem:
            # Columns the recursive forecast writes back into stay float64 (exact feedback).
            feat_df = reduce_mem_usage(feat_df, exclude=[TARGET, "ship_cum", "inv_end"])
        if cache_path:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tmp = cache_path + ".tmp"
            feat_df.to_pickle(tmp)
            os.replace(tmp, cache_path)
            print(f"[cache] saved features to {cache_path}")
    feats = feature_columns(feat_df)
    print(f"[features] {len(feats)} features: "
          f"{[display_column_name(feature) for feature in feats]}")

    if args.best_iter is not None:
        best_iter = args.best_iter
        print(f"[config] skipping backtest — using given --best-iter {best_iter}")
    elif args.train_end:
        bt_path = os.path.join(args.outdir, args.backtest_out)
        best_iter = backtest_period(feat_df, feats, args.train_end, bt_path,
                                    refresh_days=args.refresh_days,
                                    known_prices=args.known_prices,
                                    calibrate=args.calibrate,
                                    holiday_calendar=holiday_calendar)
    else:
        best_iter = backtest_trailing(feat_df, feats, args.backtest_days)

    if args.forecast_future or not args.train_end:
        future_price_cal = None
        if args.future_prices:
            future_price_cal = pd.read_csv(args.future_prices, sep="\t",
                                           dtype={"asin": "string", "postal_code": "string",
                                                  "ASIN": "string", "site_code": "string",
                                                  "Site_Code": "string"})
            future_price_cal.columns = [c.strip() for c in future_price_cal.columns]
            if "asin" in future_price_cal.columns and "ASIN" not in future_price_cal.columns:
                future_price_cal = future_price_cal.rename(columns={"asin": "ASIN"})
            if "site_code" in future_price_cal.columns and "Site_Code" not in future_price_cal.columns:
                future_price_cal = future_price_cal.rename(columns={"site_code": "Site_Code"})
            future_price_cal[DATE] = pd.to_datetime(future_price_cal[DATE], errors="coerce").dt.normalize()
            missing_keys = [column for column in output_key_columns()
                            if column not in future_price_cal.columns]
            if missing_keys:
                raise ValueError(f"--future-prices input is missing grain columns: {missing_keys}")
            for c in output_key_columns():
                future_price_cal[c] = future_price_cal[c].astype("string").str.strip()
            if OVERALL_KEY in KEY:
                future_price_cal[OVERALL_KEY] = "overall"
            for c in ("avg_our_price", "avg_discount_amt"):
                if c in future_price_cal.columns:
                    future_price_cal[c] = pd.to_numeric(future_price_cal[c], errors="coerce")
            future_price_cal = future_price_cal.dropna(subset=[DATE] + KEY, how="any")
            price_columns = [c for c in ("avg_our_price", "avg_discount_amt")
                             if c in future_price_cal.columns]
            if OVERALL_KEY in KEY and price_columns:
                future_price_cal = future_price_cal.groupby(
                    KEY + [DATE], as_index=False)[price_columns].mean()
            print(f"[future-prices] loaded {len(future_price_cal):,} planned price/discount rows "
                  f"from {args.future_prices}")

        # Same calendar already parsed above for the historical merge — reused
        # here (not reparsed) as the forward-looking half of the ad-spend
        # feedback loop, via the SAME price_calendar mechanism --future-prices
        # uses (recursive_forecast() only cares that the column is in
        # exog_cols, confirmed covariate-agnostic — never price-specific).
        if ad_spend_cal is not None:
            if future_price_cal is None:
                future_price_cal = ad_spend_cal
            else:
                future_price_cal = future_price_cal.merge(ad_spend_cal, on=KEY + [DATE], how="outer")

        out_path = os.path.join(args.outdir, "forecast_output.tsv")
        forecast_future(feat_df, feats, args.horizon, best_iter, out_path,
                        price_calendar=future_price_cal, explain=args.explain,
                        calibrate=args.calibrate,
                        holiday_calendar=holiday_calendar,
                        receipts_calendar=planned_receipts)


if __name__ == "__main__":
    main()
