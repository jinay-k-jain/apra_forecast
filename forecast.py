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

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
KEY = ["ASIN", "postal_code"]
OVERALL_KEY = "__overall"
TARGET = "shipment_units"
DATE = "ship_day"
PRODUCT_ID_OUTPUT_NAME = "ASIN"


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
DEFAULT_HORIZON = 28          # days to forecast forward
DEFAULT_BACKTEST_DAYS = 28    # length of the holdout window

# Holiday / calendar features derived from the India holiday TSV.
HOLIDAY_COLS = ["is_holiday", "is_holiday_eve", "is_holiday_next",
                "days_to_holiday", "days_from_holiday"]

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
        series_idx = pd.date_range(g[DATE].min(), end, freq="D", name=DATE)
        g = g.set_index(DATE).reindex(series_idx)
        g[TARGET] = g[TARGET].fillna(0.0)
        for col, val in zip(KEY, key_vals):
            g[col] = val
        if price_cols:
            # Price persists on no-ship days; forward/back fill then default.
            g[price_cols] = g[price_cols].ffill().bfill()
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

    # --- Peak-anticipation features --------------------------------------- #
    # Target the high-demand days the model under-forecasts. Drop any stale
    # copies first so re-running on a feature frame stays clean.
    df = df.drop(columns=[c for c in PEAK_COLS if c in df.columns])
    # Demand burstiness: recent 7-day peak relative to 28-day level.
    df["burstiness"] = (df["roll_max_7"] + 1.0) / (df["roll_mean_28"] + 1.0)
    if {"avg_discount_amt", "avg_our_price"}.issubset(df.columns):
        disc = df["avg_discount_amt"].fillna(0.0)
        price = df["avg_our_price"].astype(float)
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
        + [c for c in PEAK_COLS
           if c in df.columns and (USE_HOLIDAYS or c != "promo_x_holiday_eve")]
        + output_key_columns()
        + price_cols
        + weather_cols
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
LEVEL_PREFIXES = ("lag_", "roll_mean_", "roll_std_", "roll_max_", "ly_week_mean")
# Days with no shipments at all in any series (data outages) — their target
# is set to NaN: excluded from training labels and from backtest scoring.
MISSING_DAYS: set = set()


def trainable_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rows usable as training labels: known target and >= max(LAGS) days of
    series history (replaces a lag_28-notna filter, which would also drop
    every row whose lag window touches a missing/outage day)."""
    first = df.groupby(KEY, sort=False)[DATE].transform("min")
    age = (df[DATE] - first).dt.days
    return df[df[TARGET].notna() & (age >= max(LAGS))]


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
    w = np.sqrt(series_mean.to_numpy() + 1e-6)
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


def train_lgb(train_df, feats, valid_df=None, num_boost_round=1500):
    monotone = _monotone_constraints(feats) if USE_MONOTONE else None
    weights = _sample_weights(train_df) if USE_WEIGHTS else None
    label = train_df[TARGET]
    if NORMALIZE:
        label = label / train_df["scale"]
        weights = train_df["scale"].to_numpy() * (1.0 if weights is None else weights)
    dtrain = lgb.Dataset(train_df[feats], label=label,
                         weight=weights,
                         categorical_feature=output_key_columns(),
                         free_raw_data=False)
    callbacks = [lgb.log_evaluation(period=0)]
    valid_sets = [dtrain]
    if valid_df is not None:
        vweights = _sample_weights(valid_df) if USE_WEIGHTS else None
        vlabel = valid_df[TARGET]
        if NORMALIZE:
            vlabel = vlabel / valid_df["scale"]
            vweights = valid_df["scale"].to_numpy() * (1.0 if vweights is None else vweights)
        dvalid = lgb.Dataset(valid_df[feats], label=vlabel,
                             weight=vweights,
                             reference=dtrain,
                             categorical_feature=output_key_columns(),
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
    return (max(LAGS + YEAR_LAGS) if USE_YEARLY else max(LAGS)) + max(ROLL_WINDOWS) + 5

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
    exog_cols = price_cols + weather_cols
    origin = dense_history.attrs.get("origin", dense_history[DATE].min())
    keys = dense_history[KEY].drop_duplicates().reset_index(drop=True)
    explain_out = {} if explain else None

    # Seed the working buffer with the tail of real history before start_day.
    buf = dense_history[dense_history[DATE] >= start_day - pd.Timedelta(days=buffer_days())].copy()

    # Fallback for future rows: last-known exog value per series (carry forward).
    if exog_cols and future_price is None:
        future_price = (dense_history.sort_values(DATE).groupby(KEY)[exog_cols]
                        .last().to_dict("index"))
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
def forecast_future(df, feats, horizon, best_iter, out_path, price_calendar=None,
                    explain=False, explain_path=None, calibrate=False,
                    holiday_calendar=None):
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
    args = ap.parse_args()
    global OBJECTIVE
    OBJECTIVE = args.objective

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
    agg = load_and_aggregate(args.input, use_price=not args.no_price)
    print(f"[data] {args.input}: ship_day {agg[DATE].min().date()}..{agg[DATE].max().date()} "
          f"({agg[DATE].nunique()} days with shipments)")
    print(f"[config] grain={args.grain} key="
          f"{[display_column_name(column) for column in output_key_columns()] or ['overall']} "
          f"sample_weights={USE_WEIGHTS} "
          f"monotone={USE_MONOTONE} holidays={USE_HOLIDAYS}")
    holiday_calendar = load_holiday_calendar(args.holidays) if USE_HOLIDAYS else None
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
    if USE_YEARLY and span_days < min_yearly_span:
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

    feat_df = add_features(dense, holiday_calendar=holiday_calendar)
    # Preserve metadata that pandas drops across operations.
    feat_df.attrs["price_cols"] = dense.attrs.get("price_cols", [])
    feat_df.attrs["weather_cols"] = weather_cols
    feat_df.attrs["origin"] = dense.attrs.get("origin", dense[DATE].min())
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
                        holiday_calendar=holiday_calendar)


if __name__ == "__main__":
    main()
