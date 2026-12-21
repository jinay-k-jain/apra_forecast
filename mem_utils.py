"""Shrink a DataFrame's memory by downcasting numeric columns.

Adapted from the common Kaggle `reduce_mem_usage` helper, with fixes for this pipeline:
  * only plain numpy int/float columns are touched; datetime, string, bool, category and
    nullable extension dtypes are left alone (the original crashed on datetime/string);
  * floats go no lower than float32. float16 keeps ~3 significant digits and is exact for
    integers only up to 2048, which corrupts unit sums/lags, and LightGBM rejects it;
  * NaN-only columns are skipped (min/max are NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

_INT_TYPES = (np.int8, np.int16, np.int32, np.int64)


def reduce_mem_usage(df: pd.DataFrame, category: bool = False, verbose: bool = True,
                     exclude: list[str] | None = None) -> pd.DataFrame:
    """Downcast numeric columns in place and return df.

    category=True turns object/string columns into pandas categoricals (off by default:
    the pipeline merges and compares key columns as strings).
    """
    exclude = set(exclude or [])
    attrs = dict(df.attrs)
    start_mem = df.memory_usage(deep=True).sum() / 1024 ** 2

    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        dtype = s.dtype
        if isinstance(dtype, np.dtype) and dtype.kind in "iu":
            c_min, c_max = s.min(), s.max()
            if pd.isna(c_min):
                continue
            for t in _INT_TYPES:
                info = np.iinfo(t)
                if info.min <= c_min and c_max <= info.max:
                    if t != dtype:
                        df[col] = s.astype(t)
                    break
        elif isinstance(dtype, np.dtype) and dtype.kind == "f":
            if dtype == np.float64:
                finite = s[np.isfinite(s)]
                if finite.empty or finite.abs().max() < np.finfo(np.float32).max:
                    df[col] = s.astype(np.float32)
        elif category and (dtype == object or isinstance(dtype, pd.StringDtype)):
            df[col] = s.astype("category")

    df.attrs.update(attrs)
    if verbose:
        end_mem = df.memory_usage(deep=True).sum() / 1024 ** 2
        pct = 100 * (start_mem - end_mem) / start_mem if start_mem else 0.0
        print(f"[mem] {start_mem:,.1f} MB -> {end_mem:,.1f} MB ({pct:.1f}% smaller)")
    return df
