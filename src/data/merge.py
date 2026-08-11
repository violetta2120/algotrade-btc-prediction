"""
merge.py
────────
Merge all raw data sources into a single analysis-ready DataFrame.

Exports
-------
merge_all_sources(price_df, intraday_4h_df, macro_df, fng_df,
                  trends_df, onchain_df, ffill_limit, max_missing_pct)
    -> pd.DataFrame

validate_dataset(df) -> dict
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    """Strip timezone and time component from index, set name to 'date'."""
    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    df.index.name = "date"
    return df


def merge_all_sources(
    price_df: pd.DataFrame,
    intraday_4h_df: Optional[pd.DataFrame] = None,
    macro_df: Optional[pd.DataFrame] = None,
    fng_df: Optional[pd.DataFrame] = None,
    trends_df: Optional[pd.DataFrame] = None,
    onchain_df: Optional[pd.DataFrame] = None,
    ffill_limit: int = 7,
    max_missing_pct: float = 0.30,
) -> pd.DataFrame:
    """
    Left-join all data sources onto the BTC daily price index.

    Merge strategy
    --------------
    - Anchor: BTC daily OHLCV from Binance (all rows, no filtering)
    - All other sources joined on the BTC date index (left join)
    - Forward-fill up to `ffill_limit` days after join to cover:
        * Weekends (macro markets closed)
        * Delayed on-chain reporting (some metrics lag 1–2 days)
        * Weekly Google Trends resolution
    - Columns exceeding `max_missing_pct` missing are dropped
      (they add noise without contributing information)

    Parameters
    ----------
    price_df : pd.DataFrame
        Daily OHLCV from Binance — the anchor dataset.
    intraday_4h_df : pd.DataFrame, optional
        Aggregated 4H → daily intraday features.
    macro_df : pd.DataFrame, optional
        Traditional market data (S&P 500, Gold, DXY, VIX, yield).
    fng_df : pd.DataFrame, optional
        Fear & Greed Index.
    trends_df : pd.DataFrame, optional
        Google Trends interest.
    onchain_df : pd.DataFrame, optional
        CoinMetrics on-chain metrics.
    ffill_limit : int
        Max consecutive days to forward-fill after join.
    max_missing_pct : float
        Columns with more than this fraction missing are dropped.

    Returns
    -------
    pd.DataFrame
        Merged raw dataset with all numeric features, no object columns
        except fng_class (which is kept for reference but not used in models).
    """
    # Anchor
    merged = _normalize_index(price_df)
    logger.info("Anchor: BTC daily OHLCV — %d rows × %d cols", *merged.shape)

    # Sources to join
    sources = [
        ("4H intraday",   intraday_4h_df),
        ("Macro",         macro_df),
        ("Fear & Greed",  fng_df),
        ("Google Trends", trends_df),
        ("On-Chain",      onchain_df),
    ]

    for name, df in sources:
        if df is None or df.empty:
            logger.warning("  ⚠  %s: skipped (None or empty)", name)
            continue

        df_norm = _normalize_index(df)

        # Drop non-numeric columns before join (keep fng_class separately)
        obj_cols = df_norm.select_dtypes(include="object").columns.tolist()
        if obj_cols:
            logger.debug("  %s: dropping object columns %s", name, obj_cols)
            df_norm = df_norm.drop(columns=obj_cols)

        before = merged.shape[1]
        merged = merged.join(df_norm, how="left")
        added  = merged.shape[1] - before
        logger.info("  ✅ %-14s +%d columns", name, added)

    # Also preserve fng_class as a string column (reference only)
    if fng_df is not None and not fng_df.empty and "fng_class" in fng_df.columns:
        fng_str = _normalize_index(fng_df)[["fng_class"]]
        merged = merged.join(fng_str, how="left")

    # Forward-fill after join
    numeric_cols = merged.select_dtypes(include=[np.number]).columns
    merged[numeric_cols] = merged[numeric_cols].ffill(limit=ffill_limit)

    # Drop columns with too many missing values
    missing_frac = merged[numeric_cols].isnull().mean()
    drop_cols = missing_frac[missing_frac > max_missing_pct].index.tolist()
    if drop_cols:
        merged = merged.drop(columns=drop_cols)
        logger.warning(
            "Dropped %d columns (>%.0f%% missing): %s",
            len(drop_cols), max_missing_pct * 100, drop_cols,
        )

    logger.info(
        "✅ Merged: %d rows × %d cols | %s → %s",
        merged.shape[0], merged.shape[1],
        merged.index[0].date(), merged.index[-1].date(),
    )
    return merged


def validate_dataset(df: pd.DataFrame) -> dict:
    """
    Run data quality checks and return a summary report.

    Checks
    ------
    1. Date continuity — no gaps in daily index
    2. Missing values — per-column fraction
    3. BTC price sanity — no zeros or negatives
    4. Duplicate index entries
    5. Constant columns — zero variance (useless for models)

    Parameters
    ----------
    df : pd.DataFrame
        Merged raw dataset.

    Returns
    -------
    dict
        Keys: n_rows, n_cols, date_start, date_end, missing_dates,
              missing_value_pct (Series), zero_prices, dup_index,
              constant_cols, passed (bool).
    """
    logger.info("=" * 55)
    logger.info("DATA VALIDATION REPORT")
    logger.info("=" * 55)

    report: dict = {}

    # Shape
    report["n_rows"], report["n_cols"] = df.shape
    report["date_start"] = df.index[0].date()
    report["date_end"]   = df.index[-1].date()
    logger.info("Shape     : %d rows × %d cols", report["n_rows"], report["n_cols"])
    logger.info("Date range: %s → %s", report["date_start"], report["date_end"])

    # Date continuity
    expected = pd.date_range(df.index[0], df.index[-1], freq="D")
    missing_dates = expected.difference(df.index).tolist()
    report["missing_dates"] = missing_dates
    if missing_dates:
        logger.warning("⚠  %d missing dates (first 5: %s)", len(missing_dates), missing_dates[:5])
    else:
        logger.info("✅ Date index continuous — no gaps")

    # Duplicate index
    dups = df.index.duplicated().sum()
    report["dup_index"] = int(dups)
    if dups:
        logger.warning("⚠  %d duplicate index entries", dups)
    else:
        logger.info("✅ No duplicate index entries")

    # Missing values
    numeric_df = df.select_dtypes(include=[np.number])
    missing_pct = (numeric_df.isnull().mean() * 100).round(2)
    report["missing_value_pct"] = missing_pct
    bad_cols = missing_pct[missing_pct > 5].sort_values(ascending=False)
    if bad_cols.empty:
        logger.info("✅ No numeric columns with >5%% missing")
    else:
        logger.warning("⚠  Columns with >5%% missing:\n%s", bad_cols.to_string())

    # BTC price sanity
    zero_prices = int((df["close"] <= 0).sum()) if "close" in df.columns else 0
    report["zero_prices"] = zero_prices
    logger.info("BTC close range: $%.0f – $%.0f | zeros: %d",
                df["close"].min(), df["close"].max(), zero_prices)

    # Constant columns
    const_cols = [c for c in numeric_df.columns if numeric_df[c].nunique() <= 1]
    report["constant_cols"] = const_cols
    if const_cols:
        logger.warning("⚠  Constant columns (zero variance): %s", const_cols)
    else:
        logger.info("✅ No constant columns")

    # Overall pass/fail
    passed = (
        len(missing_dates) == 0
        and dups == 0
        and zero_prices == 0
        and len(const_cols) == 0
        and (missing_pct > 30).sum() == 0
    )
    report["passed"] = passed
    logger.info("=" * 55)
    logger.info("VALIDATION %s", "PASSED ✅" if passed else "FAILED ❌ — review warnings above")
    logger.info("=" * 55)

    return report
