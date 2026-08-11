"""
fetch_price.py
──────────────
Fetch Bitcoin OHLCV data from Binance via ccxt.

Exports
-------
fetch_binance_ohlcv(symbol, timeframe, start_date, save_path) -> pd.DataFrame
aggregate_4h_to_daily(df_4h) -> pd.DataFrame
"""

import time
import logging
from pathlib import Path

import ccxt
import pandas as pd

logger = logging.getLogger(__name__)


def fetch_binance_ohlcv(
    symbol: str = "BTC/USDT",
    timeframe: str = "1d",
    start_date: str = "2019-01-01",
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Fetch complete OHLCV history from Binance with automatic pagination.

    Uses the public REST API — no API key required.

    Parameters
    ----------
    symbol : str
        Binance trading pair, e.g. "BTC/USDT".
    timeframe : str
        Candle interval: "1d", "4h", "1h", "15m", etc.
    start_date : str
        ISO date string "YYYY-MM-DD".
    save_path : str or Path, optional
        If provided, saves the result as CSV at this path.

    Returns
    -------
    pd.DataFrame
        Columns: open, high, low, close, volume
        Index:   UTC datetime (timezone-aware)
    """
    exchange = ccxt.binance({"enableRateLimit": True})
    start_ts = exchange.parse8601(f"{start_date}T00:00:00Z")
    all_ohlcv = []

    logger.info("Fetching %s [%s] from %s ...", symbol, timeframe, start_date)

    while True:
        try:
            batch = exchange.fetch_ohlcv(
                symbol, timeframe, since=start_ts, limit=1000
            )
            if not batch:
                break

            all_ohlcv.extend(batch)
            last_ts = batch[-1][0]
            last_dt = pd.to_datetime(last_ts, unit="ms").date()
            logger.debug("  %d candles fetched, last: %s", len(all_ohlcv), last_dt)

            if len(batch) < 1000:
                break

            start_ts = last_ts + 1
            time.sleep(exchange.rateLimit / 1000)

        except ccxt.RateLimitExceeded:
            logger.warning("Rate limited — sleeping 5s")
            time.sleep(5)

        except Exception as exc:
            logger.error("Fetch error: %s", exc)
            break

    if not all_ohlcv:
        logger.error("No data returned for %s [%s]", symbol, timeframe)
        return pd.DataFrame()

    df = pd.DataFrame(
        all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df = (
        df.set_index("date")
        .drop(columns="timestamp")
        .astype(float)
        .pipe(lambda d: d[~d.index.duplicated(keep="last")])
        .sort_index()
    )

    logger.info(
        "✅ %s [%s]: %d candles | %s → %s",
        symbol, timeframe, len(df),
        df.index[0].date(), df.index[-1].date(),
    )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path)
        logger.info("   Saved → %s", save_path)

    return df


def aggregate_4h_to_daily(df_4h: pd.DataFrame) -> pd.DataFrame:
    """
    Collapse 4H candles into one row per calendar day.

    Each resulting row captures the *intraday structure* of that day —
    information that daily OHLCV alone cannot provide.

    Features produced
    -----------------
    intraday_range     : (day_high - day_low) / first_open  — daily volatility
    close_open_return  : (last_close - first_open) / first_open
    vwap_4h            : Volume-weighted average price across all 4H candles
    vwap_deviation     : (last_close - vwap) / vwap
    n_green_candles    : Count of 4H candles where close > open  (0–6)
    volume_4h_total    : Total daily volume (should match daily Binance volume)

    Parameters
    ----------
    df_4h : pd.DataFrame
        Raw 4H OHLCV DataFrame as returned by fetch_binance_ohlcv.

    Returns
    -------
    pd.DataFrame
        One row per UTC day, indexed by normalized date.
    """
    df = df_4h.copy()
    df.index = df.index.tz_convert("UTC")
    df["day"] = df.index.normalize()
    df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
    df["is_green"] = (df["close"] > df["open"]).astype(int)

    agg = df.groupby("day").agg(
        intraday_high   =("high",          "max"),
        intraday_low    =("low",           "min"),
        first_open_4h   =("open",          "first"),
        last_close_4h   =("close",         "last"),
        volume_4h_total =("volume",        "sum"),
        n_green_candles =("is_green",      "sum"),
        _vwap_num       =("typical_price", lambda x: (x * df.loc[x.index, "volume"]).sum()),
        _vwap_den       =("volume",        "sum"),
    )

    agg["intraday_range"]   = (agg["intraday_high"] - agg["intraday_low"]) / agg["first_open_4h"]
    agg["close_open_return"]= (agg["last_close_4h"] - agg["first_open_4h"]) / agg["first_open_4h"]
    agg["vwap_4h"]          = agg["_vwap_num"] / agg["_vwap_den"]
    agg["vwap_deviation"]   = (agg["last_close_4h"] - agg["vwap_4h"]) / agg["vwap_4h"]

    keep = [
        "intraday_range", "close_open_return",
        "vwap_4h", "vwap_deviation",
        "n_green_candles", "volume_4h_total",
    ]
    result = agg[keep].copy()
    result.index = result.index.tz_localize(None)
    result.index.name = "date"

    logger.info("✅ 4H → daily aggregation: %d rows × %d features", *result.shape)
    return result
