"""
fetch_macro.py
──────────────
Fetch traditional finance / macro market data via yfinance.

Exports
-------
fetch_macro_data(tickers_dict, start_date, save_path) -> pd.DataFrame
"""

import logging
from pathlib import Path

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

# Default ticker → column name mapping
DEFAULT_TICKERS: dict[str, str] = {
    "^GSPC":    "sp500",         # S&P 500 — risk appetite proxy
    "GC=F":     "gold",          # Gold futures — safe haven / inflation hedge
    "DX-Y.NYB": "dxy",           # US Dollar Index — inverse BTC proxy
    "^VIX":     "vix",           # CBOE Volatility — fear gauge
    "^TNX":     "treasury_10y",  # 10Y Treasury yield — rate environment
}


def fetch_macro_data(
    tickers_dict: dict[str, str] | None = None,
    start_date: str = "2019-01-01",
    ffill_limit: int = 3,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Download daily close prices for macro/traditional assets via yfinance.

    BTC trades 24/7 but equity/FX markets are closed on weekends. We
    forward-fill up to `ffill_limit` days so the daily BTC index has no gaps
    from macro sources.

    Parameters
    ----------
    tickers_dict : dict, optional
        Mapping of Yahoo Finance ticker → desired column name.
        Defaults to DEFAULT_TICKERS.
    start_date : str
        "YYYY-MM-DD" start of data range.
    ffill_limit : int
        Max consecutive days to forward-fill (covers weekends).
    save_path : str or Path, optional
        If provided, saves result as CSV.

    Returns
    -------
    pd.DataFrame
        Daily close prices, forward-filled, indexed by date (no tz).

    Notes
    -----
    - DXY (DX-Y.NYB) has an inverse relationship with BTC: a stronger dollar
      typically depresses BTC prices as dollar-denominated assets become
      relatively more expensive.
    - VIX spikes coincide with "risk-off" episodes where BTC sells off alongside
      equities — the BTC-as-safe-haven narrative has not held empirically.
    """
    if tickers_dict is None:
        tickers_dict = DEFAULT_TICKERS

    logger.info("Fetching macro data from Yahoo Finance (%d tickers)...", len(tickers_dict))
    series: dict[str, pd.Series] = {}

    for ticker, name in tickers_dict.items():
        try:
            raw = yf.download(
                ticker,
                start=start_date,
                auto_adjust=True,
                progress=False,
                multi_level_index=False,
            )
            if raw.empty:
                logger.warning("  ❌ %s (%s): empty response", name, ticker)
                continue

            close = raw["Close"].squeeze()
            close.name = name
            series[name] = close
            logger.info(
                "  ✅ %-15s %d obs | %s → %s",
                name, len(close),
                close.index[0].date(), close.index[-1].date(),
            )
        except Exception as exc:
            logger.error("  ❌ %s (%s): %s", name, ticker, exc)

    if not series:
        logger.error("No macro data fetched — check internet connection.")
        return pd.DataFrame()

    df = pd.DataFrame(series)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df = df.sort_index()

    # Reindex to full daily calendar and forward-fill weekends / holidays
    full_range = pd.date_range(df.index[0], df.index[-1], freq="D")
    df = df.reindex(full_range).ffill(limit=ffill_limit)
    df.index.name = "date"

    logger.info("✅ Macro data: %d days × %d assets", *df.shape)

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path)
        logger.info("   Saved → %s", save_path)

    return df
