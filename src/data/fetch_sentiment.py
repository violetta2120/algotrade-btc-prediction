"""
fetch_sentiment.py
──────────────────
Fetch sentiment / attention proxy data:
  1. Crypto Fear & Greed Index  (alternative.me — free, no key)
  2. Google Trends search volume (pytrends)

Exports
-------
fetch_fear_greed(save_path) -> pd.DataFrame
fetch_google_trends(keywords, start_date, save_path) -> pd.DataFrame
"""

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from pytrends.request import TrendReq

logger = logging.getLogger(__name__)

_FNG_URL = "https://api.alternative.me/fng/?limit=0&format=json"

# Ordinal encoding for model use
_FNG_CLASS_MAP = {
    "Extreme Fear": 0,
    "Fear":         1,
    "Neutral":      2,
    "Greed":        3,
    "Extreme Greed": 4,
}


def fetch_fear_greed(
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Download the full historical Crypto Fear & Greed Index.

    The index is a composite score (0–100) updated daily:
    - 0–24   Extreme Fear
    - 25–49  Fear
    - 50–74  Greed
    - 75–100 Extreme Greed

    Components: volatility (25%), market momentum/volume (25%),
    social media (15%), dominance (10%), Google Trends (10%).

    ML note: The *rate of change* of this index is often more predictive
    than the raw value — a reversal from extreme fear to neutral has
    historically preceded recoveries.

    Parameters
    ----------
    save_path : str or Path, optional
        CSV save location.

    Returns
    -------
    pd.DataFrame
        Columns: fng_value (int 0–100), fng_class (str), fng_class_encoded (int)
        Index: date (daily, no tz)
    """
    logger.info("Fetching Fear & Greed Index from alternative.me ...")

    try:
        resp = requests.get(_FNG_URL, timeout=30)
        resp.raise_for_status()
        raw = resp.json()["data"]
    except Exception as exc:
        logger.error("Fear & Greed fetch failed: %s", exc)
        return pd.DataFrame()

    df = pd.DataFrame(raw)
    df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s").dt.normalize()
    df = df.set_index("date").sort_index()

    df["fng_value"]         = df["value"].astype(int)
    df["fng_class"]         = df["value_classification"]
    df["fng_class_encoded"] = df["fng_class"].map(_FNG_CLASS_MAP).fillna(2).astype(int)
    df = df[["fng_value", "fng_class", "fng_class_encoded"]]

    logger.info(
        "✅ Fear & Greed: %d obs | %s → %s",
        len(df), df.index[0].date(), df.index[-1].date(),
    )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path)
        logger.info("   Saved → %s", save_path)

    return df


def fetch_google_trends(
    keywords: list[str] | None = None,
    start_date: str = "2019-01-01",
    ffill_limit: int = 7,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Fetch Google Trends search interest via pytrends.

    Returns weekly normalized values (0–100 relative to peak) which are
    then linearly interpolated to daily frequency.

    Limitations
    -----------
    - pytrends has no official API — it scrapes Google's frontend.
      Occasional 429 errors may occur; retry after a few minutes.
    - Values are relative, not absolute: 100 = peak in the selected window.
    - Data before 2016 is monthly only; we use daily from 2019 onward.

    Parameters
    ----------
    keywords : list of str, optional
        Search terms. Defaults to ["bitcoin", "buy bitcoin", "crypto"].
    start_date : str
        "YYYY-MM-DD".
    ffill_limit : int
        Days to forward-fill after interpolation (handles partial weeks).
    save_path : str or Path, optional
        CSV save location.

    Returns
    -------
    pd.DataFrame
        Columns named trends_<keyword>, daily frequency.
    """
    if keywords is None:
        keywords = ["bitcoin", "buy bitcoin", "crypto"]

    today_str = datetime.today().strftime("%Y-%m-%d")
    timeframe = f"{start_date} {today_str}"

    logger.info("Fetching Google Trends for %s ...", keywords)

    try:
        pytrends = TrendReq(hl="en-US", tz=0)
        pytrends.build_payload(keywords, cat=0, timeframe=timeframe, geo="", gprop="")
        df_weekly = pytrends.interest_over_time()
    except Exception as exc:
        logger.error("Google Trends fetch failed: %s", exc)
        return pd.DataFrame()

    if df_weekly.empty:
        logger.error("Google Trends returned empty DataFrame.")
        return pd.DataFrame()

    # Drop pytrends artifact column
    if "isPartial" in df_weekly.columns:
        df_weekly = df_weekly.drop(columns="isPartial")

    df_weekly.index = pd.to_datetime(df_weekly.index).tz_localize(None)
    df_weekly.index.name = "date"
    df_weekly.columns = [f"trends_{c.replace(' ', '_')}" for c in df_weekly.columns]

    # Upsample to daily via linear interpolation
    daily_idx = pd.date_range(df_weekly.index[0], df_weekly.index[-1], freq="D")
    df_daily = df_weekly.reindex(daily_idx).interpolate(method="linear").ffill(limit=ffill_limit)
    df_daily.index.name = "date"

    logger.info(
        "✅ Google Trends: %d daily obs | %s → %s (interpolated from weekly)",
        len(df_daily), df_daily.index[0].date(), df_daily.index[-1].date(),
    )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df_daily.to_csv(save_path)
        logger.info("   Saved → %s", save_path)

    return df_daily
