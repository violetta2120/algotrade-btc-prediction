"""
fetch_onchain.py
────────────────
Fetch Bitcoin on-chain metrics from the CoinMetrics Community API.
Free, no API key required. Updated daily.

Exports
-------
fetch_coinmetrics_metric(metric, asset, start_date) -> pd.Series | None
fetch_all_onchain(metrics_list, asset, start_date, save_path) -> pd.DataFrame
"""

import time
import logging
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_BASE_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"

# Metric descriptions for documentation / logging
METRIC_DESCRIPTIONS: dict[str, str] = {
    "AdrActCnt":    "Active addresses — unique senders + receivers",
    "TxCnt":        "Transaction count — daily network throughput",
    "HashRate":     "Mining hash rate (TH/s) — miner commitment proxy",
    "CapRealUSD":   "Realized cap — sum of all UTXOs at last-moved price",
    "NVTAdj":       "NVT ratio (adj) — on-chain P/E ratio; high = overvalued",
    "FeeTotUSD":    "Total fees paid (USD) — block space demand",
    "SplyAct1yr":   "Supply active in last 1 year — HODLer behavior",
    "VtyDayRet30d": "30-day realized volatility from CoinMetrics",
    "PriceUSD":     "CoinMetrics reference price (sanity check vs Binance)",
}


def fetch_coinmetrics_metric(
    metric: str,
    asset: str = "btc",
    start_date: str = "2019-01-01",
    rate_limit_sleep: float = 0.3,
) -> pd.Series | None:
    """
    Fetch a single metric from the CoinMetrics Community API.

    Handles pagination automatically via the `next_page_url` field.

    Parameters
    ----------
    metric : str
        CoinMetrics metric code, e.g. "AdrActCnt", "HashRate".
    asset : str
        Asset symbol — "btc", "eth", etc.
    start_date : str
        "YYYY-MM-DD".
    rate_limit_sleep : float
        Seconds to sleep between paginated requests.

    Returns
    -------
    pd.Series or None
        Daily values indexed by date, or None if unavailable.
    """
    params = {
        "assets":     asset,
        "metrics":    metric,
        "start_time": f"{start_date}T00:00:00Z",
        "frequency":  "1d",
        "page_size":  10000,
    }

    all_rows: list[dict] = []
    next_url: str | None = None

    while True:
        try:
            url = next_url or _BASE_URL
            resp = requests.get(url, params=params if not next_url else None, timeout=30)
            resp.raise_for_status()
            payload = resp.json()

            rows = payload.get("data", [])
            if not rows:
                break

            all_rows.extend(rows)
            next_url = payload.get("next_page_url")

            if not next_url:
                break

            time.sleep(rate_limit_sleep)

        except requests.exceptions.HTTPError as exc:
            # 404 = metric not in community tier
            if exc.response is not None and exc.response.status_code == 404:
                logger.debug("  %s not available in community tier (404)", metric)
            else:
                logger.warning("  HTTP error for %s: %s", metric, exc)
            return None

        except Exception as exc:
            logger.warning("  %s fetch error: %s", metric, exc)
            return None

    if not all_rows:
        return None

    df = pd.DataFrame(all_rows)
    s = pd.to_numeric(df[metric], errors="coerce")
    s.index = pd.to_datetime(df["time"]).dt.normalize()
    s.index.name = "date"
    s = s.sort_index().dropna()
    s.name = metric

    return s


def fetch_all_onchain(
    metrics_list: list[str] | None = None,
    asset: str = "btc",
    start_date: str = "2019-01-01",
    rate_limit_sleep: float = 0.3,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """
    Fetch all on-chain metrics and merge into a single wide DataFrame.

    Also computes derived metrics that require combining raw values:
    - mvrv_approx: CapMrktCurUSD / CapRealUSD  (requires PriceUSD for mkt cap)

    Parameters
    ----------
    metrics_list : list of str, optional
        CoinMetrics metric codes to fetch.
        Defaults to keys of METRIC_DESCRIPTIONS.
    asset : str
        "btc".
    start_date : str
        "YYYY-MM-DD".
    rate_limit_sleep : float
        Pause between API calls.
    save_path : str or Path, optional
        CSV save location.

    Returns
    -------
    pd.DataFrame
        One column per metric, daily index.
    """
    if metrics_list is None:
        metrics_list = list(METRIC_DESCRIPTIONS.keys())

    logger.info(
        "Fetching %d on-chain metrics from CoinMetrics Community API ...",
        len(metrics_list),
    )

    series_list: list[pd.Series] = []

    for metric in metrics_list:
        desc = METRIC_DESCRIPTIONS.get(metric, "")
        s = fetch_coinmetrics_metric(
            metric, asset=asset, start_date=start_date,
            rate_limit_sleep=rate_limit_sleep,
        )
        if s is not None and len(s) > 0:
            series_list.append(s)
            logger.info("  ✅ %-20s %d obs  [%s]", metric, len(s), desc)
        else:
            logger.warning("  ❌ %-20s unavailable in community tier", metric)

    if not series_list:
        logger.error("No on-chain data fetched.")
        return pd.DataFrame()

    df = pd.concat(series_list, axis=1)
    df.index.name = "date"
    df = df.sort_index()

    # ── Derived metrics ───────────────────────────────────────────────────────
    # MVRV approximation: Market Cap / Realized Cap
    # Circulating supply is ~19.7M BTC. We approximate market cap as:
    # PriceUSD × fixed_supply_proxy, but a cleaner way is to fetch CapMrktCurUSD.
    # Here we use PriceUSD as a proxy if CapMrktCurUSD isn't fetched separately.
    if "CapRealUSD" in df.columns and "PriceUSD" in df.columns:
        # Approximate circulating supply from realized cap context
        # This is an approximation; for precision, fetch CapMrktCurUSD directly
        # For now: MVRV ratio ≈ (PriceUSD * 19.7M) / CapRealUSD
        APPROX_SUPPLY = 19_700_000  # Conservative estimate for 2019–present
        df["mvrv_approx"] = (df["PriceUSD"] * APPROX_SUPPLY) / df["CapRealUSD"]
        logger.info("  ✅ %-20s derived from PriceUSD + CapRealUSD", "mvrv_approx")

    # Exchange flow ratio (if both in/out available — may require pro tier)
    # Kept as placeholder for Glassnode pro integration
    # df["flow_ratio"] = df["FlowInExUSD"] / (df["FlowOutExUSD"] + 1e-8)

    logger.info(
        "✅ On-chain: %d days × %d metrics | %s → %s",
        df.shape[0], df.shape[1],
        df.index[0].date(), df.index[-1].date(),
    )

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path)
        logger.info("   Saved → %s", save_path)

    return df
