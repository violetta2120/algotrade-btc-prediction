"""
build_features.py
─────────────────
Transform raw_dataset.csv into a feature-rich ML-ready dataset.

Feature groups
--------------
1.  Technical indicators   — RSI, MACD, Bollinger Bands, ATR, OBV, Stochastic, EMA
2.  Lag features           — log-returns and volume changes at multiple lags
3.  Rolling statistics     — mean, std, skewness, kurtosis, realized vol
4.  4H intraday features   — already in raw dataset (from fetch_price.py)
5.  On-chain derived       — MVRV momentum, NVT z-score, address growth, hash trend
6.  Sentiment features     — FNG delta, Google Trends momentum
7.  Macro features         — returns, VIX change, regime indicator
8.  Market regime          — BTC above/below 200MA, volatility regime

All features use only PAST information — no future values leak in.
Indicators are computed with shift(1) where needed to ensure t-1 info only.
"""

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Technical Indicators
# ─────────────────────────────────────────────────────────────────────────────

def add_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add standard technical indicators derived from OHLCV.

    All computations are on the raw close/high/low/volume columns.
    No shift needed here — indicators at time t use data up to t.
    """
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]
    out    = df.copy()

    # ── RSI ──────────────────────────────────────────────────────────────────
    # Relative Strength Index — momentum oscillator 0-100
    # RSI < 30: oversold (potential buy), RSI > 70: overbought (potential sell)
    for period in [7, 14]:
        delta   = close.diff()
        gain    = delta.clip(lower=0)
        loss    = (-delta).clip(lower=0)
        avg_g   = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_l   = loss.ewm(com=period - 1, min_periods=period).mean()
        rs      = avg_g / avg_l.replace(0, np.nan)
        out[f"rsi_{period}"] = 100 - (100 / (1 + rs))

    # ── MACD ─────────────────────────────────────────────────────────────────
    # Moving Average Convergence Divergence — trend + momentum
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line  = ema12 - ema26
    signal_line= macd_line.ewm(span=9, adjust=False).mean()
    out["macd"]            = macd_line
    out["macd_signal"]     = signal_line
    out["macd_histogram"]  = macd_line - signal_line
    out["macd_cross"]      = (macd_line > signal_line).astype(int)   # 1 = bullish crossover

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    # Volatility bands around 20-day SMA
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    upper = sma20 + 2 * std20
    lower = sma20 - 2 * std20
    out["bb_width"]    = (upper - lower) / sma20       # bandwidth (volatility proxy)
    out["bb_position"] = (close - lower) / (upper - lower)  # %B: 0=lower band, 1=upper
    out["bb_squeeze"]  = (out["bb_width"] < out["bb_width"].rolling(50).mean()).astype(int)

    # ── ATR — Average True Range ──────────────────────────────────────────────
    # Volatility measure using high-low-close range
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    out["atr_14"]       = tr.ewm(com=13, min_periods=14).mean()
    out["atr_pct"]      = out["atr_14"] / close        # normalized by price

    # ── Stochastic Oscillator ─────────────────────────────────────────────────
    # %K: where close is within recent high-low range
    low14  = low.rolling(14).min()
    high14 = high.rolling(14).max()
    stoch_k = 100 * (close - low14) / (high14 - low14).replace(0, np.nan)
    out["stoch_k"] = stoch_k
    out["stoch_d"] = stoch_k.rolling(3).mean()         # smoothed signal line

    # ── OBV — On Balance Volume ───────────────────────────────────────────────
    # Cumulative volume weighted by price direction
    direction = np.sign(close.diff()).fillna(0)
    out["obv"] = (direction * volume).cumsum()
    out["obv_ema"] = out["obv"].ewm(span=20, adjust=False).mean()
    out["obv_signal"] = (out["obv"] > out["obv_ema"]).astype(int)

    # ── EMA crossovers ────────────────────────────────────────────────────────
    for span in [9, 21, 50, 200]:
        out[f"ema_{span}"] = close.ewm(span=span, adjust=False).mean()

    out["ema_9_21_cross"]   = (out["ema_9"]  > out["ema_21"]).astype(int)
    out["ema_21_50_cross"]  = (out["ema_21"] > out["ema_50"]).astype(int)
    out["price_above_200ma"]= (close > out["ema_200"]).astype(int)

    # Price distance from EMA (normalized)
    out["price_vs_ema21"]   = (close - out["ema_21"]) / out["ema_21"]
    out["price_vs_ema50"]   = (close - out["ema_50"]) / out["ema_50"]

    logger.debug("Technical indicators added.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. Lag Features
# ─────────────────────────────────────────────────────────────────────────────

def add_lag_features(df: pd.DataFrame, lags: list[int] | None = None) -> pd.DataFrame:
    """
    Add lagged log-returns and volume changes.

    Log-returns are stationary and additive across time —
    the model sees where price came from, not just where it is.
    """
    if lags is None:
        lags = [1, 2, 3, 5, 7, 14, 30]

    out       = df.copy()
    log_ret   = np.log(df["close"] / df["close"].shift(1))
    log_vol   = np.log(df["volume"] / df["volume"].shift(1)).replace([np.inf, -np.inf], np.nan)

    for lag in lags:
        out[f"ret_lag_{lag}"]    = log_ret.shift(lag)
        out[f"vol_lag_{lag}"]    = log_vol.shift(lag)

    # Volume z-score (volume relative to its 30-day history)
    out["volume_zscore"] = (
        (df["volume"] - df["volume"].rolling(30).mean()) /
        df["volume"].rolling(30).std()
    )

    logger.debug("Lag features added: %s", lags)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. Rolling Statistics
# ─────────────────────────────────────────────────────────────────────────────

def add_rolling_statistics(df: pd.DataFrame, windows: list[int] | None = None) -> pd.DataFrame:
    """
    Rolling mean, std, skewness, kurtosis of log-returns.

    These capture the evolving statistical character of BTC price movements:
    - High rolling std  → volatile regime
    - Negative skewness → fat left tail (crash risk)
    - High kurtosis     → extreme events more likely
    """
    if windows is None:
        windows = [7, 14, 30]

    out     = df.copy()
    log_ret = np.log(df["close"] / df["close"].shift(1))

    for w in windows:
        roll              = log_ret.rolling(w)
        out[f"ret_mean_{w}"]  = roll.mean()
        out[f"ret_std_{w}"]   = roll.std()
        out[f"ret_skew_{w}"]  = roll.skew()
        out[f"ret_kurt_{w}"]  = roll.kurt()

        # Realized volatility (annualized)
        out[f"realized_vol_{w}"] = roll.std() * np.sqrt(252)

        # Rolling Sharpe-like ratio
        out[f"rolling_sharpe_{w}"] = (
            roll.mean() / roll.std().replace(0, np.nan)
        ) * np.sqrt(w)

    # Parkinson volatility estimator (uses high-low range — more efficient)
    out["parkinson_vol"] = np.sqrt(
        (np.log(df["high"] / df["low"]) ** 2).rolling(20).mean() / (4 * np.log(2))
    ) * np.sqrt(252)

    logger.debug("Rolling statistics added: windows=%s", windows)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 4. On-Chain Derived Features
# ─────────────────────────────────────────────────────────────────────────────

def add_onchain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive higher-level signals from raw on-chain metrics.

    Raw metrics (AdrActCnt, HashRate, etc.) are already in the dataset.
    Here we compute derived signals that have more direct ML interpretability.
    """
    out = df.copy()

    # ── MVRV derived ──────────────────────────────────────────────────────────
    if "mvrv_approx" in df.columns:
        # MVRV > 3.5: historically overvalued (peak), < 1: undervalued (bottom)
        out["mvrv_zscore"] = (
            (df["mvrv_approx"] - df["mvrv_approx"].rolling(365).mean()) /
            df["mvrv_approx"].rolling(365).std()
        )
        out["mvrv_momentum_7d"] = df["mvrv_approx"].pct_change(7)
        out["mvrv_regime"] = (df["mvrv_approx"] > 1.0).astype(int)  # 1 = holders in profit

    # ── Active Address momentum ───────────────────────────────────────────────
    if "AdrActCnt" in df.columns:
        out["addr_growth_7d"]  = df["AdrActCnt"].pct_change(7)
        out["addr_growth_30d"] = df["AdrActCnt"].pct_change(30)
        out["addr_zscore"]     = (
            (df["AdrActCnt"] - df["AdrActCnt"].rolling(90).mean()) /
            df["AdrActCnt"].rolling(90).std()
        )

    # ── Hash Rate trend ───────────────────────────────────────────────────────
    if "HashRate" in df.columns:
        hr_ema30 = df["HashRate"].ewm(span=30, adjust=False).mean()
        out["hashrate_trend"]     = (df["HashRate"] > hr_ema30).astype(int)
        out["hashrate_momentum"]  = df["HashRate"].pct_change(14)

    # ── NVT z-score ───────────────────────────────────────────────────────────
    if "NVTAdj" in df.columns:
        out["nvt_zscore"] = (
            (df["NVTAdj"] - df["NVTAdj"].rolling(365).mean()) /
            df["NVTAdj"].rolling(365).std()
        )
        # High NVT = price high relative to on-chain volume = overvalued
        out["nvt_overvalued"] = (out["nvt_zscore"] > 1.5).astype(int)

    # ── 1-Year Active Supply ──────────────────────────────────────────────────
    if "SplyAct1yr" in df.columns:
        out["hodler_supply_change"] = df["SplyAct1yr"].pct_change(30)

    # ── Fee pressure ─────────────────────────────────────────────────────────
    if "FeeTotUSD" in df.columns:
        fee_sma = df["FeeTotUSD"].rolling(30).mean()
        out["fee_pressure"] = df["FeeTotUSD"] / fee_sma.replace(0, np.nan)

    logger.debug("On-chain derived features added.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 5. Sentiment Features
# ─────────────────────────────────────────────────────────────────────────────

def add_sentiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive momentum signals from sentiment indicators.

    The *change* in sentiment is often more predictive than the level.
    Contrarian signal: extreme fear often precedes recoveries.
    """
    out = df.copy()

    if "fng_value" in df.columns:
        out["fng_delta_7d"]   = df["fng_value"].diff(7)
        out["fng_delta_1d"]   = df["fng_value"].diff(1)
        out["fng_extreme_fear"]  = (df["fng_value"] < 25).astype(int)
        out["fng_extreme_greed"] = (df["fng_value"] > 75).astype(int)
        out["fng_reversal"]   = (
            (df["fng_value"].shift(7) < 25) & (df["fng_value"] > 30)
        ).astype(int)    # fear → neutral = recovery signal

    for col in ["trends_bitcoin", "trends_buy_bitcoin", "trends_crypto"]:
        if col in df.columns:
            out[f"{col}_delta_7d"]  = df[col].diff(7)
            out[f"{col}_zscore"]    = (
                (df[col] - df[col].rolling(90).mean()) /
                df[col].rolling(90).std()
            )

    logger.debug("Sentiment features added.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 6. Macro Features
# ─────────────────────────────────────────────────────────────────────────────

def add_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive return-based and regime signals from macro assets.

    BTC correlates positively with SP500 (risk-on asset) and negatively
    with DXY (stronger dollar = cheaper BTC in USD terms).
    """
    out = df.copy()

    macro_cols = {
        "sp500":        [1, 5],
        "gold":         [1, 5],
        "dxy":          [1, 5],
        "vix":          [1],
        "treasury_10y": [1, 5],
    }

    for col, lags in macro_cols.items():
        if col not in df.columns:
            continue
        log_ret = np.log(df[col] / df[col].shift(1))
        for lag in lags:
            out[f"{col}_ret_{lag}d"] = log_ret.shift(lag)

    # VIX level and change (fear regime)
    if "vix" in df.columns:
        out["vix_high"]      = (df["vix"] > 25).astype(int)  # elevated fear
        out["vix_spike"]     = (df["vix"].pct_change(1) > 0.15).astype(int)

    # SP500 trend (risk-on regime)
    if "sp500" in df.columns:
        sp_ema50 = df["sp500"].ewm(span=50, adjust=False).mean()
        out["sp500_risk_on"] = (df["sp500"] > sp_ema50).astype(int)

    # DXY trend (strong dollar = bearish for BTC)
    if "dxy" in df.columns:
        dxy_ema20 = df["dxy"].ewm(span=20, adjust=False).mean()
        out["dxy_strong"]    = (df["dxy"] > dxy_ema20).astype(int)

    logger.debug("Macro features added.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 7. Market Regime Features
# ─────────────────────────────────────────────────────────────────────────────

def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode broad market regime as binary flags.

    These help tree models partition the feature space by regime:
    a signal that works in a bull market may be useless in a bear.
    """
    out   = df.copy()
    close = df["close"]

    # Bull/bear regime: above vs below 200-day EMA
    ema200 = close.ewm(span=200, adjust=False).mean()
    out["bull_market"] = (close > ema200).astype(int)

    # Volatility regime: ATR relative to its own 60-day average
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - close.shift(1)).abs(),
        (df["low"]  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.ewm(com=13, min_periods=14).mean()
    out["high_vol_regime"] = (atr14 > atr14.rolling(60).mean() * 1.3).astype(int)

    # Trend strength: ADX approximation
    plus_dm  = (df["high"].diff()).clip(lower=0)
    minus_dm = (-df["low"].diff()).clip(lower=0)
    plus_dm  = plus_dm.where(plus_dm > minus_dm, 0)
    minus_dm = minus_dm.where(minus_dm > plus_dm, 0)
    atr_s    = atr14.copy()
    plus_di  = 100 * plus_dm.ewm(com=13).mean() / atr_s.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(com=13).mean() / atr_s.replace(0, np.nan)
    dx       = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    out["adx_14"]       = dx.ewm(com=13).mean()
    out["strong_trend"] = (out["adx_14"] > 25).astype(int)

    # Day-of-week (BTC shows weekly seasonality)
    out["day_of_week"] = df.index.dayofweek
    out["is_weekend"]  = (out["day_of_week"] >= 5).astype(int)

    # Month (seasonal effects)
    out["month"] = df.index.month

    logger.debug("Regime features added.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Master Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_all_features(
    df: pd.DataFrame,
    lag_periods: list[int] | None = None,
    rolling_windows: list[int] | None = None,
    drop_ohlcv: bool = False,
) -> pd.DataFrame:
    """
    Run the complete feature engineering pipeline.

    Order matters: each step can use outputs from previous steps.

    Parameters
    ----------
    df : pd.DataFrame
        Raw merged dataset from collect_data.py.
    lag_periods : list of int, optional
        Which lag offsets to use. Default: [1, 2, 3, 5, 7, 14, 30].
    rolling_windows : list of int, optional
        Rolling window sizes. Default: [7, 14, 30].
    drop_ohlcv : bool
        If True, drop raw open/high/low/close/volume after feature engineering.
        Useful to avoid giving models access to raw prices alongside indicators.

    Returns
    -------
    pd.DataFrame
        Feature matrix. Target columns are NOT built here — use targets.py.
    """
    logger.info("Starting feature engineering pipeline...")
    n_start = df.shape[1]

    steps = [
        ("Technical indicators", add_technical_indicators),
        ("Lag features",         lambda d: add_lag_features(d, lag_periods)),
        ("Rolling statistics",   lambda d: add_rolling_statistics(d, rolling_windows)),
        ("On-chain derived",     add_onchain_features),
        ("Sentiment",            add_sentiment_features),
        ("Macro",                add_macro_features),
        ("Regime",               add_regime_features),
    ]

    result = df.copy()
    for name, fn in steps:
        try:
            result = fn(result)
            logger.info("  ✅ %-25s → %d columns total", name, result.shape[1])
        except Exception as e:
            logger.error("  ❌ %-25s failed: %s", name, e)

    # Drop EMA raw columns used only for derived signals (reduces redundancy)
    ema_raw = [f"ema_{s}" for s in [9, 21, 50, 200]]
    result  = result.drop(columns=[c for c in ema_raw if c in result.columns])

    if drop_ohlcv:
        result = result.drop(
            columns=[c for c in ["open", "high", "low", "volume"] if c in result.columns]
        )

    n_added = result.shape[1] - n_start
    logger.info("Feature engineering complete: +%d features → %d total", n_added, result.shape[1])

    # Drop any rows that are all NaN (warm-up period for longest indicators)
    before = len(result)
    result = result.dropna(how="all")
    result = result.dropna(subset=["close"])  # always keep close
    dropped = before - len(result)
    if dropped:
        logger.info("Dropped %d all-NaN rows (indicator warm-up)", dropped)

    return result


def feature_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing rate and dtype summary."""
    numeric = df.select_dtypes(include=[np.number])
    missing = numeric.isnull().mean().round(4) * 100
    summary = pd.DataFrame({
        "dtype":       numeric.dtypes,
        "missing_pct": missing,
        "mean":        numeric.mean().round(4),
        "std":         numeric.std().round(4),
        "min":         numeric.min().round(4),
        "max":         numeric.max().round(4),
    })
    return summary.sort_values("missing_pct", ascending=False)
