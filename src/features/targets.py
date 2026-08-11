"""
targets.py
──────────
Build all prediction targets for the four experiments.

What are we predicting?
-----------------------
Experiments 1–3 predict the *direction* of Bitcoin's price move (classification).
Experiment C predicts the *magnitude* of the move as a log-return (regression),
from which we reconstruct the predicted price.

  Primary    : y = 1 if close[t+1] > close[t]              (binary)
  Experiment A: y = 1/0 with dead zone θ=1%                (binary, filtered)
  Experiment B: y_k = 1 if close[t+k] > close[t]           (binary, multi-horizon)
  Experiment C: y = log(close[t+1] / close[t])             (regression — log-return)

Why log-return and NOT raw price for Experiment C?
--------------------------------------------------
Predicting raw price close[t+1] is a classic ML pitfall in finance:
  - Price is non-stationary (unit root) → models learn the trend, not dynamics
  - A naive model "tomorrow = today" scores very low RMSE and looks great
  - But it has ZERO directional accuracy and makes no money

Log-return r[t] = log(P[t+1]/P[t]) is stationary and meaningful:
  - Mean-reverting around 0 → no trend leakage
  - Directly interpretable: r=0.02 means +2% tomorrow
  - Reconstruct price: P[t+1] = P[t] × exp(r[t])
  - Derive direction: sign(r[t]) == 1 → binary prediction for backtesting

Exports
-------
build_target_binary(df, horizon)              -> pd.Series
build_target_deadzone(df, horizon, theta)     -> pd.Series  (NaN in dead zone)
build_horizon_targets(df, horizons)           -> pd.DataFrame
build_regression_target(df, horizon)          -> pd.Series
build_all_targets(df, cfg)                    -> pd.DataFrame
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default horizons for Experiment B
DEFAULT_HORIZONS = [1, 5, 10, 20]


def build_target_binary(
    df: pd.DataFrame,
    horizon: int = 1,
    price_col: str = "close",
) -> pd.Series:
    """
    Primary experiment target: binary direction at `horizon` days ahead.

    y[t] = 1  if close[t+horizon] > close[t]   → price goes UP
    y[t] = 0  if close[t+horizon] ≤ close[t]   → price stays flat or falls

    We use log-returns instead of raw price differences because log-returns
    are additive across time and stationary (suitable for ML).

    Parameters
    ----------
    df : pd.DataFrame
        Must contain `price_col` column indexed by date.
    horizon : int
        Number of trading days ahead to predict.
    price_col : str
        Column name for closing price.

    Returns
    -------
    pd.Series
        Binary target (0 or 1), NaN for the last `horizon` rows
        (no future data available — must be dropped before training).
    """
    log_return = np.log(df[price_col].shift(-horizon) / df[price_col])
    target = (log_return > 0).astype(float)
    target[log_return.isna()] = np.nan

    col_name = f"y_{horizon}d"
    target.name = col_name

    up_pct = target.mean() * 100
    logger.info(
        "Target %-10s | horizon=%d | up=%.1f%% | down=%.1f%% | n=%d",
        col_name, horizon, up_pct, 100 - up_pct, target.notna().sum(),
    )
    return target


def build_target_deadzone(
    df: pd.DataFrame,
    horizon: int = 1,
    theta: float = 0.01,
    price_col: str = "close",
) -> pd.Series:
    """
    Experiment A target: binary direction with a dead zone.

    Rows where the absolute return is smaller than `theta` are excluded
    (set to NaN). These are "noisy" days where the move has no meaningful
    direction — including them during training degrades signal quality.

    y[t] = 1   if return[t+horizon] > +theta
    y[t] = 0   if return[t+horizon] < -theta
    y[t] = NaN if |return[t+horizon]| ≤ theta   ← excluded from training

    Effect on backtesting: the model produces no trade signal on
    dead-zone days, which reduces transaction costs and filters false signals.

    Parameters
    ----------
    df : pd.DataFrame
    horizon : int
    theta : float
        Dead zone threshold as a decimal (0.01 = 1%).
    price_col : str

    Returns
    -------
    pd.Series
        Binary target with NaN in dead zone and at end of series.
    """
    log_return = np.log(df[price_col].shift(-horizon) / df[price_col])

    target = pd.Series(np.nan, index=df.index, name=f"y_{horizon}d_dz{int(theta*100)}pct")

    target[log_return > theta]  = 1.0
    target[log_return < -theta] = 0.0
    # |return| ≤ theta → stays NaN

    total       = log_return.notna().sum()
    in_zone     = target.notna().sum()
    excluded    = total - in_zone
    up_pct      = (target == 1).sum() / in_zone * 100 if in_zone > 0 else 0

    logger.info(
        "Target %-20s | theta=%.1f%% | kept=%d (%.0f%%) | excluded=%d (%.0f%%) | up=%.1f%%",
        target.name, theta * 100,
        in_zone, in_zone / total * 100,
        excluded, excluded / total * 100,
        up_pct,
    )
    return target


def build_horizon_targets(
    df: pd.DataFrame,
    horizons: list[int] | None = None,
    price_col: str = "close",
) -> pd.DataFrame:
    """
    Experiment B: build binary direction targets for multiple horizons.

    Returns a DataFrame with one column per horizon:
        y_1d, y_5d, y_10d, y_20d

    This allows us to train the same model architecture on each horizon
    and compare performance — testing the hypothesis that on-chain signals
    (slow indicators) are more predictive at longer time horizons.

    Parameters
    ----------
    df : pd.DataFrame
    horizons : list of int
        Days ahead to predict. Defaults to [1, 5, 10, 20].
    price_col : str

    Returns
    -------
    pd.DataFrame
        One column per horizon, binary targets.
    """
    if horizons is None:
        horizons = DEFAULT_HORIZONS

    logger.info("Building horizon targets for k = %s ...", horizons)
    targets = {}
    for k in horizons:
        s = build_target_binary(df, horizon=k, price_col=price_col)
        targets[s.name] = s

    return pd.DataFrame(targets)


def build_regression_target(
    df: pd.DataFrame,
    horizon: int = 1,
    price_col: str = "close",
) -> pd.DataFrame:
    """
    Experiment C target: predict the log-return at `horizon` days ahead.

    Why log-return instead of raw price
    ------------------------------------
    Raw price prediction is a well-known pitfall:
      - Price is non-stationary → models learn the trend, not the dynamics
      - A naive "tomorrow = today" model gets low RMSE but has no alpha
      - Adding any trend feature trivially "beats" price-prediction baselines

    Log-return r[t] = log(P[t+1] / P[t]) is stationary and interpretable:
      - r = +0.03 means "predict +3% tomorrow"
      - Reconstruct price: P[t+1] = P[t] × exp(r[t])
      - Derive direction for backtesting: sign(r) == 1 → go long

    We return two columns:
      y_logret  : raw log-return (the regression target)
      y_price   : reconstructed future price (for display / intuition only)

    Parameters
    ----------
    df : pd.DataFrame
        Must contain `price_col` indexed by date.
    horizon : int
        Days ahead. Default 1 (tomorrow).
    price_col : str

    Returns
    -------
    pd.DataFrame
        Columns: y_logret_{horizon}d, y_price_{horizon}d
    """
    log_ret   = np.log(df[price_col].shift(-horizon) / df[price_col])
    price_fwd = df[price_col].shift(-horizon)   # actual future price (reference only)

    out = pd.DataFrame({
        f"y_logret_{horizon}d": log_ret,
        f"y_price_{horizon}d":  price_fwd,
    }, index=df.index)

    valid = log_ret.notna().sum()
    logger.info(
        "Target %-20s | horizon=%d | mean=%.4f | std=%.4f | n=%d",
        f"y_logret_{horizon}d", horizon,
        log_ret.mean(), log_ret.std(), valid,
    )
    return out


def build_all_targets(
    df: pd.DataFrame,
    cfg: Optional[dict] = None,
    price_col: str = "close",
) -> pd.DataFrame:
    """
    Build all four experiment targets and attach them to the dataset.

    This is the single entry point called by the experiment runner.
    It reads experiment settings from `cfg` (loaded from config.yaml).

    Column naming convention
    ------------------------
    y_1d              → Primary: 1-day binary direction
    y_1d_dz           → Experiment A: 1-day binary with 1% dead zone
    y_1d/5d/10d/20d   → Experiment B: multi-horizon binary direction
    y_logret_1d       → Experiment C: 1-day log-return (regression)
    y_price_1d        → Experiment C: reconstructed future price (reference)

    Parameters
    ----------
    df : pd.DataFrame
        Feature DataFrame with a 'close' column.
    cfg : dict, optional
        Loaded from config.yaml. If None, uses defaults.
    price_col : str

    Returns
    -------
    pd.DataFrame
        Original df with all target columns appended.
    """
    result = df.copy()

    # ── Primary: 1-day binary ─────────────────────────────────────────────────
    result["y_1d"] = build_target_binary(result, horizon=1, price_col=price_col)

    # ── Experiment A: 1-day dead zone ─────────────────────────────────────────
    theta = 0.01
    if cfg and "experiment_a" in cfg.get("experiments", {}):
        theta = cfg["experiments"]["experiment_a"].get("dead_zone", 0.01) or 0.01
    result["y_1d_dz"] = build_target_deadzone(
        result, horizon=1, theta=theta, price_col=price_col
    )

    # ── Experiment B: multi-horizon ───────────────────────────────────────────
    horizons = DEFAULT_HORIZONS
    if cfg and "experiment_b" in cfg.get("experiments", {}):
        horizons = cfg["experiments"]["experiment_b"].get("horizons", DEFAULT_HORIZONS)
    horizon_df = build_horizon_targets(result, horizons=horizons, price_col=price_col)
    for col in horizon_df.columns:
        if col not in result.columns:
            result[col] = horizon_df[col]

    # ── Experiment C: regression (log-return + future price) ──────────────────
    reg_horizon = 1
    if cfg and "experiment_c" in cfg.get("experiments", {}):
        reg_horizon = cfg["experiments"]["experiment_c"].get("horizon", 1)
    reg_df = build_regression_target(result, horizon=reg_horizon, price_col=price_col)
    result["y_logret_1d"] = reg_df[f"y_logret_{reg_horizon}d"]
    result["y_price_1d"]  = reg_df[f"y_price_{reg_horizon}d"]

    # ── Summary ───────────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("ALL TARGETS BUILT")
    logger.info("=" * 55)
    for col in [c for c in result.columns if c.startswith("y_")]:
        s = result[col].dropna()
        if col.startswith("y_logret") or col.startswith("y_price"):
            logger.info("  %-22s  n=%d | mean=%.5f | std=%.5f", col, len(s), s.mean(), s.std())
        else:
            up = (s == 1).sum()
            logger.info("  %-22s  n=%d | up=%.1f%% | down=%.1f%%",
                        col, len(s), up/len(s)*100, (1 - up/len(s))*100)

    return result


def target_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a summary table of all target columns in the dataset.
    Useful for printing in a notebook.

    Returns
    -------
    pd.DataFrame with columns: target, n_valid, n_up, n_down, n_excluded,
                                pct_up, pct_down, pct_excluded
    """
    target_cols = [c for c in df.columns if c.startswith("y_")]
    total = len(df)
    rows = []

    for col in target_cols:
        s = df[col]
        n_valid    = s.notna().sum()
        n_up       = (s == 1).sum()
        n_down     = (s == 0).sum()
        n_excluded = total - n_valid

        rows.append({
            "target":       col,
            "n_valid":      n_valid,
            "n_up":         n_up,
            "n_down":       n_down,
            "n_excluded":   n_excluded,
            "pct_up":       round(n_up / n_valid * 100, 1) if n_valid else 0,
            "pct_down":     round(n_down / n_valid * 100, 1) if n_valid else 0,
            "pct_excluded": round(n_excluded / total * 100, 1),
        })

    return pd.DataFrame(rows).set_index("target")
