"""
engine.py
─────────
Realistic trading strategy backtester.

Design principles
-----------------
1. NO LOOK-AHEAD BIAS
   Signal at day t (based on data through close of t) executes
   at the OPEN of day t+1. We never trade on the same candle
   that generated the signal.

2. REALISTIC TRANSACTION COSTS
   Every entry and exit costs: fee (0.1%) + slippage (0.05%).
   Applied on both sides of each round trip.

3. LONG-ONLY DEFAULT
   Signal=1 → hold BTC. Signal=0 → hold cash (no return, no cost).
   Optional long/short mode: Signal=0 → short BTC.

4. BENCHMARK
   Buy-and-hold BTC over the same period. Any strategy must beat
   this to justify the cost and complexity of the ML model.

Exports
-------
run_backtest(signals, prices_df, cfg)  -> BacktestResult
compute_financial_metrics(returns)      -> dict
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TRADING_DAYS_PER_YEAR = 365   # BTC trades 24/7/365


@dataclass
class BacktestResult:
    """Holds all outputs of a single backtest run."""
    experiment:  str
    model:       str

    # Equity series
    equity:          pd.Series = field(default_factory=pd.Series)
    benchmark_equity:pd.Series = field(default_factory=pd.Series)

    # Return series
    strategy_returns: pd.Series = field(default_factory=pd.Series)
    benchmark_returns:pd.Series = field(default_factory=pd.Series)

    # Financial metrics
    metrics: dict = field(default_factory=dict)

    def summary(self) -> pd.Series:
        return pd.Series(self.metrics, name=f"{self.experiment} / {self.model}")


# ─────────────────────────────────────────────────────────────────────────────
# Financial metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_financial_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series,
    initial_capital: float = 10_000.0,
    risk_free_rate: float = 0.04,    # annualized, e.g. 4% T-bill
) -> dict:
    """
    Compute a full set of financial performance metrics.

    Parameters
    ----------
    returns : pd.Series
        Daily strategy returns (log or simple). Already net of fees.
    benchmark_returns : pd.Series
        Daily benchmark returns (buy-and-hold BTC).
    initial_capital : float
        Starting portfolio value in USD.
    risk_free_rate : float
        Annualized risk-free rate for Sharpe/Sortino calculation.

    Returns
    -------
    dict with keys:
        cumulative_return, annualized_return, sharpe_ratio, sortino_ratio,
        max_drawdown, calmar_ratio, win_rate, profit_factor,
        n_trades, avg_trade_return, benchmark_return, alpha, beta
    """
    r = returns.dropna()
    b = benchmark_returns.dropna().reindex(r.index).dropna()
    r = r.reindex(b.index)

    if len(r) == 0:
        return {"error": "empty returns series"}

    # ── Returns ───────────────────────────────────────────────────────────────
    equity          = (1 + r).cumprod() * initial_capital
    cum_return      = (equity.iloc[-1] / initial_capital) - 1
    n_years         = len(r) / TRADING_DAYS_PER_YEAR
    annual_return   = (1 + cum_return) ** (1 / max(n_years, 0.01)) - 1

    # ── Risk ─────────────────────────────────────────────────────────────────
    daily_rf   = (1 + risk_free_rate) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    excess_ret = r - daily_rf
    std_daily  = r.std()

    # Sharpe (annualized)
    sharpe = (excess_ret.mean() / std_daily * np.sqrt(TRADING_DAYS_PER_YEAR)
              if std_daily > 0 else 0.0)

    # Sortino — penalizes downside volatility only
    downside = r[r < daily_rf]
    downside_std = downside.std() if len(downside) > 1 else std_daily
    sortino = (excess_ret.mean() / downside_std * np.sqrt(TRADING_DAYS_PER_YEAR)
               if downside_std > 0 else 0.0)

    # ── Drawdown ──────────────────────────────────────────────────────────────
    rolling_max  = equity.cummax()
    drawdown     = (equity - rolling_max) / rolling_max
    max_drawdown = drawdown.min()    # most negative value

    # Calmar ratio: annualized return / abs(max drawdown)
    calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else 0.0

    # ── Trade statistics ──────────────────────────────────────────────────────
    trading_days   = r[r != 0]                    # days with non-zero return
    winning_days   = trading_days[trading_days > 0]
    losing_days    = trading_days[trading_days < 0]

    win_rate       = len(winning_days) / len(trading_days) if len(trading_days) > 0 else 0.0
    profit_factor  = (winning_days.sum() / abs(losing_days.sum())
                      if abs(losing_days.sum()) > 0 else np.inf)
    avg_win        = winning_days.mean() if len(winning_days) > 0 else 0.0
    avg_loss       = losing_days.mean()  if len(losing_days) > 0  else 0.0
    expectancy     = win_rate * avg_win + (1 - win_rate) * avg_loss

    # ── vs Benchmark ──────────────────────────────────────────────────────────
    bm_equity   = (1 + b).cumprod() * initial_capital
    bm_return   = (bm_equity.iloc[-1] / initial_capital) - 1

    # Beta and Alpha (CAPM)
    covar = np.cov(r.values, b.values)
    beta  = covar[0, 1] / np.var(b.values) if np.var(b.values) > 0 else 0.0
    alpha = annual_return - (risk_free_rate + beta * (
        (1 + bm_return) ** (1 / max(n_years, 0.01)) - 1 - risk_free_rate
    ))

    return {
        # Returns
        "cumulative_return":  round(cum_return,    4),
        "annualized_return":  round(annual_return, 4),
        # Risk-adjusted
        "sharpe_ratio":       round(sharpe,        4),
        "sortino_ratio":      round(sortino,       4),
        "calmar_ratio":       round(calmar,        4),
        # Drawdown
        "max_drawdown":       round(max_drawdown,  4),
        # Trade stats
        "win_rate":           round(win_rate,      4),
        "profit_factor":      round(profit_factor, 4),
        "avg_win":            round(avg_win,       6),
        "avg_loss":           round(avg_loss,      6),
        "expectancy":         round(expectancy,    6),
        # vs Benchmark
        "benchmark_return":   round(bm_return,     4),
        "alpha":              round(alpha,          4),
        "beta":               round(beta,           4),
        # Info
        "n_days":             len(r),
        "n_trading_days":     len(trading_days),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Backtest engine
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    signals: pd.Series,
    prices_df: pd.DataFrame,
    experiment: str,
    model: str,
    fee: float = 0.001,
    slippage: float = 0.0005,
    initial_capital: float = 10_000.0,
    allow_short: bool = False,
) -> BacktestResult:
    """
    Simulate a trading strategy from model signals.

    Strategy logic
    --------------
    signal[t] is generated at market CLOSE on day t.
    We can only act on it at market OPEN on day t+1.

    position[t] = signal[t-1]   (delayed by 1 day → no look-ahead)

    For LONG-ONLY:
        position=1 → long BTC
        position=0 → cash (0% return)

    For LONG/SHORT:
        position=1 → long BTC
        position=0 → short BTC (-1× BTC return)

    Transaction cost applied when position CHANGES (i.e., a trade occurs).
    Both entry and exit cost: fee + slippage.

    Parameters
    ----------
    signals : pd.Series
        Binary signals (0 or 1) indexed by date.
        For regression models: derive with (predicted_return > 0).astype(int)
    prices_df : pd.DataFrame
        Must contain 'close' column. 'open' used if available.
    experiment : str
        Label for reporting.
    model : str
        Model name for reporting.
    fee : float
        Per-trade cost as fraction (0.001 = 0.1%).
    slippage : float
        Per-trade slippage as fraction (0.0005 = 0.05%).
    initial_capital : float
        Starting portfolio in USD.
    allow_short : bool
        If True, signal=0 means short instead of cash.

    Returns
    -------
    BacktestResult
    """
    logger.info(
        "Running backtest | %s / %s | fee=%.2f%% | slippage=%.2f%%",
        experiment, model, fee * 100, slippage * 100,
    )

    # ── Align signals with prices ─────────────────────────────────────────────
    close = prices_df["close"].copy()
    close.index = pd.to_datetime(close.index)
    signals.index = pd.to_datetime(signals.index)

    common_idx = signals.index.intersection(close.index)
    signals    = signals.reindex(common_idx)
    close      = close.reindex(common_idx)

    if len(common_idx) < 10:
        logger.error("Too few overlapping dates (%d) for backtest.", len(common_idx))
        return BacktestResult(experiment=experiment, model=model)

    # ── Daily BTC returns ─────────────────────────────────────────────────────
    # Using close-to-close log-returns (conservative — avoids open price gaps)
    btc_returns = np.log(close / close.shift(1)).fillna(0)

    # ── Position from signals (shift by 1 — execute next day) ─────────────────
    position = signals.shift(1).fillna(0)

    if allow_short:
        # long/short: signal=1 → +1, signal=0 → -1
        position_multiplier = position.replace({0: -1, 1: 1})
    else:
        # long-only: signal=1 → +1, signal=0 → 0 (cash)
        position_multiplier = position

    # ── Transaction costs ─────────────────────────────────────────────────────
    # A trade occurs when position changes (0→1 or 1→0)
    # Cost per trade side: fee + slippage
    trade_cost = fee + slippage
    position_change = position.diff().abs().fillna(0)

    # Pay trade_cost when entering (position goes from 0 → 1)
    # Pay trade_cost when exiting  (position goes from 1 → 0)
    # Each "change" event costs one side
    cost_series = position_change * trade_cost

    # ── Strategy returns ──────────────────────────────────────────────────────
    gross_returns   = position_multiplier * btc_returns
    net_returns     = gross_returns - cost_series

    # ── Benchmark (buy-and-hold BTC) ──────────────────────────────────────────
    benchmark_returns = btc_returns

    # ── Equity curves ─────────────────────────────────────────────────────────
    equity           = (1 + net_returns).cumprod() * initial_capital
    benchmark_equity = (1 + benchmark_returns).cumprod() * initial_capital

    # ── Financial metrics ─────────────────────────────────────────────────────
    metrics = compute_financial_metrics(
        net_returns, benchmark_returns, initial_capital
    )
    metrics["n_trades"] = int(position_change.sum())

    logger.info(
        "  Cumulative return : %+.1f%%  |  Benchmark : %+.1f%%",
        metrics["cumulative_return"] * 100,
        metrics["benchmark_return"] * 100,
    )
    logger.info(
        "  Sharpe : %.3f  |  Max DD : %.1f%%  |  Win rate : %.1f%%  |  Trades : %d",
        metrics["sharpe_ratio"],
        metrics["max_drawdown"] * 100,
        metrics["win_rate"] * 100,
        metrics["n_trades"],
    )

    return BacktestResult(
        experiment=experiment,
        model=model,
        equity=equity,
        benchmark_equity=benchmark_equity,
        strategy_returns=net_returns,
        benchmark_returns=benchmark_returns,
        metrics=metrics,
    )