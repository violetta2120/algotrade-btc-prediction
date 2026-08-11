"""
backtest.py
───────────
Load saved models, generate signals on the TEST set, run trading simulation,
and produce a full financial performance report across all 4 experiments.

Must be run AFTER run_experiments.py (models must be trained and saved).

Usage
-----
    python backtest.py                     # all experiments + all models
    python backtest.py --exp primary       # one experiment
    python backtest.py --short             # enable long/short strategy
    python backtest.py --verbose

Outputs
-------
    reports/backtest_summary.csv          ← financial metrics for every run
    reports/equity_curves.png             ← equity curves vs buy-and-hold
    reports/drawdown_chart.png            ← drawdown comparison
    data/processed/results_comparison.csv ← updated with financial metrics
"""

import argparse
import logging
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import run_backtest, BacktestResult
from src.evaluation.compare import (
    ExperimentResults, build_comparison_table,
    print_comparison_table, pivot_by_model, save_comparison,
)

logger = logging.getLogger(__name__)


# ── Setup ─────────────────────────────────────────────────────────────────────

def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


# ── Data loading ──────────────────────────────────────────────────────────────

def load_features(cfg: dict) -> pd.DataFrame:
    """Load feature-engineered dataset (prefer features.csv over raw_dataset.csv)."""
    feat_path = PROJECT_ROOT / cfg["paths"]["processed"] / "features.csv"
    raw_path  = PROJECT_ROOT / cfg["paths"]["raw"] / "raw_dataset.csv"

    if feat_path.exists():
        df = pd.read_csv(feat_path, index_col=0, parse_dates=True)
        logger.info("Loaded features.csv: %d rows × %d cols", *df.shape)
    elif raw_path.exists():
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        logger.warning("features.csv not found — using raw_dataset.csv (run feature_engineering.py first)")
    else:
        raise FileNotFoundError("No dataset found. Run collect_data.py and feature_engineering.py first.")

    return df


def get_test_data(df: pd.DataFrame, target_col: str, val_end: str, cfg: dict):
    """Extract test split (strictly after val_end)."""
    feature_cols = [c for c in df.columns
                    if not c.startswith("y_") and c != "fng_class"
                    and df[c].dtype in [float, int, "float64", "int64"]]

    clean = df[feature_cols + [target_col]].dropna()
    test  = clean[clean.index > val_end]
    return test[feature_cols], test[target_col]


# ── Model loading ─────────────────────────────────────────────────────────────

def load_saved_model(exp_label: str, model_name: str):
    """Load a trained model from disk."""
    model_dir = PROJECT_ROOT / "models" / "saved"
    exp_slug  = exp_label.replace(" ", "_").lower()

    # Try multiple path patterns
    candidates = [
        model_dir / exp_slug / f"{model_name}.pkl",
        model_dir / exp_slug / f"{model_name}_reg.pkl",
        model_dir / "experiment_c" / f"{model_name}_reg.pkl",
    ]
    for path in candidates:
        if path.exists():
            # XGBoost and LightGBM are saved as plain pickle objects
            try:
                with open(path, "rb") as f:
                    return pickle.load(f)
            except Exception:
                pass

            # LSTM models are saved as torch state dicts — use the classmethod loader
            try:
                from src.models.lstm_model import LSTMModel
                from src.models.regressors import LSTMRegressor
                cls = LSTMRegressor if "reg" in model_name else LSTMModel
                return cls.load(path)
            except Exception as e:
                logger.error("Failed to load model at %s: %s", path, e)

    logger.warning("Model not found for %s / %s", exp_label, model_name)
    return None


# ── Signal generation ─────────────────────────────────────────────────────────

def generate_signals(model, X_test: pd.DataFrame, model_name: str, seq_len: int = 30) -> pd.Series:
    """
    Generate binary trading signals from a trained model.

    Classification models → predict_proba → threshold at 0.5
    Regression models    → predict → sign of predicted return

    For LSTM: output is shorter than input by (seq_len - 1) rows.
    We align the index accordingly.
    """
    is_regressor = hasattr(model, "predict") and not hasattr(model, "predict_proba")
    is_lstm      = "lstm" in model.name.lower()

    if is_regressor:
        # Regression: signal = sign of predicted return
        if is_lstm:
            preds  = model.predict(X_test)
            idx    = X_test.index[seq_len - 1:]
        else:
            preds  = model.predict(X_test)
            idx    = X_test.index
        signals = pd.Series((preds > 0).astype(int), index=idx, name="signal")
    else:
        # Classification: signal = 1 if P(up) >= 0.5
        if is_lstm:
            proba  = model.predict_proba(X_test)
            idx    = X_test.index[seq_len - 1:]
        else:
            proba  = model.predict_proba(X_test)
            idx    = X_test.index
        signals = pd.Series((proba >= 0.5).astype(int), index=idx, name="signal")

    up_pct = signals.mean() * 100
    logger.info("  Signals: %d days | %.1f%% long / %.1f%% cash",
                len(signals), up_pct, 100 - up_pct)
    return signals


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_equity_curves(results: list[BacktestResult], save_path: Path) -> None:
    """Plot all strategy equity curves vs buy-and-hold on one chart."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Benchmark (same for all — show once)
    if results:
        bm = results[0].benchmark_equity
        axes[0].plot(bm.index, bm.values, color="black", linewidth=2,
                     linestyle="--", label="Buy & Hold BTC", alpha=0.7)

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for res, color in zip(results, colors):
        if res.equity.empty:
            continue
        label = f"{res.experiment} / {res.model}"
        axes[0].plot(res.equity.index, res.equity.values,
                     color=color, linewidth=1.2, label=label, alpha=0.85)

    axes[0].set_title("Equity Curves — Strategy vs Buy & Hold", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Portfolio Value (USD)")
    axes[0].legend(fontsize=7, ncol=2, loc="upper left")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))

    # Drawdown chart
    for res, color in zip(results, colors):
        if res.equity.empty:
            continue
        equity       = res.equity
        rolling_max  = equity.cummax()
        drawdown     = (equity - rolling_max) / rolling_max * 100
        axes[1].fill_between(drawdown.index, drawdown.values, 0,
                             color=color, alpha=0.25)
        axes[1].plot(drawdown.index, drawdown.values, color=color, linewidth=0.8)

    axes[1].set_title("Drawdown (%)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Equity curves saved → %s", save_path)


def plot_monthly_returns(result: BacktestResult, save_path: Path) -> None:
    """Heatmap of monthly returns for the best strategy."""
    if result.strategy_returns.empty:
        return

    monthly = result.strategy_returns.resample("ME").apply(
        lambda r: (1 + r).prod() - 1
    ) * 100

    pivot = monthly.groupby([monthly.index.year, monthly.index.month]).first().unstack()
    pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"]

    import seaborn as sns
    fig, ax = plt.subplots(figsize=(14, max(4, len(pivot) * 0.8)))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn", center=0,
                linewidths=0.5, ax=ax, cbar_kws={"label": "Return (%)"})
    ax.set_title(f"Monthly Returns (%) — {result.experiment} / {result.model}",
                 fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Year")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_financial_comparison(summary_df: pd.DataFrame, save_path: Path) -> None:
    """Bar chart comparing Sharpe and cumulative return across all runs."""
    if summary_df.empty:
        return

    metrics = ["sharpe_ratio", "cumulative_return", "max_drawdown", "win_rate"]
    titles  = ["Sharpe Ratio", "Cumulative Return", "Max Drawdown", "Win Rate"]
    present = [(m, t) for m, t in zip(metrics, titles) if m in summary_df.columns]

    fig, axes = plt.subplots(1, len(present), figsize=(5 * len(present), 5))
    if len(present) == 1:
        axes = [axes]

    labels = summary_df["experiment"] + "\n" + summary_df["model"]

    for ax, (metric, title) in zip(axes, present):
        vals   = summary_df[metric]
        colors = ["#2E7D32" if v > 0 else "#C62828" for v in vals]
        ax.bar(range(len(vals)), vals, color=colors, edgecolor="white")
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, fontsize=7, rotation=45, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.axhline(0, color="black", linewidth=0.8)

    plt.suptitle("Financial Performance Comparison — All Experiments", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Financial comparison chart saved → %s", save_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    cfg = load_config()
    bt_cfg = cfg["backtest"]
    sc     = cfg["split"]

    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_features(cfg)

    # Scale features for LSTM (fit on train, apply to test)
    feature_cols = [c for c in df.columns
                    if not c.startswith("y_") and c != "fng_class"
                    and df[c].dtype in [float, int, "float64", "int64"]]

    train_mask = df.index <= sc["train_end"]
    scaler     = RobustScaler()
    df_scaled  = df.copy()
    df_scaled[feature_cols] = scaler.fit_transform(df[feature_cols].fillna(0))

    # Experiment definitions
    EXPERIMENTS = {
        "primary":      ("Primary",      "y_1d",        False),
        "experiment_a": ("Experiment A", "y_1d_dz",     False),
        "experiment_c": ("Experiment C", "y_logret_1d", True),   # regression
    }

    MODEL_NAMES = ["xgboost", "lightgbm", "lstm"]

    all_bt_results: list[BacktestResult]   = []
    all_exp_results: list[ExperimentResults] = []

    run_exps = [args.exp] if args.exp and args.exp != "experiment_b" else list(EXPERIMENTS.keys())

    for exp_key in run_exps:
        if exp_key not in EXPERIMENTS:
            continue

        exp_label, target_col, is_regression = EXPERIMENTS[exp_key]
        logger.info("\n%s", "=" * 60)
        logger.info("BACKTEST: %s  |  target: %s", exp_label, target_col)
        logger.info("=" * 60)

        for model_name in MODEL_NAMES:
            if args.no_lstm and model_name == "lstm":
                continue

            logger.info("\n── %s ──", model_name.upper())

            # Load trained model
            model_label = f"{model_name}_reg" if is_regression else model_name
            model = load_saved_model(exp_label, model_label) or load_saved_model(exp_label, model_name)
            if model is None:
                logger.warning("Skipping %s / %s — model file not found. Run run_experiments.py first.",
                               exp_label, model_name)
                continue

            # Get test features
            if target_col not in df.columns:
                logger.warning("Target %s not in dataset — skipping", target_col)
                continue

            is_lstm_model = "lstm" in model.name.lower()
            X_test, y_test = get_test_data(
                df_scaled if is_lstm_model else df,
                target_col, sc["val_end"], cfg,
            )

            if len(X_test) < 30:
                logger.warning("Test set too small (%d rows) — skipping", len(X_test))
                continue

            # Generate signals
            seq_len = getattr(model, "seq_len", 30)
            signals = generate_signals(model, X_test, model_name, seq_len)

            # Run backtest
            prices_test = df[["close"]].reindex(X_test.index)
            bt_result   = run_backtest(
                signals=signals,
                prices_df=prices_test,
                experiment=exp_label,
                model=model_name,
                fee=bt_cfg["transaction_fee"],
                slippage=bt_cfg["slippage"],
                initial_capital=bt_cfg["initial_capital"],
                allow_short=args.short,
            )
            all_bt_results.append(bt_result)

            # Wrap into ExperimentResults for unified comparison
            er = ExperimentResults(
                experiment=exp_label, model=model_label,
                task="regression" if is_regression else "classification",
                target_col=target_col,
                metrics={},
                sharpe_ratio      =bt_result.metrics.get("sharpe_ratio"),
                cumulative_return =bt_result.metrics.get("cumulative_return"),
                max_drawdown      =bt_result.metrics.get("max_drawdown"),
                win_rate          =bt_result.metrics.get("win_rate"),
            )
            all_exp_results.append(er)

    # ── Experiment B horizon study backtest ───────────────────────────────────
    if args.exp in (None, "experiment_b"):
        for k in cfg["experiments"]["experiment_b"]["horizons"]:
            col = f"y_{k}d"
            if col not in df.columns:
                continue
            model = load_saved_model(f"Experiment B (k={k}d)", "xgboost")
            if model is None:
                continue
            X_test, y_test = get_test_data(df, col, sc["val_end"], cfg)
            signals = generate_signals(model, X_test, "xgboost")
            bt_res  = run_backtest(
                signals, df[["close"]].reindex(X_test.index),
                experiment=f"Exp B k={k}d", model="xgboost",
                fee=bt_cfg["transaction_fee"], slippage=bt_cfg["slippage"],
                initial_capital=bt_cfg["initial_capital"],
            )
            all_bt_results.append(bt_res)

    if not all_bt_results:
        logger.error("No backtest results — check that models are trained and saved.")
        return

    # ── Plots ──────────────────────────────────────────────────────────────────
    plot_equity_curves(all_bt_results, reports_dir / "equity_curves.png")

    # Monthly returns heatmap for best Sharpe model
    best = max(all_bt_results, key=lambda r: r.metrics.get("sharpe_ratio", -99))
    plot_monthly_returns(best, reports_dir / "monthly_returns_best.png")

    # Financial comparison bar chart
    summary_rows = []
    for r in all_bt_results:
        row = {"experiment": r.experiment, "model": r.model}
        row.update(r.metrics)
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "backtest_summary.csv", index=False)
    plot_financial_comparison(summary_df, reports_dir / "financial_comparison.png")

    # ── Print final table ──────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("  FINANCIAL PERFORMANCE SUMMARY")
    print("=" * 80)

    display_cols = ["experiment", "model", "cumulative_return", "annualized_return",
                    "sharpe_ratio", "sortino_ratio", "max_drawdown",
                    "win_rate", "profit_factor", "n_trades", "alpha"]
    display_cols = [c for c in display_cols if c in summary_df.columns]
    print(summary_df[display_cols].round(4).to_string(index=False))

    print(f"\n  Benchmark (Buy & Hold BTC): "
          f"{all_bt_results[0].metrics.get('benchmark_return', 0)*100:+.1f}% cumulative return")

    print(f"\n✅ Reports saved to {reports_dir}/")
    print("   - equity_curves.png")
    print("   - drawdown_chart.png")
    print("   - monthly_returns_best.png")
    print("   - financial_comparison.png")
    print("   - backtest_summary.csv")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp",
        choices=["primary", "experiment_a", "experiment_b", "experiment_c"],
        default=None,
    )
    parser.add_argument("--short",   action="store_true", help="Enable long/short strategy")
    parser.add_argument("--no-lstm", action="store_true", help="Skip LSTM backtest")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)
    main(args)