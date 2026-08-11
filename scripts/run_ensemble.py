"""
run_ensemble.py
───────────────
Two complementary strategies to improve on individual model performance:

STRATEGY 1 — STACKING ENSEMBLE
  Train a meta-learner (Logistic Regression) on out-of-fold validation
  predictions from XGBoost + LightGBM + LSTM, then evaluate on the held-out
  test set. Two stacking variants are compared:
    - Stack-3: all three base models
    - Stack-2: XGBoost + LightGBM only (excludes LSTM if it hurts)
  The meta-learner is tuned with Optuna (50 trials) on val AUC.

STRATEGY 2 — CONFIDENCE THRESHOLDING
  Only generate a long/cash signal when the ensemble's predicted P(up)
  exceeds a high or low confidence threshold. Days with uncertain predictions
  hold the previous position (forward-fill). This trades coverage for
  precision — fewer signals, but higher-quality ones.
  A sweep from threshold=0.05 to 0.30 reports accuracy and coverage at
  each level to find the optimal operating point.

Both strategies then run through the same backtesting engine as backtest.py
(src/backtest/engine.py) for consistent, comparable results.

Usage
-----
    python run_ensemble.py            # run everything
    python run_ensemble.py --no-tune  # skip Optuna (use default LR params)

Outputs
-------
    reports/ensemble_equity_curves.png
    reports/ensemble_threshold_sweep.png
    reports/ensemble_summary.csv
"""

import argparse
import logging
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.backtest.engine import run_backtest, BacktestResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading and splitting
# ─────────────────────────────────────────────────────────────────────────────

def load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "config.yaml") as f:
        return yaml.safe_load(f)


def load_and_split(cfg: dict):
    """
    Load features.csv and return scaled train/val/test splits.

    Scaler is fit ONLY on train data to prevent data leakage.
    Returns both the scaled DataFrames (for model prediction) and
    the raw df (for the backtest price column).
    """
    feat_path = PROJECT_ROOT / cfg["paths"]["processed"] / "features.csv"
    df = pd.read_csv(feat_path, index_col=0, parse_dates=True)
    logger.info("Loaded features.csv: %d rows × %d cols", *df.shape)

    target = "y_1d"
    feature_cols = [
        c for c in df.columns
        if not c.startswith("y_") and c != "fng_class"
        and df[c].dtype in ["float64", "int64", float, int]
    ]

    train_end = pd.Timestamp(cfg["split"]["train_end"])
    val_end   = pd.Timestamp(cfg["split"]["val_end"])

    df_train = df[df.index <= train_end]
    df_val   = df[(df.index > train_end) & (df.index <= val_end)]
    df_test  = df[df.index > val_end]

    X_train = df_train[feature_cols].dropna()
    X_val   = df_val[feature_cols].dropna()
    X_test  = df_test[feature_cols].dropna()

    y_train = df_train[target].reindex(X_train.index)
    y_val   = df_val[target].reindex(X_val.index)
    y_test  = df_test[target].reindex(X_test.index)

    scaler = RobustScaler()
    X_train_sc = pd.DataFrame(scaler.fit_transform(X_train),
                               index=X_train.index, columns=feature_cols)
    X_val_sc   = pd.DataFrame(scaler.transform(X_val),
                               index=X_val.index,   columns=feature_cols)
    X_test_sc  = pd.DataFrame(scaler.transform(X_test),
                               index=X_test.index,  columns=feature_cols)

    logger.info("Split sizes → train: %d | val: %d | test: %d",
                len(X_train), len(X_val), len(X_test))

    # Return raw df too (for close prices in backtest)
    return X_train_sc, X_val_sc, X_test_sc, y_train, y_val, y_test, df


# ─────────────────────────────────────────────────────────────────────────────
# Load saved base models
# ─────────────────────────────────────────────────────────────────────────────

def load_base_models(cfg: dict) -> dict:
    """
    Load XGBoost, LightGBM, and LSTM from the primary experiment's saved folder.
    Uses the same loading logic as backtest.py.
    """
    model_dir = PROJECT_ROOT / cfg["paths"]["models"] / "primary"
    models = {}

    for name in ("xgboost", "lightgbm"):
        path = model_dir / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
            logger.info("✅ Loaded %s", name)
        else:
            logger.warning("Model not found: %s", path)

    lstm_path = model_dir / "lstm.pkl"
    if lstm_path.exists():
        try:
            from src.models.lstm_model import LSTMModel
            models["lstm"] = LSTMModel.load(lstm_path)
            logger.info("✅ Loaded LSTM")
        except Exception as e:
            logger.warning("Failed to load LSTM: %s", e)
    else:
        logger.warning("LSTM model not found: %s", lstm_path)

    return models


# ─────────────────────────────────────────────────────────────────────────────
# Probability predictions
# ─────────────────────────────────────────────────────────────────────────────

def get_probabilities(models: dict, X: pd.DataFrame) -> dict[str, pd.Series]:
    """
    Extract P(up) from each base model.

    LSTM produces (n - seq_len + 1) predictions — aligned to the last rows
    of X by index. XGBoost / LightGBM produce n predictions.
    """
    probs = {}
    for name, model in models.items():
        try:
            if name == "lstm":
                raw   = model.predict_proba(X)          # shorter array
                idx   = X.index[len(X) - len(raw):]     # align from the end
                probs[name] = pd.Series(raw, index=idx, name=name)
            else:
                raw   = model.predict_proba(X)
                probs[name] = pd.Series(raw, index=X.index, name=name)
            logger.info("  %s → %d predictions", name, len(probs[name]))
        except Exception as e:
            logger.error("  Prediction failed for %s: %s", name, e)
    return probs


def build_stack_matrix(
    probs: dict[str, pd.Series],
    y: pd.Series,
    models_to_use: list[str],
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Intersect prediction indices across selected models and return
    the stacking feature matrix and aligned labels.
    """
    selected = {k: v for k, v in probs.items() if k in models_to_use}
    common   = None
    for s in selected.values():
        common = s.index if common is None else common.intersection(s.index)

    X_stack = pd.DataFrame({k: selected[k].loc[common] for k in selected})
    y_align = y.reindex(common).dropna()
    X_stack = X_stack.reindex(y_align.index)

    logger.info("  Stack matrix: %d rows × %d models", *X_stack.shape)
    return X_stack, y_align


# ─────────────────────────────────────────────────────────────────────────────
# Meta-learner: Logistic Regression with Optuna tuning
# ─────────────────────────────────────────────────────────────────────────────

def tune_meta_learner(
    X_val_stack: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int = 50,
) -> tuple[LogisticRegression, dict, float]:
    """
    Find best Logistic Regression hyperparameters using Optuna.

    We optimise on the VALIDATION set (which was not used to train the
    base models). This is the standard stacking protocol — each layer sees
    different data.

    Returns the fitted meta-learner, best params, and best val AUC.
    """
    logger.info("Tuning meta-learner | %d trials...", n_trials)

    def objective(trial: optuna.Trial) -> float:
        C       = trial.suggest_float("C", 1e-4, 50.0, log=True)
        penalty = trial.suggest_categorical("penalty", ["l1", "l2"])
        clf = LogisticRegression(
            C=C, penalty=penalty, solver="liblinear",
            max_iter=1000, random_state=42,
        )
        clf.fit(X_val_stack, y_val)
        return roc_auc_score(y_val, clf.predict_proba(X_val_stack)[:, 1])

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = study.best_params
    logger.info("  Best params: C=%.4f, penalty=%s | val AUC=%.4f",
                best["C"], best["penalty"], study.best_value)

    meta = LogisticRegression(
        C=best["C"], penalty=best["penalty"],
        solver="liblinear", max_iter=1000, random_state=42,
    )
    meta.fit(X_val_stack, y_val)
    return meta, best, study.best_value


# ─────────────────────────────────────────────────────────────────────────────
# Confidence thresholding
# ─────────────────────────────────────────────────────────────────────────────

def apply_threshold(probs: pd.Series, threshold: float) -> pd.Series:
    """
    Convert probabilities to signals using a symmetric confidence margin.

    threshold = distance from 0.5 on each side:
      threshold=0.0 → always signal (normal behaviour)
      threshold=0.1 → signal if P > 0.60 or P < 0.40
      threshold=0.2 → signal if P > 0.70 or P < 0.30  (high conviction)

    Uncertain days (|P - 0.5| < threshold) produce NaN, which is
    forward-filled to hold the previous position.

    We start with position=0 (cash) before the first confident signal.
    """
    high = 0.5 + threshold
    low  = 0.5 - threshold

    sig = pd.Series(np.nan, index=probs.index, dtype=float)
    sig[probs >= high] = 1.0
    sig[probs <= low]  = 0.0
    sig = sig.ffill().fillna(0.0)   # hold last position; start in cash
    return sig


def threshold_sweep(
    probs: pd.Series,
    y_true: pd.Series,
    thresholds: list[float],
) -> pd.DataFrame:
    """
    For each threshold, compute:
      - coverage: fraction of days with a confident signal
      - accuracy: directional accuracy on those days
    """
    rows = []
    for t in thresholds:
        high = 0.5 + t
        low  = 0.5 - t
        mask = (probs >= high) | (probs <= low)
        cov  = mask.mean()

        if mask.sum() >= 10:
            y_m = y_true.reindex(probs.index).loc[mask]
            p_m = (probs[mask] >= 0.5).astype(int)
            acc = accuracy_score(y_m.dropna(), p_m.reindex(y_m.dropna().index))
        else:
            acc = np.nan

        pct_long  = (probs[mask] >= high).sum() / max(mask.sum(), 1)
        pct_cash  = (probs[mask] <= low).sum()  / max(mask.sum(), 1)

        rows.append({
            "threshold":  t,
            "high_cut":   round(high, 2),
            "low_cut":    round(low,  2),
            "coverage":   round(cov,  4),
            "pct_long":   round(pct_long, 4),
            "pct_cash":   round(pct_cash, 4),
            "accuracy":   round(acc,  4) if not np.isnan(acc) else np.nan,
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Reporting helpers
# ─────────────────────────────────────────────────────────────────────────────

def eval_metrics(y_true: pd.Series, probs: pd.Series, label: str = "") -> tuple:
    common  = y_true.index.intersection(probs.index)
    y_clean = y_true.loc[common].dropna()          # drop NaN targets (last row)
    p_clean = probs.loc[y_clean.index]
    auc = roc_auc_score(y_clean, p_clean)
    acc = accuracy_score(y_clean, (p_clean >= 0.5).astype(int))
    logger.info("  %-35s | AUC: %.4f | Accuracy: %.4f", label, auc, acc)
    return auc, acc


def plot_equity_curves(results: list[BacktestResult], save_path: Path) -> None:
    """Equity curves + drawdowns for all ensemble strategies."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

    # Benchmark
    bm = results[0].benchmark_equity
    axes[0].plot(bm.index, bm.values, color="black", linewidth=2,
                 linestyle="--", label="Buy & Hold BTC", alpha=0.8)

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    for res, color in zip(results, colors):
        if res.equity.empty:
            continue
        lbl = f"{res.model}  [{res.metrics.get('cumulative_return', 0)*100:+.1f}%]"
        axes[0].plot(res.equity.index, res.equity.values,
                     color=color, linewidth=1.4, label=lbl, alpha=0.85)

    axes[0].set_title("Ensemble Strategies — Equity Curves", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Portfolio Value (USD)")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    axes[0].legend(fontsize=8, ncol=2)
    axes[0].grid(True, alpha=0.3)

    for res, color in zip(results, colors):
        if res.equity.empty:
            continue
        dd = (res.equity - res.equity.cummax()) / res.equity.cummax() * 100
        axes[1].fill_between(dd.index, dd.values, 0, color=color, alpha=0.2)
        axes[1].plot(dd.index, dd.values, color=color, linewidth=0.8)

    axes[1].set_title("Drawdown (%)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Equity curves saved → %s", save_path)


def plot_threshold_sweep(sweep_df: pd.DataFrame, save_path: Path) -> None:
    """Dual-axis plot: accuracy and coverage vs confidence threshold."""
    fig, ax1 = plt.subplots(figsize=(10, 5))

    ax1.plot(sweep_df["threshold"], sweep_df["accuracy"] * 100,
             "b-o", linewidth=2, markersize=7, label="Directional Accuracy (%)")
    ax1.axhline(50, color="gray", linestyle="--", linewidth=1, label="Random baseline (50%)")
    ax1.set_xlabel("Confidence Threshold (distance from 0.5)", fontsize=12)
    ax1.set_ylabel("Accuracy on Signal Days (%)", color="blue", fontsize=11)
    ax1.tick_params(axis="y", labelcolor="blue")

    ax2 = ax1.twinx()
    ax2.bar(sweep_df["threshold"], sweep_df["coverage"] * 100,
            width=0.018, alpha=0.3, color="gray", label="Coverage (%)")
    ax2.set_ylabel("Coverage (% of days with signal)", color="gray", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="gray")

    ax1.set_title("Confidence Thresholding: Accuracy vs Coverage",
                  fontsize=13, fontweight="bold")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info("Threshold sweep saved → %s", save_path)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(tune: bool = True):
    cfg = load_config()
    bt_cfg = cfg["backtest"]

    # ── 1. Load data ────────────────────────────────────────────────────────
    logger.info("\n%s\nLOADING DATA\n%s", "=" * 60, "=" * 60)
    X_train, X_val, X_test, y_train, y_val, y_test, df_raw = load_and_split(cfg)
    prices_test = df_raw[["close"]].reindex(X_test.index)

    # ── 2. Load base models ─────────────────────────────────────────────────
    logger.info("\n%s\nLOADING BASE MODELS\n%s", "=" * 60, "=" * 60)
    models = load_base_models(cfg)

    if len(models) < 2:
        logger.error("Need at least 2 base models. Run run_experiments.py first.")
        return

    # ── 3. Generate base model predictions ─────────────────────────────────
    logger.info("\n%s\nBASE MODEL PREDICTIONS\n%s", "=" * 60, "=" * 60)
    logger.info("Validation set:")
    val_probs  = get_probabilities(models, X_val)
    logger.info("Test set:")
    test_probs = get_probabilities(models, X_test)

    # ── 4. Base model performance + probability distribution ───────────────
    logger.info("\n%s\nBASE MODEL PERFORMANCE & PROBABILITY DISTRIBUTION (test)\n%s",
                "=" * 60, "=" * 60)
    logger.info("  %-12s  AUC     Acc     min(P)  mean(P)  max(P)  std(P)  %%>0.5",
                "model")
    for name, prob in test_probs.items():
        auc, acc = eval_metrics(y_test, prob, label=name)
        common = y_test.index.intersection(prob.index)
        p = prob.loc[common]
        logger.info("  %-12s  %.4f  %.4f  %.4f  %.4f   %.4f  %.4f  %.1f%%",
                    name, auc, acc,
                    p.min(), p.mean(), p.max(), p.std(),
                    (p > 0.5).mean() * 100)

    # ── 5. Simple-average ensemble (primary approach) ───────────────────────
    #
    # WHY SIMPLE AVERAGE INSTEAD OF TRAINED META-LEARNER:
    #   A trained meta-learner (Logistic Regression) is fit on the validation
    #   set (2022 — a severe bear market). It learns the 2022 regime and
    #   produces systematically bearish predictions on the 2023-2026 test
    #   period (strong bull). This regime mismatch inverts signals.
    #
    #   Simple averaging adds no learned regime bias and is more robust
    #   across non-stationary financial time series.
    #
    # We still train and report the meta-learner as a NEGATIVE RESULT —
    # it documents the distribution shift problem explicitly.
    # ────────────────────────────────────────────────────────────────────────
    logger.info("\n%s\nSIMPLE-AVERAGE ENSEMBLE (primary approach)\n%s",
                "=" * 60, "=" * 60)

    tree_models = [m for m in models if m != "lstm"]
    all_models  = list(models.keys())

    # Align on common index for each variant
    def average_probs(probs_dict, names):
        common = None
        for n in names:
            idx = probs_dict[n].index
            common = idx if common is None else common.intersection(idx)
        df_p = pd.concat([probs_dict[n].loc[common] for n in names], axis=1)
        return df_p.mean(axis=1)

    avg2 = average_probs(test_probs, tree_models)  # XGB + LGB
    avg3 = average_probs(test_probs, all_models)   # XGB + LGB + LSTM (shorter index)

    eval_metrics(y_test, avg2, label="  Avg-2 (XGB+LGB)")
    if "lstm" in models:
        eval_metrics(y_test, avg3, label="  Avg-3 (XGB+LGB+LSTM)")

    logger.info("  Avg-2 prob dist: min=%.4f  mean=%.4f  max=%.4f  std=%.4f  %%>0.5=%.1f%%",
                avg2.min(), avg2.mean(), avg2.max(), avg2.std(),
                (avg2 > 0.5).mean() * 100)

    # ── 6. Meta-learner (kept as comparison / negative result) ─────────────
    logger.info("\n%s\nMETA-LEARNER (Logistic Regression) — comparison\n%s",
                "=" * 60, "=" * 60)
    logger.info("  NOTE: trained on 2022 (bear) val → expect regime mismatch on test")

    n_trials = 50 if tune else 1

    X_val_s2,  y_val_s2  = build_stack_matrix(val_probs,  y_val,  tree_models)
    X_test_s2, y_test_s2 = build_stack_matrix(test_probs, y_test, tree_models)

    meta2, params2, val_auc2 = tune_meta_learner(X_val_s2, y_val_s2, n_trials)
    prob_meta2 = pd.Series(
        meta2.predict_proba(X_test_s2)[:, 1], index=X_test_s2.index
    )
    auc_meta, _ = eval_metrics(y_test_s2, prob_meta2, label="  LR meta-learner (XGB+LGB)")
    logger.info("  meta prob dist: min=%.4f  mean=%.4f  max=%.4f  %%>0.5=%.1f%%",
                prob_meta2.min(), prob_meta2.mean(), prob_meta2.max(),
                (prob_meta2 > 0.5).mean() * 100)
    if (prob_meta2 > 0.5).mean() < 0.10:
        logger.warning("  ⚠ Meta-learner predicts bearish >90%% of time → "
                       "regime mismatch confirmed (val=2022 bear ≠ test=2023+)")

    # Save meta-learner
    save_path = PROJECT_ROOT / cfg["paths"]["models"] / "primary" / "meta_stack2.pkl"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "wb") as f:
        pickle.dump({"meta": meta2, "params": params2,
                     "val_auc": val_auc2, "test_auc": auc_meta}, f)

    # ── 7. Confidence threshold sweep ───────────────────────────────────────
    #
    # Applied to the simple average (Avg-2) and the best single model (XGBoost).
    # If both models cluster near 0.5, all thresholds > 0 will show 0% coverage.
    # This is itself a finding: these models do not express high-confidence
    # signals at the 1-day horizon.
    # ────────────────────────────────────────────────────────────────────────
    logger.info("\n%s\nCONFIDENCE THRESHOLD SWEEP\n%s", "=" * 60, "=" * 60)
    thresholds = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]

    logger.info("  Avg-2 ensemble (XGB+LGB):")
    sweep_avg2 = threshold_sweep(avg2, y_test, thresholds)
    for _, row in sweep_avg2.iterrows():
        logger.info("    t=%.2f (P>%.2f|P<%.2f)  cov=%5.1f%%  acc=%.4f",
                    row["threshold"], row["high_cut"], row["low_cut"],
                    row["coverage"] * 100,
                    row["accuracy"] if not np.isnan(row["accuracy"]) else 0)

    logger.info("  XGBoost only (most active model):")
    sweep_xgb = threshold_sweep(test_probs["xgboost"], y_test, thresholds)
    for _, row in sweep_xgb.iterrows():
        logger.info("    t=%.2f (P>%.2f|P<%.2f)  cov=%5.1f%%  acc=%.4f",
                    row["threshold"], row["high_cut"], row["low_cut"],
                    row["coverage"] * 100,
                    row["accuracy"] if not np.isnan(row["accuracy"]) else 0)

    sweep_avg2.to_csv(REPORTS_DIR / "ensemble_threshold_sweep.csv", index=False)

    # ── 8. Backtest ─────────────────────────────────────────────────────────
    logger.info("\n%s\nBACKTEST\n%s", "=" * 60, "=" * 60)
    bt_results: list[BacktestResult] = []

    def bt(signals: pd.Series, label: str) -> BacktestResult:
        prices = df_raw[["close"]].reindex(signals.index)
        r = run_backtest(
            signals=signals,
            prices_df=prices,
            experiment="Ensemble",
            model=label,
            fee=bt_cfg["transaction_fee"],
            slippage=bt_cfg["slippage"],
            initial_capital=bt_cfg["initial_capital"],
        )
        bt_results.append(r)
        return r

    def log_signal_stats(sig: pd.Series, label: str):
        pct_long = (sig == 1.0).mean() * 100
        logger.info("  [%s] %d days | %.1f%% long / %.1f%% cash",
                    label, len(sig), pct_long, 100 - pct_long)

    # 8a. Base models
    for name, prob in test_probs.items():
        sig = (prob >= 0.5).astype(float)
        log_signal_stats(sig, f"Base {name}")
        bt(sig, f"Base {name}")

    # 8b. Simple averages
    sig_avg2 = (avg2 >= 0.5).astype(float)
    log_signal_stats(sig_avg2, "Avg-2 (XGB+LGB)")
    bt(sig_avg2, "Avg-2 (XGB+LGB)")

    if "lstm" in models:
        sig_avg3 = (avg3 >= 0.5).astype(float)
        log_signal_stats(sig_avg3, "Avg-3 (XGB+LGB+LSTM)")
        bt(sig_avg3, "Avg-3 (XGB+LGB+LSTM)")

    # 8c. Meta-learner (negative result baseline)
    sig_meta = (prob_meta2 >= 0.5).astype(float)
    log_signal_stats(sig_meta, "LR meta-learner")
    bt(sig_meta, "LR meta (regime-mismatch)")

    # 8d. Confidence thresholding on XGBoost (most active model, most spread)
    for t in [0.02, 0.05, 0.08]:
        sig = apply_threshold(test_probs["xgboost"], t)
        log_signal_stats(sig, f"XGB thresh P>{0.5+t:.2f}")
        bt(sig, f"XGB (P>{0.5+t:.2f})")

    # 8e. Confidence thresholding on Avg-2
    for t in [0.02, 0.05]:
        sig = apply_threshold(avg2, t)
        log_signal_stats(sig, f"Avg-2 thresh P>{0.5+t:.2f}")
        bt(sig, f"Avg-2 (P>{0.5+t:.2f})")

    # ── 9. Summary table ────────────────────────────────────────────────────
    logger.info("\n%s", "=" * 90)
    logger.info("  ENSEMBLE RESULTS SUMMARY")
    logger.info("=" * 90)

    rows = []
    for r in bt_results:
        m = r.metrics
        rows.append({
            "strategy":   r.model,
            "cum_return": f"{m.get('cumulative_return', 0)*100:+.1f}%",
            "sharpe":     f"{m.get('sharpe_ratio', 0):.3f}",
            "max_dd":     f"{m.get('max_drawdown', 0)*100:.1f}%",
            "win_rate":   f"{m.get('win_rate', 0)*100:.1f}%",
            "trades":     m.get("n_trades", 0),
            "alpha":      f"{m.get('alpha', 0)*100:+.1f}%",
        })

    summary_df = pd.DataFrame(rows)
    print("\n" + summary_df.to_string(index=False))
    summary_df.to_csv(REPORTS_DIR / "ensemble_summary.csv", index=False)

    # ── 10. Plots ────────────────────────────────────────────────────────────
    plot_equity_curves(
        [r for r in bt_results if not r.equity.empty],
        REPORTS_DIR / "ensemble_equity_curves.png",
    )
    plot_threshold_sweep(sweep_avg2, REPORTS_DIR / "ensemble_threshold_sweep.png")

    logger.info("\n✅ Done. All results saved to %s", REPORTS_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-tune", action="store_true",
                        help="Skip Optuna tuning (use default LR params)")
    args = parser.parse_args()
    main(tune=not args.no_tune)