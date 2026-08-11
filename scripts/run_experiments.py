"""
run_experiments.py
──────────────────
Master experiment runner. Trains all models across all four experiments
and produces a unified comparison table.

Experiments
-----------
  Primary      : 1-day binary direction prediction — all 3 models
  Experiment A : 1-day dead zone (θ=1%)            — all 3 models
  Experiment B : horizon study k=1,5,10,20          — XGBoost only
  Experiment C : log-return regression              — all 3 regressor variants

Usage
-----
    python run_experiments.py                         # run everything
    python run_experiments.py --exp primary           # one experiment
    python run_experiments.py --exp experiment_c      # regression only
    python run_experiments.py --model xgboost         # one model
    python run_experiments.py --no-lstm               # skip LSTM (faster)
    python run_experiments.py --verbose

Outputs
-------
    data/processed/results_primary.csv
    data/processed/results_experiment_a.csv
    data/processed/results_experiment_b.csv
    data/processed/results_experiment_c.csv
    data/processed/results_comparison.csv    ← unified 4×3 table
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.targets import build_all_targets, target_stats
from src.models import XGBoostModel, LightGBMModel, LSTMModel, get_model
from src.models.regressors import REGRESSOR_REGISTRY
from src.evaluation.compare import (
    ExperimentResults, build_comparison_table,
    print_comparison_table, pivot_by_model, save_comparison,
)


# ── Logging ───────────────────────────────────────────────────────────────────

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


# ── Data utilities ─────────────────────────────────────────────────────────────

def load_dataset(cfg: dict) -> pd.DataFrame:
    # Prefer features.csv (104 engineered features) over raw_dataset.csv (22 cols)
    feat_path = PROJECT_ROOT / cfg["paths"]["processed"] / "features.csv"
    raw_path  = PROJECT_ROOT / cfg["paths"]["raw"] / "raw_dataset.csv"

    if feat_path.exists():
        df = pd.read_csv(feat_path, index_col=0, parse_dates=True)
        logging.getLogger(__name__).info(
            "Loaded features.csv: %d rows × %d cols", *df.shape
        )
        return df

    if raw_path.exists():
        logging.getLogger(__name__).warning(
            "features.csv not found — falling back to raw_dataset.csv. "
            "Run feature_engineering.py first for best results."
        )
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        logging.getLogger(__name__).info("Loaded raw_dataset: %d rows × %d cols", *df.shape)
        return df

    raise FileNotFoundError(
        "No dataset found. Run:\n"
        "  python collect_data.py\n"
        "  python feature_engineering.py"
    )


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = {c for c in df.columns if c.startswith("y_") or c == "fng_class"}
    return [c for c in df.columns
            if c not in exclude and df[c].dtype in [float, int, "float64", "int64"]]


def split_data(df, target_col, train_end, val_end, feature_cols):
    """Time-based split. Drops NaN target rows (dead zone / insufficient future)."""
    clean = df[feature_cols + [target_col]].dropna()
    train = clean[clean.index <= train_end]
    val   = clean[(clean.index > train_end) & (clean.index <= val_end)]
    test  = clean[clean.index > val_end]
    return (
        train[feature_cols], train[target_col],
        val[feature_cols],   val[target_col],
        test[feature_cols],  test[target_col],
    )


def scale_features(X_tr, X_vl, X_te):
    """RobustScaler fit on train only — prevents data leakage."""
    scaler   = RobustScaler()
    X_tr_s   = pd.DataFrame(scaler.fit_transform(X_tr), index=X_tr.index, columns=X_tr.columns)
    X_vl_s   = pd.DataFrame(scaler.transform(X_vl),     index=X_vl.index, columns=X_vl.columns)
    X_te_s   = pd.DataFrame(scaler.transform(X_te),     index=X_te.index, columns=X_te.columns)
    return X_tr_s, X_vl_s, X_te_s


# ── Classification experiment ──────────────────────────────────────────────────

def run_classification_experiment(
    df: pd.DataFrame, cfg: dict,
    exp_label: str, target_col: str,
    models_to_run: list[str],
    out_dir: Path,
) -> list[ExperimentResults]:
    """Train all models for one classification experiment."""
    logger = logging.getLogger(__name__)
    logger.info("\n%s", "=" * 65)
    logger.info("EXPERIMENT: %s  |  target: %s", exp_label, target_col)
    logger.info("=" * 65)

    feature_cols = get_feature_cols(df)
    sc           = cfg["split"]
    X_tr, y_tr, X_vl, y_vl, X_te, y_te = split_data(
        df, target_col, sc["train_end"], sc["val_end"], feature_cols
    )
    X_tr_s, X_vl_s, X_te_s = scale_features(X_tr, X_vl, X_te)

    results = []
    for mname in models_to_run:
        logger.info("\n── %s ──", mname.upper())
        model = get_model(mname, params=cfg["models"][mname].get("params", {}))

        if mname == "lstm":
            model.fit(X_tr_s, y_tr, X_vl_s, y_vl)
            proba   = model.predict_proba(X_te_s)
            y_align = y_te.iloc[model.seq_len - 1:]
            metrics = model.evaluate(X_te_s, y_align)
        else:
            model.fit(X_tr, y_tr, X_vl, y_vl)
            metrics = model.evaluate(X_te, y_te)

        # Save model
        save_dir = out_dir / "models" / "saved" / exp_label.replace(" ", "_").lower()
        model.save(save_dir / f"{mname}.pkl")

        r = ExperimentResults(
            experiment=exp_label, model=mname,
            task="classification", target_col=target_col,
            metrics=metrics,
        )
        results.append(r)
        logger.info("  acc=%.3f | auc=%.3f | f1=%.3f | logloss=%.4f",
                    metrics["accuracy"], metrics["roc_auc"],
                    metrics["f1"], metrics["log_loss"])

    return results


# ── Experiment B: horizon study ────────────────────────────────────────────────

def run_horizon_study(
    df: pd.DataFrame, cfg: dict, out_dir: Path,
) -> list[ExperimentResults]:
    """XGBoost trained at each horizon. Returns one result per horizon."""
    logger   = logging.getLogger(__name__)
    horizons = cfg["experiments"]["experiment_b"]["horizons"]
    sc       = cfg["split"]
    feature_cols = get_feature_cols(df)

    logger.info("\n%s", "=" * 65)
    logger.info("EXPERIMENT B — Horizon Study  k = %s", horizons)
    logger.info("=" * 65)

    results = []
    for k in horizons:
        col = f"y_{k}d"
        if col not in df.columns:
            continue
        logger.info("\n── k=%d days ──", k)

        X_tr, y_tr, X_vl, y_vl, X_te, y_te = split_data(
            df, col, sc["train_end"], sc["val_end"], feature_cols
        )
        model = XGBoostModel(params=cfg["models"]["xgboost"].get("params", {}))
        model.fit(X_tr, y_tr, X_vl, y_vl)
        metrics = model.evaluate(X_te, y_te)

        # Save feature importance per horizon
        fi = model.feature_importance()
        fi.head(20).to_csv(out_dir / "reports" / f"fi_horizon_{k}d.csv")

        r = ExperimentResults(
            experiment=f"Experiment B (k={k}d)",
            model="xgboost", task="classification",
            target_col=col, metrics=metrics,
        )
        results.append(r)
        logger.info("  k=%2d | acc=%.3f | auc=%.3f", k, metrics["accuracy"], metrics["roc_auc"])

    return results


# ── Experiment C: regression ───────────────────────────────────────────────────

def run_regression_experiment(
    df: pd.DataFrame, cfg: dict,
    models_to_run: list[str],
    out_dir: Path,
) -> list[ExperimentResults]:
    """
    Train regression models to predict 1-day log-return.

    Key design: same train/val/test split and same features as classification
    experiments. Only the target column and model type change.
    This makes the comparison between Experiment C and Primary a true
    apples-to-apples test of classification vs. regression formulation.
    """
    logger = logging.getLogger(__name__)
    target_col = "y_logret_1d"

    logger.info("\n%s", "=" * 65)
    logger.info("EXPERIMENT C — Log-Return Regression  |  target: %s", target_col)
    logger.info("=" * 65)
    logger.info(
        "NOTE: We predict log-return, not raw price.\n"
        "      Direction is derived as sign(predicted_return).\n"
        "      Naive baseline: always predict return = 0."
    )

    feature_cols = get_feature_cols(df)
    sc           = cfg["split"]
    X_tr, y_tr, X_vl, y_vl, X_te, y_te = split_data(
        df, target_col, sc["train_end"], sc["val_end"], feature_cols
    )
    X_tr_s, X_vl_s, X_te_s = scale_features(X_tr, X_vl, X_te)

    results = []
    for mname in models_to_run:
        logger.info("\n── %s (regressor) ──", mname.upper())
        reg_cls = REGRESSOR_REGISTRY[mname]
        model   = reg_cls(params=cfg["models"][mname].get("params", {}))

        if mname == "lstm":
            model.fit(X_tr_s, y_tr, X_vl_s, y_vl)
            y_align = y_te.iloc[model.seq_len - 1:]
            metrics = model.evaluate(X_te_s, y_align)
        else:
            model.fit(X_tr, y_tr, X_vl, y_vl)
            metrics = model.evaluate(X_te, y_te)

        save_dir = out_dir / "models" / "saved" / "experiment_c"
        model.save(save_dir / f"{mname}_reg.pkl")

        r = ExperimentResults(
            experiment="Experiment C",
            model=f"{mname}_reg",
            task="regression",
            target_col=target_col,
            metrics=metrics,
        )
        results.append(r)
        logger.info(
            "  dir_acc=%.3f | rmse=%.5f | r2=%.4f | skill=%.4f",
            metrics["directional_acc"], metrics["rmse"],
            metrics["r2"], metrics["skill_score"],
        )

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    logger = logging.getLogger("run_experiments")
    cfg    = load_config()
    out    = PROJECT_ROOT

    for d in ["data/processed", "models/saved", "reports"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(cfg)
    df     = build_all_targets(raw_df, cfg)

    logger.info("\nTarget overview:\n%s", target_stats(df).to_string())

    all_models = ["xgboost", "lightgbm", "lstm"]
    if args.no_lstm:
        all_models = ["xgboost", "lightgbm"]
    if args.model:
        all_models = [args.model]

    all_results: list[ExperimentResults] = []

    # ── Primary ───────────────────────────────────────────────────────────────
    if args.exp in (None, "primary"):
        res = run_classification_experiment(
            df, cfg, "Primary", "y_1d", all_models, out
        )
        all_results.extend(res)
        pd.DataFrame([r.to_row() for r in res]).to_csv(
            out / "data/processed/results_primary.csv", index=False
        )

    # ── Experiment A ──────────────────────────────────────────────────────────
    if args.exp in (None, "experiment_a"):
        res = run_classification_experiment(
            df, cfg, "Experiment A", "y_1d_dz", all_models, out
        )
        all_results.extend(res)
        pd.DataFrame([r.to_row() for r in res]).to_csv(
            out / "data/processed/results_experiment_a.csv", index=False
        )

    # ── Experiment B ──────────────────────────────────────────────────────────
    if args.exp in (None, "experiment_b"):
        res = run_horizon_study(df, cfg, out)
        all_results.extend(res)
        pd.DataFrame([r.to_row() for r in res]).to_csv(
            out / "data/processed/results_experiment_b.csv", index=False
        )

    # ── Experiment C ──────────────────────────────────────────────────────────
    if args.exp in (None, "experiment_c"):
        res = run_regression_experiment(df, cfg, all_models, out)
        all_results.extend(res)
        pd.DataFrame([r.to_row() for r in res]).to_csv(
            out / "data/processed/results_experiment_c.csv", index=False
        )

    # ── Unified comparison ────────────────────────────────────────────────────
    if all_results:
        comp = build_comparison_table(all_results)
        print_comparison_table(comp)

        logger.info("\n── Pivot: directional accuracy by model ──")
        pivot = pivot_by_model(comp, "directional_acc")
        if not pivot.empty:
            print(pivot.to_string())

        save_comparison(comp, out / "data/processed/results_comparison.csv")
        logger.info("\n✅ All results saved to data/processed/")
        logger.info("Next step: python backtest.py")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all BTC prediction experiments.")
    parser.add_argument(
        "--exp",
        choices=["primary", "experiment_a", "experiment_b", "experiment_c"],
        default=None, help="Run one experiment only (default: all)"
    )
    parser.add_argument(
        "--model", choices=["xgboost", "lightgbm", "lstm"], default=None,
        help="Run one model only"
    )
    parser.add_argument(
        "--no-lstm", action="store_true", help="Skip LSTM (much faster)"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true"
    )
    args = parser.parse_args()
    setup_logging(args.verbose)
    main(args)