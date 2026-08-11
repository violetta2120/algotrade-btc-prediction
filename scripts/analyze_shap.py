"""
analyze_shap.py
───────────────
Runner: load saved models → compute SHAP → save all plots and CSVs.

Must be run AFTER run_experiments.py (models must be saved).

Usage
-----
    python analyze_shap.py                       # all experiments + all models
    python analyze_shap.py --exp primary         # one experiment
    python analyze_shap.py --model xgboost       # one model
    python analyze_shap.py --no-lstm             # skip LSTM (no TreeExplainer)
    python analyze_shap.py --top-features 5      # dependence plots for top 5
    python analyze_shap.py --verbose

Outputs (in reports/shap/)
--------------------------
    shap_{model}_{exp}_beeswarm.png      ← dot cloud showing per-sample impact
    shap_{model}_{exp}_bar.png           ← ranked mean |SHAP| per feature
    shap_{model}_{exp}_dependence_*.png  ← SHAP vs feature value for top N
    shap_{model}_{exp}_waterfall_*.png   ← single-sample decomposition
    shap_{model}_{exp}_importance.csv    ← importances table (for the report)
    shap_cross_model_comparison.png      ← side-by-side top-10 across models
"""

import argparse
import logging
import pickle
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.targets import build_all_targets
from src.evaluation.shap_analysis import run_full_shap_analysis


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


# ── Load saved model ──────────────────────────────────────────────────────────

def load_model(exp_label: str, model_name: str) -> object:
    """
    Try multiple path patterns used by run_experiments.py.
    Returns None if not found.
    """
    base = PROJECT_ROOT / "models" / "saved"
    patterns = [
        base / exp_label / f"{model_name}.pkl",
        base / exp_label.replace(" ", "_").lower() / f"{model_name}.pkl",
        base / "experiment_c" / f"{model_name}_reg.pkl",
    ]
    for p in patterns:
        if p.exists():
            with open(p, "rb") as f:
                return pickle.load(f)
    logging.getLogger(__name__).warning(
        "Model not found for %s / %s — run run_experiments.py first.", exp_label, model_name
    )
    return None


# ── Data preparation ──────────────────────────────────────────────────────────

def get_feature_cols(df: pd.DataFrame) -> list:
    exclude = {c for c in df.columns if c.startswith("y_") or c == "fng_class"}
    return [c for c in df.columns
            if c not in exclude and df[c].dtype in [float, int, "float64", "int64"]]


def get_test_set(
    df: pd.DataFrame, target_col: str, feature_cols: list, cfg: dict,
    scale: bool = False,
) -> tuple:
    """Return (X_test, y_test) and optionally scaled versions."""
    sc    = cfg["split"]
    clean = df[feature_cols + [target_col]].dropna()
    test  = clean[clean.index > sc["val_end"]]

    X_te = test[feature_cols]
    y_te = test[target_col]

    if scale:
        train = clean[clean.index <= sc["train_end"]]
        scaler = RobustScaler()
        scaler.fit(train[feature_cols])
        X_te_s = pd.DataFrame(scaler.transform(X_te), index=X_te.index, columns=feature_cols)
        return X_te_s, y_te

    return X_te, y_te


# ── Cross-model comparison plot ───────────────────────────────────────────────

def plot_cross_model_comparison(
    importances: dict,   # {label → pd.Series(feature → mean_abs_shap)}
    save_path: Path,
    top_n: int = 12,
) -> None:
    """
    Side-by-side bar chart comparing top-N SHAP features across models.
    Shows which features are universally important vs model-specific.
    """
    if not importances:
        return

    # Compute union of top features across all models
    all_top = set()
    for series in importances.values():
        all_top.update(series.head(top_n).index.tolist())

    all_top = list(all_top)
    n_models = len(importances)
    width     = 0.8 / max(n_models, 1)
    x         = np.arange(len(all_top))

    fig, ax = plt.subplots(figsize=(14, max(6, len(all_top) * 0.45)))
    colors   = ["#1565C0", "#C62828", "#2E7D32", "#6A1B9A", "#E65100"]

    for i, (label, series) in enumerate(importances.items()):
        vals = [series.get(f, 0.0) for f in all_top]
        offset = (i - n_models / 2 + 0.5) * width
        ax.barh(x + offset, vals, height=width * 0.9,
                label=label, color=colors[i % len(colors)], alpha=0.85)

    ax.set_yticks(x)
    ax.set_yticklabels(all_top, fontsize=9)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Cross-Model Feature Importance Comparison (SHAP)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logging.getLogger(__name__).info("Cross-model comparison saved → %s", save_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    logger = logging.getLogger("analyze_shap")
    cfg    = load_config()

    # ── Load features ─────────────────────────────────────────────────────────
    feat_path = PROJECT_ROOT / cfg["paths"]["processed"] / "features.csv"
    raw_path  = PROJECT_ROOT / cfg["paths"]["raw"] / "raw_dataset.csv"

    if feat_path.exists():
        df = pd.read_csv(feat_path, index_col=0, parse_dates=True)
        logger.info("Loaded features.csv: %d rows × %d cols", *df.shape)
    elif raw_path.exists():
        logger.warning("features.csv not found — using raw_dataset.csv")
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        df = build_all_targets(df, cfg)
    else:
        logger.error("No data found. Run collect_data.py and feature_engineering.py first.")
        sys.exit(1)

    feature_cols = get_feature_cols(df)
    shap_dir     = PROJECT_ROOT / cfg["paths"]["reports"] / "shap"
    shap_dir.mkdir(parents=True, exist_ok=True)

    # ── Experiments × models to analyse ──────────────────────────────────────
    exp_configs = {
        "primary":      {"target": "y_1d",       "label": "primary",       "scale": False},
        "experiment_a": {"target": "y_1d_dz",    "label": "experiment_a",  "scale": False},
        "experiment_c": {"target": "y_logret_1d","label": "experiment_c",  "scale": False},
    }

    models_to_run = ["xgboost", "lightgbm"]
    if not args.no_lstm:
        models_to_run.append("lstm")
    if args.model:
        models_to_run = [args.model]

    exps_to_run = list(exp_configs.keys())
    if args.exp:
        exps_to_run = [args.exp]

    # ── Run SHAP for each combination ─────────────────────────────────────────
    all_importances = {}    # label → pd.Series

    for exp_key in exps_to_run:
        ecfg = exp_configs[exp_key]
        target_col = ecfg["target"]

        if target_col not in df.columns:
            logger.warning("Target %s not in dataset — skipping %s", target_col, exp_key)
            continue

        X_te, y_te = get_test_set(
            df, target_col, feature_cols, cfg, scale=ecfg["scale"]
        )

        for mname in models_to_run:
            # Experiment C models have "_reg" suffix
            pkl_name = f"{mname}_reg" if exp_key == "experiment_c" else mname
            exp_label_dir = ecfg["label"]

            # Try to load
            model = None
            for path_try in [
                PROJECT_ROOT / "models" / "saved" / exp_label_dir / f"{mname}.pkl",
                PROJECT_ROOT / "models" / "saved" / exp_label_dir / f"{pkl_name}.pkl",
                PROJECT_ROOT / "models" / "saved" / "experiment_c" / f"{pkl_name}.pkl",
            ]:
                if path_try.exists():
                    with open(path_try, "rb") as f:
                        model = pickle.load(f)
                    logger.info("Loaded: %s", path_try)
                    break

            if model is None:
                logger.warning(
                    "Skipping %s / %s — model not saved. Run run_experiments.py first.",
                    exp_key, mname,
                )
                continue

            # Adjust X_test for LSTM sequence length
            if mname == "lstm" and hasattr(model, "seq_len"):
                X_te_used = X_te.iloc[model.seq_len - 1:]
            else:
                X_te_used = X_te

            importance = run_full_shap_analysis(
                model=model,
                X_test=X_te_used,
                model_name=mname,
                exp_name=exp_key,
                save_dir=shap_dir,
                top_features_for_dependence=args.top_features,
            )

            if importance is not None:
                all_importances[f"{mname}/{exp_key}"] = importance

    # ── Cross-model comparison ────────────────────────────────────────────────
    # Compare Primary experiment across models (apples-to-apples)
    primary_importances = {
        k: v for k, v in all_importances.items()
        if "primary" in k
    }
    if len(primary_importances) >= 2:
        plot_cross_model_comparison(
            primary_importances,
            save_path=shap_dir / "shap_cross_model_comparison.png",
            top_n=args.top_features * 2,
        )

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("SHAP ANALYSIS COMPLETE")
    print("=" * 55)
    if all_importances:
        print(f"\nOutputs saved to: reports/shap/")
        for label, series in all_importances.items():
            print(f"\n  {label}")
            print(f"  Top 5 features by mean |SHAP|:")
            for feat, val in series.head(5).items():
                print(f"    {feat:35s} {val:.5f}")
    else:
        print("\n  No SHAP values computed.")
        print("  → Run: python run_experiments.py  to train and save models first.")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SHAP feature importance analysis for BTC prediction models."
    )
    parser.add_argument(
        "--exp",
        choices=["primary", "experiment_a", "experiment_c"],
        default=None,
        help="Analyse one experiment only",
    )
    parser.add_argument(
        "--model",
        choices=["xgboost", "lightgbm", "lstm"],
        default=None,
        help="Analyse one model only",
    )
    parser.add_argument(
        "--top-features", type=int, default=3,
        help="Number of top features for dependence plots (default: 3)",
    )
    parser.add_argument(
        "--no-lstm", action="store_true",
        help="Skip LSTM (TreeExplainer not compatible; falls back to slow KernelExplainer)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)
    main(args)
