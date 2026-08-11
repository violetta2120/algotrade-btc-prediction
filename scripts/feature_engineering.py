"""
feature_engineering.py
───────────────────────
Runner script: load raw_dataset.csv → build all features → save features.csv.

Must be run AFTER collect_data.py and BEFORE run_experiments.py.

Usage
-----
    python feature_engineering.py
    python feature_engineering.py --verbose
    python feature_engineering.py --no-drop-ohlcv   # keep raw OHLCV columns

Output
------
    data/processed/features.csv       ← ML-ready feature matrix
    data/processed/feature_summary.csv← per-column stats and missing rates
    reports/feature_correlation.png   ← heatmap of top feature correlations
"""

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.build_features import build_all_features, feature_summary
from src.features.targets import build_all_targets


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def load_config() -> dict:
    with open(PROJECT_ROOT / "configs" / "config.yaml") as f:
        import yaml
        return yaml.safe_load(f)


def plot_feature_correlations(df: pd.DataFrame, save_path: Path, top_n: int = 30) -> None:
    """Plot top N features most correlated with 1-day log-return."""
    numeric = df.select_dtypes(include=[np.number])
    if "y_logret_1d" not in numeric.columns:
        return

    corr = numeric.corr()["y_logret_1d"].drop("y_logret_1d").dropna()
    top  = corr.abs().nlargest(top_n).index
    top_corr = corr[top].sort_values()

    fig, ax = plt.subplots(figsize=(8, max(6, top_n * 0.28)))
    colors = ["#C62828" if v < 0 else "#2E7D32" for v in top_corr.values]
    top_corr.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Top {top_n} Features — Correlation with 1-Day Log-Return", fontweight="bold")
    ax.set_xlabel("Pearson Correlation")
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logging.getLogger(__name__).info("Correlation plot saved → %s", save_path)


def main(args: argparse.Namespace) -> None:
    logger = logging.getLogger("feature_engineering")
    cfg    = load_config()

    # ── Load raw dataset ──────────────────────────────────────────────────────
    raw_path = PROJECT_ROOT / cfg["paths"]["raw"] / "raw_dataset.csv"
    if not raw_path.exists():
        logger.error("raw_dataset.csv not found. Run: python collect_data.py first.")
        sys.exit(1)

    raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
    logger.info("Loaded raw_dataset: %d rows × %d cols", *raw_df.shape)

    # ── Build features ────────────────────────────────────────────────────────
    feat_df = build_all_features(
        raw_df,
        drop_ohlcv=not args.no_drop_ohlcv,
    )

    # ── Build targets ─────────────────────────────────────────────────────────
    full_df = build_all_targets(feat_df, cfg)
    logger.info("Dataset with features + targets: %d rows × %d cols", *full_df.shape)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_dir = PROJECT_ROOT / cfg["paths"]["processed"]
    out_dir.mkdir(parents=True, exist_ok=True)

    feat_path = out_dir / "features.csv"
    full_df.to_csv(feat_path)
    logger.info("✅ Saved features.csv → %s", feat_path)

    # ── Feature summary ───────────────────────────────────────────────────────
    summary = feature_summary(full_df)
    summary.to_csv(out_dir / "feature_summary.csv")
    logger.info("   Saved feature_summary.csv")

    # ── Correlation plot ──────────────────────────────────────────────────────
    plot_feature_correlations(
        full_df,
        save_path=PROJECT_ROOT / cfg["paths"]["reports"] / "feature_correlations.png",
    )

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 55)
    target_cols = [c for c in full_df.columns if c.startswith("y_")]
    feat_cols   = [c for c in full_df.columns if not c.startswith("y_")]
    print(f"  Feature columns : {len(feat_cols)}")
    print(f"  Target columns  : {len(target_cols)}  → {target_cols}")
    print(f"  Date range      : {full_df.index[0].date()} → {full_df.index[-1].date()}")
    high_missing = summary[summary["missing_pct"] > 10]
    if not high_missing.empty:
        print(f"\n  ⚠ Features with >10% missing ({len(high_missing)}):")
        print(high_missing["missing_pct"].head(10).to_string())
    print(f"\nNext step: python run_experiments.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-drop-ohlcv", action="store_true",
                        help="Keep raw OHLCV columns alongside indicators")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)
    main(args)
