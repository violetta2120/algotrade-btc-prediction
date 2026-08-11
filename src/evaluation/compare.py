"""
compare.py
──────────
Unified comparison framework for all 4 experiments × 3 models.

Bridges the gap between classification (Experiments 1-3) and
regression (Experiment C) by extracting a common set of metrics:

  Shared (all experiments):
    - directional_accuracy  : % of days where direction was correct
    - n_test_samples        : test set size

  Classification-only (Experiments 1-3):
    - accuracy, roc_auc, f1, log_loss, precision, recall

  Regression-only (Experiment C):
    - rmse, mae, r2, skill_score, naive_rmse

The final comparison table ranks all experiment × model combinations
by directional_accuracy and financial Sharpe ratio (added by backtest.py).
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


# ── Data container ─────────────────────────────────────────────────────────────

@dataclass
class ExperimentResults:
    """Holds metrics for one (experiment, model) combination."""
    experiment:  str                        # e.g. "Primary", "Experiment C"
    model:       str                        # e.g. "xgboost", "lstm_reg"
    task:        str                        # "classification" | "regression"
    target_col:  str                        # e.g. "y_1d", "y_logret_1d"
    metrics:     dict = field(default_factory=dict)

    # Financial metrics filled in by backtest.py
    sharpe_ratio:     Optional[float] = None
    cumulative_return:Optional[float] = None
    max_drawdown:     Optional[float] = None
    win_rate:         Optional[float] = None

    @property
    def directional_accuracy(self) -> Optional[float]:
        """Common metric across classification and regression."""
        return (
            self.metrics.get("accuracy")           # classification
            or self.metrics.get("directional_acc") # regression
        )

    def to_row(self) -> dict:
        """Flatten to a single dict row for the comparison table."""
        row = {
            "experiment":          self.experiment,
            "model":               self.model,
            "task":                self.task,
            "target":              self.target_col,
            "directional_acc":     self.directional_accuracy,
            "sharpe_ratio":        self.sharpe_ratio,
            "cumulative_return":   self.cumulative_return,
            "max_drawdown":        self.max_drawdown,
            "win_rate":            self.win_rate,
        }
        # Add all raw metrics (classification or regression)
        row.update(self.metrics)
        return row


# ── Table builder ──────────────────────────────────────────────────────────────

def build_comparison_table(results: list[ExperimentResults]) -> pd.DataFrame:
    """
    Convert a list of ExperimentResults into a formatted comparison DataFrame.

    Columns present for classification experiments:
        directional_acc, roc_auc, f1, log_loss, precision, recall

    Columns present for regression experiment:
        directional_acc, rmse, mae, r2, skill_score

    Columns present for all (filled by backtest.py):
        sharpe_ratio, cumulative_return, max_drawdown, win_rate

    The table is sorted by directional_acc descending — the most
    practically relevant metric across all experiments.
    """
    rows = [r.to_row() for r in results]
    df   = pd.DataFrame(rows)

    # Preferred column order
    front_cols = [
        "experiment", "model", "task",
        "directional_acc", "roc_auc", "f1", "log_loss",
        "rmse", "mae", "r2", "skill_score",
        "sharpe_ratio", "cumulative_return", "max_drawdown", "win_rate",
        "n_samples",
    ]
    present = [c for c in front_cols if c in df.columns]
    rest    = [c for c in df.columns if c not in present and c != "target"]
    df      = df[present + rest]

    df = df.sort_values("directional_acc", ascending=False).reset_index(drop=True)
    return df


def print_comparison_table(df: pd.DataFrame) -> None:
    """Print a formatted ASCII comparison table."""
    print("\n" + "=" * 90)
    print("  FULL EXPERIMENT × MODEL COMPARISON TABLE")
    print("=" * 90)

    display_cols = [c for c in [
        "experiment", "model",
        "directional_acc", "roc_auc", "f1",
        "rmse", "r2", "skill_score",
        "sharpe_ratio", "max_drawdown",
    ] if c in df.columns]

    print(df[display_cols].round(4).to_string(index=False))
    print("=" * 90)

    # ── Winners per category ──────────────────────────────────────────────────
    print("\n🏆 WINNERS BY METRIC")
    print("-" * 50)

    if "directional_acc" in df.columns:
        best = df.loc[df["directional_acc"].idxmax()]
        print(f"  Best directional accuracy : {best['experiment']} / {best['model']}"
              f"  ({best['directional_acc']:.3f})")

    if "roc_auc" in df.columns and df["roc_auc"].notna().any():
        best = df.loc[df["roc_auc"].idxmax()]
        print(f"  Best ROC-AUC (classif.)  : {best['experiment']} / {best['model']}"
              f"  ({best['roc_auc']:.3f})")

    if "skill_score" in df.columns and df["skill_score"].notna().any():
        best = df.loc[df["skill_score"].idxmax()]
        print(f"  Best skill score (regr.)  : {best['experiment']} / {best['model']}"
              f"  ({best['skill_score']:.3f})")

    if "sharpe_ratio" in df.columns and df["sharpe_ratio"].notna().any():
        best = df.loc[df["sharpe_ratio"].idxmax()]
        print(f"  Best Sharpe ratio         : {best['experiment']} / {best['model']}"
              f"  ({best['sharpe_ratio']:.3f})")

    if "max_drawdown" in df.columns and df["max_drawdown"].notna().any():
        best = df.loc[df["max_drawdown"].idxmin()]
        print(f"  Lowest max drawdown       : {best['experiment']} / {best['model']}"
              f"  ({best['max_drawdown']:.3f})")


def pivot_by_model(df: pd.DataFrame, metric: str = "directional_acc") -> pd.DataFrame:
    """
    Pivot the comparison table: experiments as rows, models as columns.
    Makes the model comparison across experiments immediately readable.

    Example output (metric='directional_acc'):

                          xgboost   lightgbm   lstm
    Primary               0.543     0.537      0.521
    Experiment A          0.598     0.591      0.574
    Experiment B (k=5)    0.561     0.554      0.538
    Experiment C          0.539     0.531      0.518
    """
    if metric not in df.columns:
        logger.warning("Metric '%s' not in comparison table", metric)
        return pd.DataFrame()

    pivot = df.pivot_table(
        index="experiment",
        columns="model",
        values=metric,
        aggfunc="first",
    ).round(4)

    # Sort experiments in the natural order
    order = ["Primary", "Experiment A", "Experiment B", "Experiment C"]
    existing = [e for e in order if e in pivot.index]
    others   = [e for e in pivot.index if e not in order]
    pivot    = pivot.reindex(existing + others)

    return pivot


def save_comparison(df: pd.DataFrame, path: str) -> None:
    """Save full comparison table to CSV."""
    df.to_csv(path, index=False)
    logger.info("Comparison table saved → %s", path)
