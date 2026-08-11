"""
base.py
───────
Abstract base class for all prediction models.

Every model (XGBoost, LightGBM, LSTM) implements this interface so the
experiment runner can call them identically regardless of model type.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, log_loss,
)


class BaseModel(ABC):
    """
    Common interface for all prediction models.

    Subclasses must implement: fit, predict_proba, save, load.
    """

    name: str = "base"

    # ── Abstract methods ──────────────────────────────────────────────────────

    @abstractmethod
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> "BaseModel":
        """Train the model. Returns self for chaining."""
        ...

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability of class 1 for each sample. Shape: (n,)"""
        ...

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Persist model to disk."""
        ...

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseModel":
        """Load model from disk."""
        ...

    # ── Shared methods (no override needed) ───────────────────────────────────

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Return binary predictions using a probability threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        threshold: float = 0.5,
        prefix: str = "",
    ) -> dict:
        """
        Compute all ML classification metrics.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.
        y : pd.Series
            True binary labels (0 or 1). NaN rows must be dropped before calling.
        threshold : float
            Decision boundary for converting probabilities to labels.
        prefix : str
            Optional prefix added to all metric keys (e.g. "val_", "test_").

        Returns
        -------
        dict of metric_name → value
        """
        proba = self.predict_proba(X)
        preds = (proba >= threshold).astype(int)
        y_arr = np.array(y)

        metrics = {
            "accuracy":  accuracy_score(y_arr, preds),
            "precision": precision_score(y_arr, preds, zero_division=0),
            "recall":    recall_score(y_arr, preds, zero_division=0),
            "f1":        f1_score(y_arr, preds, zero_division=0),
            "roc_auc":   roc_auc_score(y_arr, proba),
            "log_loss":  log_loss(y_arr, proba),
            "n_samples": len(y_arr),
            "threshold": threshold,
        }

        if prefix:
            metrics = {f"{prefix}{k}": v for k, v in metrics.items()}

        return metrics

    def metrics_report(self, X: pd.DataFrame, y: pd.Series, label: str = "Test") -> pd.Series:
        """Pretty-print metrics and return as a Series."""
        m = self.evaluate(X, y)
        s = pd.Series(m, name=self.name)
        print(f"\n{'='*45}")
        print(f"  {self.name.upper()} — {label} Metrics")
        print(f"{'='*45}")
        for k, v in m.items():
            if isinstance(v, float):
                print(f"  {k:<12}: {v:.4f}")
            else:
                print(f"  {k:<12}: {v}")
        return s
