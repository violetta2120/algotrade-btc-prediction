"""
base_regressor.py
─────────────────
Abstract base class for Experiment C regression models.

Key difference from BaseModel (classifier):
- predict() returns continuous float (log-return), not binary label
- evaluate() reports RMSE, MAE, MAPE, R², and derived directional accuracy
- Directional accuracy bridges regression → classification for backtesting
"""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


class BaseRegressor(ABC):

    name: str = "base_regressor"

    @abstractmethod
    def fit(self, X_train, y_train, X_val, y_val) -> "BaseRegressor": ...

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted log-return for each sample."""
        ...

    @abstractmethod
    def save(self, path) -> None: ...

    @classmethod
    @abstractmethod
    def load(cls, path) -> "BaseRegressor": ...

    def predict_direction(self, X: pd.DataFrame) -> np.ndarray:
        """Derive binary direction from predicted log-return: 1 if > 0 else 0."""
        return (self.predict(X) > 0).astype(int)

    def predict_price(self, X: pd.DataFrame, last_prices: np.ndarray) -> np.ndarray:
        """
        Reconstruct predicted future price from log-return prediction.

        P_hat[t+1] = P[t] × exp(r_hat[t])

        Parameters
        ----------
        X : features
        last_prices : array of current close prices, aligned to X rows
        """
        log_ret_hat = self.predict(X)
        return last_prices * np.exp(log_ret_hat)

    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        current_prices: pd.Series | None = None,
        prefix: str = "",
    ) -> dict:
        """
        Compute regression metrics + derived directional accuracy.

        Metrics
        -------
        rmse              : Root Mean Squared Error (in log-return units)
        mae               : Mean Absolute Error
        mape              : Mean Absolute Percentage Error (applied to returns)
        r2                : R² coefficient of determination
        directional_acc   : % of days where sign(predicted) == sign(actual)
        naive_rmse        : Baseline — always predict 0 return (price unchanged)
        skill_score       : 1 - (rmse / naive_rmse)  [positive = beats naive]

        Parameters
        ----------
        X : feature matrix
        y : true log-returns
        current_prices : close[t] aligned to X (needed for price MAPE)
        prefix : metric key prefix
        """
        y_hat = self.predict(X)
        y_arr = np.array(y)

        rmse  = np.sqrt(mean_squared_error(y_arr, y_hat))
        mae   = mean_absolute_error(y_arr, y_hat)
        r2    = r2_score(y_arr, y_hat)

        # Naive baseline: always predict return = 0 (price stays the same)
        naive_rmse = np.sqrt(mean_squared_error(y_arr, np.zeros_like(y_arr)))
        skill_score = 1.0 - (rmse / naive_rmse) if naive_rmse > 0 else 0.0

        # Directional accuracy: most important metric for trading
        dir_actual = (y_arr > 0).astype(int)
        dir_pred   = (y_hat > 0).astype(int)
        dir_acc    = (dir_actual == dir_pred).mean()

        # MAPE on log-returns (avoid division by zero for near-zero returns)
        nonzero = np.abs(y_arr) > 1e-6
        mape = np.mean(np.abs((y_arr[nonzero] - y_hat[nonzero]) / y_arr[nonzero])) if nonzero.sum() > 0 else np.nan

        metrics = {
            "rmse":           rmse,
            "mae":            mae,
            "mape":           mape,
            "r2":             r2,
            "directional_acc": dir_acc,
            "naive_rmse":     naive_rmse,
            "skill_score":    skill_score,
            "n_samples":      len(y_arr),
        }

        if prefix:
            metrics = {f"{prefix}{k}": v for k, v in metrics.items()}

        return metrics

    def metrics_report(self, X, y, label="Test") -> pd.Series:
        m = self.evaluate(X, y)
        s = pd.Series(m, name=self.name)
        print(f"\n{'='*50}")
        print(f"  {self.name.upper()} — {label} Regression Metrics")
        print(f"{'='*50}")
        for k, v in m.items():
            if isinstance(v, float):
                print(f"  {k:<18}: {v:.5f}")
            else:
                print(f"  {k:<18}: {v}")
        return s
