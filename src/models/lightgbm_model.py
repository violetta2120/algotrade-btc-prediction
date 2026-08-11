"""
lightgbm_model.py
─────────────────
LightGBM binary classifier for BTC direction prediction.

Why LightGBM vs XGBoost?
- Leaf-wise tree growth (vs level-wise in XGBoost) → handles more complex
  feature interactions, important for on-chain metrics with non-linear regimes
- Significantly faster on large feature sets
- Better with high-cardinality features and sparse data
- Comparable or better accuracy on many financial datasets

Head-to-head with XGBoost shows which gradient boosting variant
captures more signal from our specific feature set.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from .base import BaseModel

logger = logging.getLogger(__name__)

DEFAULT_PARAMS = {
    "n_estimators":          500,
    "max_depth":             6,
    "learning_rate":         0.05,
    "num_leaves":            31,
    "subsample":             0.8,
    "colsample_bytree":      0.8,
    "min_child_samples":     20,
    "reg_alpha":             0.1,
    "reg_lambda":            1.0,
    "early_stopping_rounds": 50,
    "random_state":          42,
    "n_jobs":                -1,
    "verbose":               -1,
}


class LightGBMModel(BaseModel):
    """
    LightGBM binary classifier wrapped in the BaseModel interface.

    Architecture notes
    ------------------
    - objective = binary (outputs log-odds, sigmoid applied internally)
    - Leaf-wise growth with max_depth cap to control overfitting
    - num_leaves=31 (default) — can be tuned up for more complex patterns
    - min_child_samples=20 prevents overfitting on rare on-chain events
    """

    name = "lightgbm"

    def __init__(self, params: Optional[dict] = None):
        p = {**DEFAULT_PARAMS, **(params or {})}
        self._early_stopping = p.pop("early_stopping_rounds", 50)
        verbose = p.pop("verbose", -1)
        self.model = lgb.LGBMClassifier(objective="binary", verbose=verbose, **p)
        self.feature_names_: Optional[list] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> "LightGBMModel":
        """
        Train with early stopping monitored on validation binary log-loss.
        """
        self.feature_names_ = list(X_train.columns)

        # Redirect LightGBM's C++ logger to Python logging (suppresses [LightGBM] spam)
        lgb.register_logger(logging.getLogger("lightgbm"))
        callbacks = [
            lgb.early_stopping(self._early_stopping, verbose=False),
            lgb.log_evaluation(period=-1),   # silence per-iteration output
        ]

        logger.info(
            "Training LightGBM | train=%d | val=%d | features=%d",
            len(X_train), len(X_val), X_train.shape[1],
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="binary_logloss",
            callbacks=callbacks,
        )

        best_iter  = self.model.best_iteration_
        best_score = self.model.best_score_["valid_0"]["binary_logloss"]
        logger.info(
            "✅ LightGBM trained | best_iteration=%d | best_val_logloss=%.4f",
            best_iter, best_score,
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability of price going UP (class 1)."""
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """
        Return feature importances sorted descending.

        importance_type: 'gain' or 'split'.
        'gain' is preferred — it measures actual reduction in loss.
        """
        scores = self.model.booster_.feature_importance(importance_type=importance_type)
        names  = self.model.booster_.feature_name()
        s = pd.Series(scores, index=names, name=f"importance_{importance_type}")
        return s.sort_values(ascending=False)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """SHAP values via TreeExplainer. Requires: pip install shap"""
        try:
            import shap
            explainer = shap.TreeExplainer(self.model)
            return explainer.shap_values(X)
        except ImportError:
            logger.error("SHAP not installed. Run: pip install shap")
            return np.array([])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info("LightGBM model saved → %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "LightGBMModel":
        with open(path, "rb") as f:
            return pickle.load(f)