"""
xgboost_model.py
────────────────
XGBoost binary classifier for BTC direction prediction.

Why XGBoost?
- State-of-the-art on tabular/structured data
- Handles missing values natively (important for on-chain gaps)
- Built-in early stopping prevents overfitting
- SHAP integration gives feature importance explanations
- Fast inference, production-ready
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from .base import BaseModel

logger = logging.getLogger(__name__)

# Sensible defaults — will be tuned via Optuna in the experiment runner
DEFAULT_PARAMS = {
    "n_estimators":         500,
    "max_depth":            6,
    "learning_rate":        0.05,
    "subsample":            0.8,
    "colsample_bytree":     0.8,
    "min_child_weight":     5,
    "gamma":                0.1,
    "reg_alpha":            0.1,
    "reg_lambda":           1.0,
    "eval_metric":          "logloss",
    "early_stopping_rounds":50,
    "random_state":         42,
    "n_jobs":               -1,
    "verbosity":            0,
}


class XGBoostModel(BaseModel):
    """
    XGBoost binary classifier wrapped in the BaseModel interface.

    Architecture notes
    ------------------
    - objective = binary:logistic (outputs probability)
    - Uses early stopping on validation log-loss to select n_estimators
    - Tree depth capped at 6 to avoid memorising short-term noise
    - subsample + colsample_bytree add stochasticity (reduce variance)
    - min_child_weight = 5 prevents splits on very small groups
    """

    name = "xgboost"

    def __init__(self, params: Optional[dict] = None):
        p = {**DEFAULT_PARAMS, **(params or {})}
        # In XGBoost >=2.0 early_stopping_rounds belongs in the constructor
        early_stopping = p.pop("early_stopping_rounds", 50)
        self.model = xgb.XGBClassifier(
            objective="binary:logistic",
            early_stopping_rounds=early_stopping,
            **p,
        )
        self.feature_names_: Optional[list] = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
    ) -> "XGBoostModel":
        """
        Train with early stopping on validation log-loss.

        XGBoost will train up to n_estimators trees but stop early if
        validation loss doesn't improve for `early_stopping_rounds` rounds.
        This prevents overfitting without manual epoch selection.
        """
        self.feature_names_ = list(X_train.columns)

        logger.info(
            "Training XGBoost | train=%d | val=%d | features=%d",
            len(X_train), len(X_val), X_train.shape[1],
        )

        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        best_iter = self.model.best_iteration
        best_score = self.model.best_score
        logger.info(
            "✅ XGBoost trained | best_iteration=%d | best_val_logloss=%.4f",
            best_iter, best_score,
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return probability of price going UP (class 1)."""
        return self.model.predict_proba(X)[:, 1]

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """
        Return feature importances sorted descending.

        importance_type: 'gain' (average training loss reduction — preferred),
                         'weight' (split count), 'cover' (samples per split).
        """
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        s = pd.Series(scores, name=f"importance_{importance_type}")
        return s.sort_values(ascending=False)

    def shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """
        Compute SHAP values using TreeExplainer.

        SHAP (SHapley Additive exPlanations) decomposes each prediction
        into per-feature contributions. This lets us answer:
        "Which features drove today's prediction?"

        Requires: pip install shap
        """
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
        logger.info("XGBoost model saved → %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostModel":
        with open(path, "rb") as f:
            return pickle.load(f)