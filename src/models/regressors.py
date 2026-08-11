"""
regressors.py
─────────────
Regression variants of XGBoost, LightGBM, and LSTM for Experiment C.

Each model predicts the log-return r[t] = log(P[t+1]/P[t]).
From this we derive:
  - Predicted price:     P_hat[t+1] = P[t] × exp(r_hat[t])
  - Predicted direction: 1 if r_hat > 0 else 0  (for backtesting)

The architectures are identical to their classifier counterparts —
only the output layer, loss function, and evaluation metrics change.
This design makes the comparison between classification and regression
fair: same features, same split, same model capacity.
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from torch.utils.data import DataLoader, TensorDataset

from .base_regressor import BaseRegressor

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# XGBoost Regressor
# ─────────────────────────────────────────────────────────────────────────────

class XGBoostRegressor(BaseRegressor):
    """
    XGBoost regressor predicting 1-day log-return.

    Uses reg:squarederror objective (MSE loss).
    Same hyperparameter defaults as the classifier — fair comparison.
    """

    name = "xgboost_reg"

    def __init__(self, params: Optional[dict] = None):
        defaults = {
            "n_estimators": 500, "max_depth": 6, "learning_rate": 0.05,
            "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_weight": 5, "gamma": 0.1,
            "reg_alpha": 0.1, "reg_lambda": 1.0,
            "random_state": 42, "n_jobs": -1, "verbosity": 0,
        }
        p = {**defaults, **(params or {})}
        early_stopping = p.pop("early_stopping_rounds", 50)
        self.model = xgb.XGBRegressor(
            objective="reg:squarederror",
            early_stopping_rounds=early_stopping,
            **p,
        )
        self.feature_names_: Optional[list] = None

    def fit(self, X_train, y_train, X_val, y_val) -> "XGBoostRegressor":
        self.feature_names_ = list(X_train.columns)
        logger.info("Training XGBoostRegressor | train=%d | val=%d", len(X_train), len(X_val))
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        logger.info("✅ XGBoostRegressor trained | best_iter=%d", self.model.best_iteration)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        scores = self.model.get_booster().get_score(importance_type=importance_type)
        return pd.Series(scores, name=f"importance_{importance_type}").sort_values(ascending=False)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path) -> "XGBoostRegressor":
        with open(path, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# LightGBM Regressor
# ─────────────────────────────────────────────────────────────────────────────

class LightGBMRegressor(BaseRegressor):
    """
    LightGBM regressor predicting 1-day log-return.

    Uses regression objective (L2 / MSE loss).
    """

    name = "lightgbm_reg"

    def __init__(self, params: Optional[dict] = None):
        defaults = {
            "n_estimators": 500, "max_depth": 6, "learning_rate": 0.05,
            "num_leaves": 31, "subsample": 0.8, "colsample_bytree": 0.8,
            "min_child_samples": 20, "reg_alpha": 0.1, "reg_lambda": 1.0,
            "random_state": 42, "n_jobs": -1, "verbose": -1,
        }
        p = {**defaults, **(params or {})}
        self._early_stopping = p.pop("early_stopping_rounds", 50)
        self.model = lgb.LGBMRegressor(objective="regression", **p)
        self.feature_names_: Optional[list] = None

    def fit(self, X_train, y_train, X_val, y_val) -> "LightGBMRegressor":
        self.feature_names_ = list(X_train.columns)
        logger.info("Training LightGBMRegressor | train=%d | val=%d", len(X_train), len(X_val))
        callbacks = [
            lgb.early_stopping(self._early_stopping, verbose=False),
            lgb.log_evaluation(period=-1),
        ]
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=callbacks,
        )
        logger.info("✅ LightGBMRegressor trained | best_iter=%d", self.model.best_iteration_)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        scores = self.model.booster_.feature_importance(importance_type=importance_type)
        names  = self.model.booster_.feature_name()
        return pd.Series(scores, index=names, name=f"importance_{importance_type}").sort_values(ascending=False)

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path) -> "LightGBMRegressor":
        with open(path, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────────────────────────────────────
# LSTM Regressor
# ─────────────────────────────────────────────────────────────────────────────

class _LSTMNetReg(nn.Module):
    """Same architecture as classifier but outputs a single unbounded value."""
    def __init__(self, input_size, hidden_size, num_layers, dropout):
        super().__init__()
        self.lstm    = nn.LSTM(input_size, hidden_size, num_layers,
                               dropout=dropout if num_layers > 1 else 0.0,
                               batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(hidden_size, 1)   # No sigmoid — raw output

    def forward(self, x):
        out, _ = self.lstm(x)
        last   = out[:, -1, :]
        return self.head(self.dropout(last)).squeeze(-1)


class LSTMRegressor(BaseRegressor):
    """
    LSTM regressor predicting 1-day log-return.

    Architecture: identical to LSTMModel classifier except:
    - Output: Linear (no sigmoid) → unbounded real number
    - Loss:   MSELoss instead of BCELoss
    - This makes the comparison between LSTM-classifier vs LSTM-regressor
      a true apples-to-apples test of the prediction formulation.
    """

    name = "lstm_reg"

    def __init__(
        self,
        params=None,
        seq_len=30, hidden_size=128, num_layers=2, dropout=0.3,
        batch_size=64, epochs=100, learning_rate=0.001, lr=None,
        early_stopping_patience=15, patience=None, random_state=42, device=None,
    ):
        p = params or {}
        self.seq_len    = p.get("seq_len",     seq_len)
        self.hidden_size= p.get("hidden_size", hidden_size)
        self.num_layers = p.get("num_layers",  num_layers)
        self.dropout    = p.get("dropout",     dropout)
        self.batch_size = p.get("batch_size",  batch_size)
        self.epochs     = p.get("epochs",      epochs)
        self.lr         = p.get("lr", p.get("learning_rate", lr or learning_rate))
        self.patience   = p.get("patience", p.get("early_stopping_patience",
                                                   patience or early_stopping_patience))
        self.seed       = p.get("random_state", random_state)
        self.device     = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net_: Optional[_LSTMNetReg] = None
        self.feature_names_: Optional[list] = None
        self.train_history_ = {"train_loss": [], "val_loss": []}
        torch.manual_seed(random_state)

    def _make_sequences(self, X, y=None):
        n    = len(X)
        seqs = np.stack([X[i: i + self.seq_len] for i in range(n - self.seq_len + 1)])
        Xt   = torch.tensor(seqs, dtype=torch.float32)
        if y is not None:
            yt = torch.tensor(y[self.seq_len - 1:], dtype=torch.float32)
            return Xt, yt
        return Xt, None

    def fit(self, X_train, y_train, X_val, y_val) -> "LSTMRegressor":
        self.feature_names_ = list(X_train.columns)
        input_size = X_train.shape[1]

        self.net_ = _LSTMNetReg(input_size, self.hidden_size, self.num_layers, self.dropout).to(self.device)
        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

        Xtr, ytr = self._make_sequences(X_train.values, y_train.values)
        Xvl, yvl = self._make_sequences(X_val.values,   y_val.values)
        loader   = DataLoader(TensorDataset(Xtr, ytr), batch_size=self.batch_size, shuffle=False)

        logger.info("Training LSTMRegressor | device=%s | seq_len=%d | train=%d | val=%d",
                    self.device, self.seq_len, len(Xtr), len(Xvl))

        best_val, patience_ctr, best_state = float("inf"), 0, None

        for epoch in range(1, self.epochs + 1):
            self.net_.train()
            losses = []
            for xb, yb in loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self.net_(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())

            self.net_.eval()
            with torch.no_grad():
                val_loss = criterion(self.net_(Xvl.to(self.device)), yvl.to(self.device)).item()

            tl = np.mean(losses)
            self.train_history_["train_loss"].append(tl)
            self.train_history_["val_loss"].append(val_loss)
            scheduler.step(val_loss)

            if epoch % 10 == 0 or epoch == 1:
                logger.info("  Epoch %3d | train_mse=%.6f | val_mse=%.6f", epoch, tl, val_loss)

            if val_loss < best_val - 1e-7:
                best_val, patience_ctr = val_loss, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                patience_ctr += 1
                if patience_ctr >= self.patience:
                    logger.info("Early stopping at epoch %d | best_val_mse=%.6f", epoch, best_val)
                    break

        if best_state:
            self.net_.load_state_dict(best_state)
        logger.info("✅ LSTMRegressor trained | best_val_mse=%.6f", best_val)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.net_ is None:
            raise RuntimeError("Call fit() first.")
        self.net_.eval()
        Xseq, _ = self._make_sequences(X.values)
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xseq), self.batch_size):
                preds.append(self.net_(Xseq[i: i + self.batch_size].to(self.device)).cpu().numpy())
        return np.concatenate(preds)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "config": {k: getattr(self, k) for k in
                       ["seq_len","hidden_size","num_layers","dropout",
                        "batch_size","epochs","lr","patience","seed"]},
            "net_state":     self.net_.state_dict() if self.net_ else None,
            "feature_names": self.feature_names_,
            "train_history": self.train_history_,
        }, path)

    @classmethod
    def load(cls, path) -> "LSTMRegressor":
        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg   = state["config"]
        # "seed" was the saved key; constructor expects "random_state"
        init_cfg = {
            "seq_len":      cfg["seq_len"],
            "hidden_size":  cfg["hidden_size"],
            "num_layers":   cfg["num_layers"],
            "dropout":      cfg["dropout"],
            "batch_size":   cfg["batch_size"],
            "epochs":       cfg["epochs"],
            "lr":           cfg["lr"],
            "patience":     cfg["patience"],
            "random_state": cfg.get("seed", cfg.get("random_state", 42)),
        }
        m     = cls(**init_cfg)
        if state["net_state"] and state["feature_names"]:
            m.feature_names_ = state["feature_names"]
            m.net_ = _LSTMNetReg(len(m.feature_names_), cfg["hidden_size"], cfg["num_layers"], cfg["dropout"])
            m.net_.load_state_dict(state["net_state"])
            m.net_.eval()
        return m


# Registry for the experiment runner
REGRESSOR_REGISTRY = {
    "xgboost":  XGBoostRegressor,
    "lightgbm": LightGBMRegressor,
    "lstm":     LSTMRegressor,
}