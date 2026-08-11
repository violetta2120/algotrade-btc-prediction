"""
lstm_model.py
─────────────
LSTM binary classifier for BTC direction prediction (PyTorch).

Why LSTM?
- Tree models treat each day as independent — they have no memory.
- LSTM maintains a hidden state across time steps, letting it learn
  patterns like "3 consecutive down days often precede a reversal."
- Natural fit for time-series: input is a sliding window of seq_len days.

Architecture
------------
Input  : (batch, seq_len, n_features)   e.g. (64, 30, 80)
LSTM   : 2 layers, hidden_size=128, dropout between layers
Output : Linear(128 → 1) → Sigmoid → P(up)
"""

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .base import BaseModel

logger = logging.getLogger(__name__)

# ── PyTorch Module ─────────────────────────────────────────────────────────────

class _LSTMNet(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)           # out: (batch, seq_len, hidden)
        last    = out[:, -1, :]         # take last time step
        logit   = self.head(self.dropout(last))   # (batch, 1)
        return torch.sigmoid(logit).squeeze(-1)   # (batch,)


# ── Wrapper ────────────────────────────────────────────────────────────────────

class LSTMModel(BaseModel):
    """
    LSTM binary classifier wrapped in the BaseModel interface.

    Key design decisions
    --------------------
    seq_len=30  : 30-day look-back window. Chosen because monthly cycles
                  are a common regime in BTC (monthly options expiry, etc.).
                  Can be tuned as a hyperparameter.

    hidden_size=128 : Balance between capacity and overfitting risk.
                      BTC has ~2000 training days — a large hidden size
                      will overfit without sufficient regularisation.

    num_layers=2  : Stacked LSTMs learn hierarchical temporal patterns:
                    layer 1 captures short-term momentum,
                    layer 2 captures longer-term regime structure.

    dropout=0.3   : Applied between LSTM layers and before the output head.
                    High dropout necessary given the small dataset size.

    Training uses BCELoss (binary cross-entropy), Adam optimiser,
    and early stopping on validation loss.
    """

    name = "lstm"

    def __init__(
        self,
        params: Optional[dict] = None,
        seq_len:   int   = 30,
        hidden_size: int  = 128,
        num_layers:  int  = 2,
        dropout:     float= 0.3,
        batch_size:  int  = 64,
        epochs:      int  = 100,
        learning_rate: float = 0.001,
        lr: Optional[float] = None,
        early_stopping_patience: int = 15,
        patience: Optional[int] = None,
        random_state: int = 42,
        device: Optional[str] = None,
    ):
        # Support both params-dict style (like XGBoost/LightGBM) and individual kwargs
        p = params or {}
        self.seq_len    = p.get("seq_len",     seq_len)
        self.hidden_size= p.get("hidden_size", hidden_size)
        self.num_layers = p.get("num_layers",  num_layers)
        self.dropout    = p.get("dropout",     dropout)
        self.batch_size = p.get("batch_size",  batch_size)
        self.epochs     = p.get("epochs",      epochs)
        # Support both "lr" and "learning_rate" key names
        self.lr         = p.get("lr", p.get("learning_rate", lr or learning_rate))
        # Support both "patience" and "early_stopping_patience"
        self.patience   = p.get("patience", p.get("early_stopping_patience",
                                                   patience or early_stopping_patience))
        self.seed       = p.get("random_state", random_state)

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.net_: Optional[_LSTMNet] = None
        self.feature_names_: Optional[list] = None
        self.train_history_: dict = {"train_loss": [], "val_loss": []}

        torch.manual_seed(random_state)
        np.random.seed(random_state)

    # ── Data preparation ──────────────────────────────────────────────────────

    def _make_sequences(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Convert flat feature matrix to overlapping sequences.

        X shape (n, features) → sequences shape (n - seq_len + 1, seq_len, features)
        Each row t in the output is the window [t-seq_len+1 ... t].
        """
        n = len(X)
        seqs = np.stack([X[i : i + self.seq_len] for i in range(n - self.seq_len + 1)])
        X_t  = torch.tensor(seqs, dtype=torch.float32)

        if y is not None:
            # Label corresponds to the last step of each window
            y_t = torch.tensor(y[self.seq_len - 1:], dtype=torch.float32)
            return X_t, y_t

        return X_t, None

    # ── Training ──────────────────────────────────────────────────────────────

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val:   pd.DataFrame,
        y_val:   pd.Series,
    ) -> "LSTMModel":
        """
        Train the LSTM with early stopping on validation loss.

        Normalisation note: Features must be pre-scaled (StandardScaler
        or RobustScaler) before passing to the LSTM. Tree models are
        scale-invariant, but LSTM gradients are sensitive to feature scale.
        The experiment runner handles scaling before calling fit().
        """
        self.feature_names_ = list(X_train.columns)
        input_size = X_train.shape[1]

        # Build model
        self.net_ = _LSTMNet(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        criterion = nn.BCELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )

        # Build sequence tensors
        Xtr, ytr = self._make_sequences(X_train.values, y_train.values)
        Xvl, yvl = self._make_sequences(X_val.values,   y_val.values)

        train_loader = DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=self.batch_size,
            shuffle=False,    # IMPORTANT: no shuffle for time series
        )

        logger.info(
            "Training LSTM | device=%s | seq_len=%d | train_seqs=%d | val_seqs=%d | features=%d",
            self.device, self.seq_len, len(Xtr), len(Xvl), input_size,
        )

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(1, self.epochs + 1):
            # ── Train ───────────────────────────────────
            self.net_.train()
            train_losses = []
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                preds = self.net_(xb)
                loss  = criterion(preds, yb)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net_.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(loss.item())

            # ── Validate ─────────────────────────────────
            self.net_.eval()
            with torch.no_grad():
                Xvl_d = Xvl.to(self.device)
                yvl_d = yvl.to(self.device)
                val_preds = self.net_(Xvl_d)
                val_loss  = criterion(val_preds, yvl_d).item()

            train_loss = np.mean(train_losses)
            self.train_history_["train_loss"].append(train_loss)
            self.train_history_["val_loss"].append(val_loss)

            scheduler.step(val_loss)

            if epoch % 10 == 0 or epoch == 1:
                logger.info(
                    "  Epoch %3d/%d | train_loss=%.4f | val_loss=%.4f",
                    epoch, self.epochs, train_loss, val_loss,
                )

            # ── Early stopping ───────────────────────────
            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.info(
                        "Early stopping at epoch %d | best_val_loss=%.4f",
                        epoch, best_val_loss,
                    )
                    break

        # Restore best weights
        if best_state:
            self.net_.load_state_dict(best_state)

        logger.info("✅ LSTM trained | best_val_loss=%.4f", best_val_loss)
        return self

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return P(up) for each sample.

        Note: the LSTM needs seq_len rows to produce one prediction.
        For row t, the model uses features from [t-seq_len+1 ... t].
        The first seq_len-1 rows of X will produce no output — the
        returned array is shorter than len(X) by (seq_len - 1).
        The experiment runner aligns predictions with labels accordingly.
        """
        if self.net_ is None:
            raise RuntimeError("Model not trained. Call fit() first.")

        self.net_.eval()
        X_seq, _ = self._make_sequences(X.values)

        probs = []
        with torch.no_grad():
            for i in range(0, len(X_seq), self.batch_size):
                batch = X_seq[i : i + self.batch_size].to(self.device)
                p = self.net_(batch).cpu().numpy()
                probs.append(p)

        return np.concatenate(probs)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def plot_training_history(self) -> None:
        """Plot training and validation loss curves."""
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(self.train_history_["train_loss"], label="Train Loss")
            ax.plot(self.train_history_["val_loss"],   label="Val Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("BCE Loss")
            ax.set_title("LSTM Training History")
            ax.legend()
            plt.tight_layout()
            plt.show()
        except ImportError:
            logger.warning("matplotlib not available for plotting")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "config": {
                "seq_len": self.seq_len, "hidden_size": self.hidden_size,
                "num_layers": self.num_layers, "dropout": self.dropout,
                "batch_size": self.batch_size, "epochs": self.epochs,
                "lr": self.lr, "patience": self.patience, "seed": self.seed,
            },
            "net_state":      self.net_.state_dict() if self.net_ else None,
            "feature_names":  self.feature_names_,
            "train_history":  self.train_history_,
        }
        torch.save(state, path)
        logger.info("LSTM model saved → %s", path)

    @classmethod
    def load(cls, path: str | Path) -> "LSTMModel":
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
        model = cls(**init_cfg)
        if state["net_state"] and state["feature_names"]:
            model.feature_names_ = state["feature_names"]
            input_size = len(model.feature_names_)
            model.net_ = _LSTMNet(
                input_size=input_size,
                hidden_size=cfg["hidden_size"],
                num_layers=cfg["num_layers"],
                dropout=cfg["dropout"],
            )
            model.net_.load_state_dict(state["net_state"])
            model.net_.eval()
        model.train_history_ = state.get("train_history", {})
        return model