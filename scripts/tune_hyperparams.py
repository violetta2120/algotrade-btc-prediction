"""
tune_hyperparams.py
────────────────────
Optuna-based hyperparameter optimisation for XGBoost and LightGBM classifiers.

Design principles
-----------------
1. SAME SPLIT as run_experiments.py (time-based, NO shuffle, NO leakage).
2. Optimise ROC-AUC on the VALIDATION SET only — test set never touched.
3. Best params are written to configs/best_params.yaml and are automatically
   picked up by run_experiments.py on its next run.
4. Pruning via MedianPruner eliminates bad trials early.

Usage
-----
    pip install optuna
    python tune_hyperparams.py                        # tune all models, Primary exp
    python tune_hyperparams.py --model xgboost        # one model
    python tune_hyperparams.py --exp experiment_a     # one experiment
    python tune_hyperparams.py --trials 100           # more trials (default 50)
    python tune_hyperparams.py --no-lstm              # skip LSTM (recommended)
    python tune_hyperparams.py --verbose

Outputs
-------
    configs/best_params.yaml           ← merged into config.yaml on next run
    reports/optuna_xgboost.png         ← optimisation history + param importance
    reports/optuna_lightgbm.png
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:
    print("Optuna not installed. Run: pip install optuna")
    sys.exit(1)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.targets import build_all_targets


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


# ── Data utilities (same as run_experiments.py) ───────────────────────────────

def get_feature_cols(df: pd.DataFrame) -> list[str]:
    exclude = {c for c in df.columns if c.startswith("y_") or c == "fng_class"}
    return [c for c in df.columns
            if c not in exclude and df[c].dtype in [float, int, "float64", "int64"]]


def split_data(df, target_col, train_end, val_end, feature_cols):
    clean = df[feature_cols + [target_col]].dropna()
    train = clean[clean.index <= train_end]
    val   = clean[(clean.index > train_end) & (clean.index <= val_end)]
    return (
        train[feature_cols], train[target_col],
        val[feature_cols],   val[target_col],
    )


# ── XGBoost objective ─────────────────────────────────────────────────────────

def _xgboost_objective(trial, X_tr, y_tr, X_vl, y_vl):
    """Optuna objective: maximise validation ROC-AUC for XGBoost."""
    from xgboost import XGBClassifier

    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 1000, step=50),
        "max_depth":         trial.suggest_int("max_depth", 3, 10),
        "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":         trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "min_child_weight":  trial.suggest_int("min_child_weight", 1, 20),
        "gamma":             trial.suggest_float("gamma", 0.0, 1.0),
        "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "objective":         "binary:logistic",
        "eval_metric":       "logloss",
        "tree_method":       "hist",
        "random_state":      42,
        "verbosity":         0,
    }

    n_est = params.pop("n_estimators")
    model = XGBClassifier(n_estimators=n_est, **params,
                          early_stopping_rounds=30)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_vl, y_vl)],
        verbose=False,
    )

    proba = model.predict_proba(X_vl)[:, 1]
    return roc_auc_score(y_vl, proba)


# ── LightGBM objective ────────────────────────────────────────────────────────

def _lightgbm_objective(trial, X_tr, y_tr, X_vl, y_vl):
    """Optuna objective: maximise validation ROC-AUC for LightGBM."""
    import lightgbm as lgb

    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 1000, step=50),
        "max_depth":        trial.suggest_int("max_depth", 3, 12),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves":       trial.suggest_int("num_leaves", 15, 255),
        "min_child_samples":trial.suggest_int("min_child_samples", 5, 50),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
        "reg_lambda":       trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
        "objective":        "binary",
        "metric":           "auc",
        "verbosity":        -1,
        "random_state":     42,
    }

    n_est = params.pop("n_estimators")
    callbacks = [lgb.early_stopping(30, verbose=False),
                 lgb.log_evaluation(-1)]
    model = lgb.LGBMClassifier(n_estimators=n_est, **params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_vl, y_vl)],
        callbacks=callbacks,
    )

    proba = model.predict_proba(X_vl)[:, 1]
    return roc_auc_score(y_vl, proba)


# ── LSTM objective ────────────────────────────────────────────────────────────

def _lstm_objective(trial, X_tr_s, y_tr, X_vl_s, y_vl):
    """
    Optuna objective for LSTM.
    Only tunes architecture + regularisation — not training logistics.
    Fewer params since each trial is expensive (full training loop).
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    seq_len     = trial.suggest_int("seq_len",     20, 60, step=5)
    hidden_size = trial.suggest_int("hidden_size", 64, 256, step=32)
    num_layers  = trial.suggest_int("num_layers",  1, 3)
    dropout     = trial.suggest_float("dropout",   0.1, 0.5)
    lr          = trial.suggest_float("lr",        1e-4, 1e-2, log=True)

    # Build sequences
    def make_sequences(X, y):
        Xa = X.values.astype(np.float32)
        ya = y.values.astype(np.float32)
        Xs, ys = [], []
        for i in range(len(Xa) - seq_len + 1):
            Xs.append(Xa[i:i + seq_len])
            ys.append(ya[i + seq_len - 1])
        return np.array(Xs), np.array(ys)

    Xs_tr, ys_tr = make_sequences(X_tr_s, y_tr)
    Xs_vl, ys_vl = make_sequences(X_vl_s, y_vl)
    if len(Xs_tr) < 10 or len(Xs_vl) < 5:
        raise optuna.exceptions.TrialPruned()

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(Xs_tr), torch.tensor(ys_tr)),
        batch_size=64, shuffle=False,
    )

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(X_tr_s.shape[1], hidden_size, num_layers,
                                batch_first=True, dropout=dropout if num_layers > 1 else 0)
            self.drop = nn.Dropout(dropout)
            self.fc   = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return torch.sigmoid(self.fc(self.drop(out[:, -1, :])))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net    = _Net().to(device)
    opt    = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    # Quick training loop (fewer epochs for HPO)
    patience, best_auc, no_improve = 8, 0.0, 0
    for epoch in range(40):
        net.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.unsqueeze(1).to(device)
            opt.zero_grad()
            loss_fn(net(xb), yb).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        # Validate
        net.eval()
        with torch.no_grad():
            Xv = torch.tensor(Xs_vl).to(device)
            preds = net(Xv).cpu().numpy().squeeze()
        try:
            auc = roc_auc_score(ys_vl, preds)
        except Exception:
            raise optuna.exceptions.TrialPruned()

        trial.report(auc, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

        if auc > best_auc:
            best_auc = auc
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    return best_auc


# ── Optimisation harness ──────────────────────────────────────────────────────

OBJECTIVES = {
    "xgboost":  _xgboost_objective,
    "lightgbm": _lightgbm_objective,
    "lstm":     _lstm_objective,
}

# Params that go directly into the LSTM constructor (not the boosters)
LSTM_PARAMS = {"seq_len", "hidden_size", "num_layers", "dropout", "lr"}


def optimise_model(
    model_name: str,
    X_tr, y_tr, X_vl, y_vl,
    X_tr_s=None, X_vl_s=None,
    n_trials: int = 50,
    study_name: str = "btc_hpo",
) -> dict:
    """Run Optuna study and return best params."""
    logger = logging.getLogger(__name__)

    pruner  = optuna.pruners.MedianPruner(n_warmup_steps=5)
    sampler = optuna.samplers.TPESampler(seed=42)
    study   = optuna.create_study(
        direction="maximize",
        pruner=pruner,
        sampler=sampler,
        study_name=f"{study_name}_{model_name}",
    )

    if model_name == "lstm":
        obj = lambda trial: OBJECTIVES["lstm"](trial, X_tr_s, y_tr, X_vl_s, y_vl)
    else:
        obj = lambda trial: OBJECTIVES[model_name](trial, X_tr, y_tr, X_vl, y_vl)

    logger.info("Running %d Optuna trials for %s ...", n_trials, model_name.upper())
    study.optimize(obj, n_trials=n_trials, show_progress_bar=True)

    best = study.best_trial
    logger.info(
        "  Best trial #%d | AUC=%.4f | params: %s",
        best.number, best.value, best.params
    )
    return study


# ── Plot utilities ────────────────────────────────────────────────────────────

def plot_optuna_study(study, model_name: str, save_dir: Path) -> None:
    """Save optimisation history and param importance plots."""
    try:
        import matplotlib.pyplot as plt
        import optuna.visualization.matplotlib as ov

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Optimisation history
        ax = axes[0]
        values = [t.value for t in study.trials if t.value is not None]
        best_so_far = np.maximum.accumulate(values)
        ax.plot(values, alpha=0.5, label="Trial AUC", color="#90CAF9")
        ax.plot(best_so_far, color="#1565C0", linewidth=2, label="Best so far")
        ax.set_title(f"{model_name.upper()} — Optimisation History")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Validation ROC-AUC")
        ax.legend()
        ax.grid(alpha=0.3)

        # Param importances
        try:
            importances = optuna.importance.get_param_importances(study)
            names  = list(importances.keys())[:10]
            scores = [importances[n] for n in names]
            ax2 = axes[1]
            ax2.barh(names[::-1], scores[::-1], color="#1565C0")
            ax2.set_title(f"{model_name.upper()} — Hyperparameter Importances")
            ax2.set_xlabel("Importance (FCI)")
            ax2.grid(alpha=0.3, axis="x")
        except Exception:
            axes[1].set_visible(False)

        plt.suptitle(
            f"Optuna HPO — {model_name.upper()}  "
            f"(best AUC = {study.best_value:.4f})",
            fontweight="bold",
        )
        plt.tight_layout()
        save_path = save_dir / f"optuna_{model_name}.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logging.getLogger(__name__).info("Plot saved → %s", save_path)
    except Exception as e:
        logging.getLogger(__name__).warning("Could not plot Optuna study: %s", e)


# ── Save best params ──────────────────────────────────────────────────────────

def save_best_params(all_best: dict, save_path: Path) -> None:
    """
    Merge best params from all tuned models into configs/best_params.yaml.

    Structure mirrors config.yaml's `models` section:
        models:
          xgboost:
            params: {...}
          lightgbm:
            params: {...}
          lstm:
            params: {...}
    """
    out = {"models": {}}
    for mname, params in all_best.items():
        out["models"][mname] = {"params": params}

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        yaml.dump(out, f, default_flow_style=False, sort_keys=False)
    logging.getLogger(__name__).info(
        "Best params saved → %s\n"
        "To use them, copy models.{model}.params from best_params.yaml\n"
        "into configs/config.yaml and re-run: python run_experiments.py",
        save_path,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main(args: argparse.Namespace) -> None:
    logger = logging.getLogger("tune_hyperparams")
    cfg    = load_config()

    # ── Load features ─────────────────────────────────────────────────────────
    feat_path = PROJECT_ROOT / cfg["paths"]["processed"] / "features.csv"
    raw_path  = PROJECT_ROOT / cfg["paths"]["raw"] / "raw_dataset.csv"

    if feat_path.exists():
        df = pd.read_csv(feat_path, index_col=0, parse_dates=True)
        logger.info("Loaded features.csv: %d rows × %d cols", *df.shape)
    elif raw_path.exists():
        logger.warning("features.csv not found — falling back to raw_dataset.csv")
        df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        df = build_all_targets(df, cfg)
    else:
        logger.error("No data found. Run collect_data.py and feature_engineering.py first.")
        sys.exit(1)

    # ── Select experiment target ──────────────────────────────────────────────
    exp_target_map = {
        "primary":      "y_1d",
        "experiment_a": "y_1d_dz",
        "experiment_c": "y_logret_1d",
    }
    target_col = exp_target_map.get(args.exp, "y_1d")
    logger.info("Experiment: %s  |  Target: %s", args.exp, target_col)

    feature_cols = [c for c in df.columns
                    if not c.startswith("y_") and c != "fng_class"
                    and df[c].dtype in [float, int, "float64", "int64"]]

    sc = cfg["split"]
    X_tr, y_tr, X_vl, y_vl = split_data(
        df, target_col, sc["train_end"], sc["val_end"], feature_cols
    )
    logger.info("Train: %d | Val: %d", len(X_tr), len(X_vl))

    # Scaled versions for LSTM
    scaler = RobustScaler()
    X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), index=X_tr.index, columns=X_tr.columns)
    X_vl_s = pd.DataFrame(scaler.transform(X_vl),     index=X_vl.index, columns=X_vl.columns)

    # ── Select models ─────────────────────────────────────────────────────────
    models_to_tune = ["xgboost", "lightgbm"]
    if not args.no_lstm:
        models_to_tune.append("lstm")
    if args.model:
        models_to_tune = [args.model]

    # For classification target, skip lstm regressor distinction
    # (tuning is always for classifiers here)
    if target_col == "y_logret_1d":
        logger.info(
            "Note: for Experiment C (regression), you should tune regressors separately.\n"
            "      This script tunes classifiers. Regression uses the same architecture\n"
            "      with MSELoss — same hyperparams apply."
        )

    all_best = {}
    reports_dir = PROJECT_ROOT / cfg["paths"]["reports"]

    for mname in models_to_tune:
        logger.info("\n%s\nTuning %s ...\n%s", "=" * 60, mname.upper(), "=" * 60)
        study = optimise_model(
            mname,
            X_tr, y_tr, X_vl, y_vl,
            X_tr_s=X_tr_s, X_vl_s=X_vl_s,
            n_trials=args.trials,
        )
        all_best[mname] = study.best_params

        # For non-LSTM models: strip n_estimators into the booster param
        # (it's set separately in the sklearn wrapper)
        plot_optuna_study(study, mname, reports_dir)

    # ── Save best params ──────────────────────────────────────────────────────
    best_path = PROJECT_ROOT / "configs" / "best_params.yaml"
    save_best_params(all_best, best_path)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 55)
    print("HYPERPARAMETER TUNING COMPLETE")
    print("=" * 55)
    for mname, params in all_best.items():
        print(f"\n  {mname.upper()}")
        for k, v in params.items():
            print(f"    {k:25s} = {v}")
    print(f"\nBest params saved → configs/best_params.yaml")
    print("Copy relevant values into configs/config.yaml,")
    print("then re-run: python run_experiments.py")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optuna hyperparameter tuning for BTC prediction models."
    )
    parser.add_argument(
        "--exp",
        choices=["primary", "experiment_a", "experiment_c"],
        default="primary",
        help="Which experiment to tune for (default: primary)",
    )
    parser.add_argument(
        "--model",
        choices=["xgboost", "lightgbm", "lstm"],
        default=None,
        help="Tune one model only",
    )
    parser.add_argument(
        "--trials", type=int, default=50,
        help="Number of Optuna trials per model (default: 50)",
    )
    parser.add_argument(
        "--no-lstm", action="store_true",
        help="Skip LSTM tuning (much faster; recommended for quick runs)",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    setup_logging(args.verbose)
    main(args)