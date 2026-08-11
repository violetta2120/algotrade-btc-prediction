"""
shap_analysis.py
────────────────
SHAP (SHapley Additive exPlanations) feature importance analysis.

Why SHAP?
---------
Standard model feature importances (gain, split count) suffer from two problems:
  1. They are model-specific — you can't compare XGBoost vs LightGBM fairly.
  2. They measure average contribution across all decisions, not per-sample impact.

SHAP solves both: it attributes each prediction to each feature in a theoretically
grounded way (Shapley values from cooperative game theory). This lets us:
  - Rank features consistently across models
  - See which features PUSH a prediction UP or DOWN (directionality)
  - Identify feature interactions and nonlinearities

This module provides:
  - compute_shap_values(model, X) → np.ndarray
  - plot_beeswarm(shap_values, X, title, save_path)
  - plot_bar(shap_values, X, title, save_path)
  - plot_dependence(shap_values, X, feature, interaction_feature, save_path)
  - plot_waterfall(shap_values, X, idx, title, save_path)
  - run_full_shap_analysis(model, X, model_name, exp_name, save_dir)

Exports
-------
run_full_shap_analysis(model, X_test, model_name, exp_name, save_dir)
"""

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Lazy import shap so the rest of the codebase doesn't break if it's not installed
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("shap not installed. Run: pip install shap")


# ── Core: compute SHAP values ─────────────────────────────────────────────────

def compute_shap_values(
    model,
    X: pd.DataFrame,
    background_n: int = 200,
) -> Optional[np.ndarray]:
    """
    Compute SHAP values for a fitted model.

    Uses TreeExplainer for XGBoost/LightGBM (fast, exact).
    Falls back to KernelExplainer for other models (slow, approximate).

    Parameters
    ----------
    model : fitted model with predict_proba or predict method
    X : pd.DataFrame — samples to explain (typically X_test)
    background_n : int — number of background samples for KernelExplainer

    Returns
    -------
    np.ndarray of shape (n_samples, n_features)
        SHAP values for class=1 (probability of UP movement)
        Returns None if shap is not installed or computation fails.
    """
    if not SHAP_AVAILABLE:
        return None

    # Detect the underlying sklearn / xgboost / lgbm model
    underlying = None
    if hasattr(model, "_model"):           # our wrapper classes store _model
        underlying = model._model
    elif hasattr(model, "model_"):
        underlying = model.model_
    else:
        underlying = model

    try:
        # TreeExplainer works for XGBoost, LightGBM, sklearn trees
        explainer   = shap.TreeExplainer(underlying)
        shap_values = explainer.shap_values(X)

        # LightGBM TreeExplainer returns a list [class0, class1]
        if isinstance(shap_values, list):
            shap_values = shap_values[1]   # take class=1

        logger.info("  SHAP values computed via TreeExplainer: shape=%s", shap_values.shape)
        return shap_values

    except Exception as e_tree:
        logger.debug("TreeExplainer failed (%s), falling back to KernelExplainer", e_tree)
        try:
            # KernelExplainer: model-agnostic but slow
            predict_fn = (model.predict_proba
                          if hasattr(model, "predict_proba") else model.predict)
            background = shap.sample(X, min(background_n, len(X)))
            explainer   = shap.KernelExplainer(
                lambda x: predict_fn(pd.DataFrame(x, columns=X.columns))[:, 1],
                background,
            )
            shap_values = explainer.shap_values(X, nsamples=100)
            logger.info("  SHAP values computed via KernelExplainer: shape=%s",
                        np.array(shap_values).shape)
            return np.array(shap_values)
        except Exception as e_kernel:
            logger.error("SHAP computation failed: %s", e_kernel)
            return None


# ── Plot: beeswarm (best summary plot) ───────────────────────────────────────

def plot_beeswarm(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    title: str = "SHAP Beeswarm",
    save_path: Optional[Path] = None,
    max_display: int = 20,
) -> None:
    """
    Beeswarm plot: each dot is one sample.

    - X-axis: SHAP value (positive = pushes toward BUY signal)
    - Y-axis: feature ranked by mean |SHAP|
    - Color: feature value (red=high, blue=low)

    This is the richest SHAP summary plot — it shows both the magnitude
    AND direction of each feature's impact, and the spread of effects.
    """
    if not SHAP_AVAILABLE:
        return

    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, max(6, max_display * 0.35)))
    shap_exp = shap.Explanation(
        values=shap_values,
        data=X.values,
        feature_names=list(X.columns),
    )
    shap.plots.beeswarm(shap_exp, max_display=max_display, show=False)
    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("  Beeswarm saved → %s", save_path)
    plt.close()


# ── Plot: bar (mean |SHAP| per feature) ──────────────────────────────────────

def plot_bar(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    title: str = "SHAP Feature Importance",
    save_path: Optional[Path] = None,
    max_display: int = 20,
) -> pd.Series:
    """
    Bar plot of mean |SHAP value| per feature.

    Returns a pd.Series (feature → importance) sorted descending.
    This can be saved to CSV for the technical report.
    """
    if not SHAP_AVAILABLE:
        return pd.Series(dtype=float)

    import matplotlib.pyplot as plt

    mean_abs = pd.Series(
        np.abs(shap_values).mean(axis=0),
        index=X.columns,
    ).sort_values(ascending=False)

    top = mean_abs.head(max_display)

    fig, ax = plt.subplots(figsize=(8, max(5, max_display * 0.32)))
    top.iloc[::-1].plot(kind="barh", ax=ax, color="#1565C0", edgecolor="white")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(alpha=0.3, axis="x")
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("  Bar plot saved → %s", save_path)
    plt.close()

    return mean_abs


# ── Plot: dependence (SHAP vs feature value) ─────────────────────────────────

def plot_dependence(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    feature: str,
    interaction_feature: str = "auto",
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:
    """
    Dependence plot for a single feature.

    Shows how the SHAP value changes as the feature value changes.
    Color encodes a second feature (interaction). Nonlinear relationships
    and threshold effects are clearly visible.

    interaction_feature : str or "auto"
        Feature to use for coloring. "auto" selects the strongest interaction.
    """
    if not SHAP_AVAILABLE or feature not in X.columns:
        return

    import matplotlib.pyplot as plt

    idx = list(X.columns).index(feature)
    feat_shap = shap_values[:, idx]
    feat_vals = X[feature].values

    # Interaction coloring
    if interaction_feature == "auto":
        correlations = [
            abs(np.corrcoef(shap_values[:, i], feat_vals)[0, 1])
            for i in range(shap_values.shape[1])
        ]
        correlations[idx] = 0   # exclude self
        best_idx = int(np.argmax(correlations))
        interaction_feature = X.columns[best_idx]

    color_vals = X[interaction_feature].values

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(feat_vals, feat_shap, c=color_vals, cmap="coolwarm",
                    alpha=0.6, s=10, edgecolors="none")
    plt.colorbar(sc, ax=ax, label=interaction_feature)
    ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
    ax.set_xlabel(feature)
    ax.set_ylabel(f"SHAP value for {feature}")
    ax.set_title(title or f"Dependence: {feature} (color={interaction_feature})",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("  Dependence plot saved → %s", save_path)
    plt.close()


# ── Plot: waterfall (single-sample explanation) ───────────────────────────────

def plot_waterfall(
    shap_values: np.ndarray,
    X: pd.DataFrame,
    idx: int = 0,
    base_value: float = 0.5,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
    max_display: int = 15,
) -> None:
    """
    Waterfall plot for a single prediction.

    Shows exactly how each feature pushes the model output from the base
    value (average prediction) to the final prediction for sample `idx`.

    Ideal for academic report: pick an interesting date (e.g., a crash day
    or a strong bull day) and show what drove the prediction.
    """
    if not SHAP_AVAILABLE:
        return

    import matplotlib.pyplot as plt

    shap_exp = shap.Explanation(
        values=shap_values[idx],
        base_values=base_value,
        data=X.iloc[idx].values,
        feature_names=list(X.columns),
    )

    plt.figure(figsize=(10, max(5, max_display * 0.35)))
    shap.plots.waterfall(shap_exp, max_display=max_display, show=False)
    if title:
        plt.title(title, fontsize=12, fontweight="bold", pad=12)
    plt.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("  Waterfall saved → %s", save_path)
    plt.close()


# ── Master function ───────────────────────────────────────────────────────────

def run_full_shap_analysis(
    model,
    X_test: pd.DataFrame,
    model_name: str,
    exp_name: str,
    save_dir: Path,
    top_features_for_dependence: int = 3,
    waterfall_indices: Optional[list] = None,
) -> Optional[pd.Series]:
    """
    Run all SHAP plots for one model × experiment combination.

    Creates:
      {save_dir}/
        shap_{model}_{exp}_beeswarm.png
        shap_{model}_{exp}_bar.png
        shap_{model}_{exp}_dependence_{feature}.png   (top N features)
        shap_{model}_{exp}_waterfall_{idx}.png        (selected samples)
        shap_{model}_{exp}_importance.csv             (importances table)

    Parameters
    ----------
    model : fitted model (XGBoostModel, LightGBMModel, or raw sklearn estimator)
    X_test : pd.DataFrame
    model_name : str — used in filenames (e.g. "xgboost")
    exp_name : str   — used in filenames (e.g. "primary")
    save_dir : Path  — where to save plots
    top_features_for_dependence : int
        Generate dependence plots for the top N most important features.
    waterfall_indices : list of int
        Row indices of X_test to generate waterfall plots for.
        Defaults to [0, len(X_test)//2, len(X_test)-1].

    Returns
    -------
    pd.Series with feature importances (mean |SHAP|), or None.
    """
    if not SHAP_AVAILABLE:
        logger.warning("SHAP not available — skipping analysis.")
        return None

    label = f"{model_name}_{exp_name}".replace(" ", "_").lower()
    logger.info("\n── SHAP analysis: %s / %s ──", model_name.upper(), exp_name)

    # 1. Compute SHAP values
    shap_values = compute_shap_values(model, X_test)
    if shap_values is None:
        return None

    if shap_values.shape != (len(X_test), X_test.shape[1]):
        logger.error(
            "SHAP shape mismatch: got %s, expected (%d, %d)",
            shap_values.shape, len(X_test), X_test.shape[1],
        )
        return None

    # 2. Beeswarm
    plot_beeswarm(
        shap_values, X_test,
        title=f"SHAP Beeswarm — {model_name.upper()} / {exp_name}",
        save_path=save_dir / f"shap_{label}_beeswarm.png",
    )

    # 3. Bar + save importance CSV
    importance = plot_bar(
        shap_values, X_test,
        title=f"SHAP Feature Importance — {model_name.upper()} / {exp_name}",
        save_path=save_dir / f"shap_{label}_bar.png",
    )
    if not importance.empty:
        csv_path = save_dir / f"shap_{label}_importance.csv"
        importance.to_csv(csv_path, header=["mean_abs_shap"])
        logger.info("  Importance CSV saved → %s", csv_path)

    # 4. Dependence plots for top features
    top_feats = importance.index[:top_features_for_dependence].tolist()
    for feat in top_feats:
        plot_dependence(
            shap_values, X_test, feature=feat,
            title=f"Dependence: {feat} — {model_name.upper()}",
            save_path=save_dir / f"shap_{label}_dependence_{feat}.png",
        )

    # 5. Waterfall plots
    if waterfall_indices is None:
        waterfall_indices = [0, len(X_test) // 2, len(X_test) - 1]
    waterfall_indices = [i for i in waterfall_indices if 0 <= i < len(X_test)]

    # Estimate base value (mean predicted proba on test set)
    try:
        if hasattr(model, "predict_proba"):
            base_value = float(model.predict_proba(X_test)[:, 1].mean())
        else:
            base_value = 0.5
    except Exception:
        base_value = 0.5

    for i in waterfall_indices:
        date_label = str(X_test.index[i].date()) if hasattr(X_test.index[i], "date") else str(i)
        plot_waterfall(
            shap_values, X_test, idx=i,
            base_value=base_value,
            title=f"SHAP Waterfall — {model_name.upper()} / {exp_name} [{date_label}]",
            save_path=save_dir / f"shap_{label}_waterfall_{date_label}.png",
        )

    logger.info("  SHAP analysis complete for %s / %s", model_name, exp_name)
    return importance
