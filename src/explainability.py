"""
explainability.py
==================
Explainable AI layer for TeamPulse AI, built on SHAP. Since the ANN is
a multi-output Keras model, each explanation targets one prediction
head at a time (e.g. "burnout_level" or "conflict_label") via a
model-agnostic ``shap.KernelExplainer`` wrapped around that head's
output. This keeps the explainer robust to the underlying Keras
architecture while still producing genuine, locally-faithful
attributions.

Generates and saves:
    * Global feature importance (bar chart)
    * SHAP summary / beeswarm plot
    * Waterfall plot for a single prediction
    * Decision plot for a handful of predictions
    * Force plot (saved as a static image) for a single prediction

Run directly to generate all plots for the default target
("burnout_level") using a sample of the test set:
    python -m src.explainability
"""

from __future__ import annotations

from typing import Callable, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from tensorflow import keras

from src.preprocessing import BINARY_TARGETS, REGRESSION_TARGETS, run_preprocessing_pipeline
from src.train import REG_SCALE
from src.utils import MODEL_PATH, REPORTS_DIR, get_logger, timeit

logger = get_logger(__name__)

EXPLAIN_DIR = REPORTS_DIR / "explainability"
EXPLAIN_DIR.mkdir(parents=True, exist_ok=True)


def _make_predict_fn(model: keras.Model, target: str) -> Callable[[np.ndarray], np.ndarray]:
    """Build a numpy-in/numpy-out prediction function for a single output head."""
    is_regression = target in REGRESSION_TARGETS
    scale = REG_SCALE if is_regression else 1.0

    def predict_fn(X: np.ndarray) -> np.ndarray:
        preds = model.predict(X, verbose=0)
        if not isinstance(preds, dict):
            preds = dict(zip(model.output_names, preds))
        return preds[target].ravel() * scale

    return predict_fn


@timeit
def build_explainer(
    target: str = "burnout_level", n_background: int = 40
) -> tuple[shap.KernelExplainer, pd.DataFrame, List[str]]:
    """
    Build a SHAP KernelExplainer for the given prediction head.

    Returns
    -------
    (explainer, background_sample, feature_names)
    """
    if target not in BINARY_TARGETS + REGRESSION_TARGETS:
        raise ValueError(f"Unknown target '{target}'. Must be one of {BINARY_TARGETS + REGRESSION_TARGETS}")

    model = keras.models.load_model(MODEL_PATH)
    X_train, X_test, _, _, feature_columns = run_preprocessing_pipeline(save_artifacts=False)

    background = shap.sample(X_train, n_background, random_state=42)
    predict_fn = _make_predict_fn(model, target)

    explainer = shap.KernelExplainer(predict_fn, background)
    return explainer, X_test, feature_columns


@timeit
def explain_predictions(
    target: str = "burnout_level", n_samples: int = 15, n_background: int = 40
) -> shap.Explanation:
    """
    Compute SHAP values for ``n_samples`` rows of the test set for a
    given prediction head, and render the full suite of explainability
    plots (feature importance, summary, waterfall, decision, force).

    Parameters
    ----------
    target : str
        Which prediction head to explain (e.g. "burnout_level", "conflict_label").
    n_samples : int
        Number of test rows to explain.
    n_background : int
        Number of background rows used as the SHAP reference distribution.

    Returns
    -------
    shap.Explanation
        The full SHAP explanation object (values, base value, data, feature names).
    """
    explainer, X_test, feature_columns = build_explainer(target, n_background)
    X_sample = X_test.sample(n=min(n_samples, len(X_test)), random_state=42)

    logger.info("Computing SHAP values for target='%s' over %d samples...", target, len(X_sample))
    shap_values = explainer.shap_values(X_sample.to_numpy(), nsamples=100, silent=True)

    explanation = shap.Explanation(
        values=np.array(shap_values),
        base_values=np.repeat(explainer.expected_value, len(X_sample)),
        data=X_sample.to_numpy(),
        feature_names=feature_columns,
    )

    _save_feature_importance(explanation, target)
    _save_summary_plot(explanation, target)
    _save_waterfall_plot(explanation, target, index=0)
    _save_decision_plot(explanation, target)
    _save_force_plot(explanation, target, index=0)

    logger.info("Explainability plots saved to %s", EXPLAIN_DIR)
    return explanation


def _save_feature_importance(explanation: shap.Explanation, target: str) -> None:
    mean_abs = np.abs(explanation.values).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:15]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(
        [explanation.feature_names[i] for i in order][::-1],
        mean_abs[order][::-1],
        color="#4C72B0",
    )
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(f"Feature Importance — {target}")
    plt.tight_layout()
    plt.savefig(EXPLAIN_DIR / f"{target}_feature_importance.png", dpi=150)
    plt.close(fig)


def _save_summary_plot(explanation: shap.Explanation, target: str) -> None:
    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(explanation.values, explanation.data, feature_names=explanation.feature_names, show=False)
    plt.title(f"SHAP Summary — {target}")
    plt.tight_layout()
    plt.savefig(EXPLAIN_DIR / f"{target}_summary.png", dpi=150)
    plt.close(fig)


def _save_waterfall_plot(explanation: shap.Explanation, target: str, index: int) -> None:
    fig = plt.figure(figsize=(9, 7))
    shap.plots.waterfall(explanation[index], show=False)
    plt.title(f"SHAP Waterfall — {target} (sample #{index})")
    plt.tight_layout()
    plt.savefig(EXPLAIN_DIR / f"{target}_waterfall.png", dpi=150)
    plt.close(fig)


def _save_decision_plot(explanation: shap.Explanation, target: str) -> None:
    fig = plt.figure(figsize=(9, 8))
    shap.decision_plot(
        explanation.base_values[0],
        explanation.values,
        feature_names=list(explanation.feature_names),
        show=False,
    )
    plt.title(f"SHAP Decision Plot — {target}")
    plt.tight_layout()
    plt.savefig(EXPLAIN_DIR / f"{target}_decision.png", dpi=150)
    plt.close(fig)


def _save_force_plot(explanation: shap.Explanation, target: str, index: int) -> None:
    fig = plt.figure(figsize=(14, 3))
    shap.force_plot(
        explanation.base_values[index],
        explanation.values[index],
        explanation.data[index],
        feature_names=list(explanation.feature_names),
        matplotlib=True,
        show=False,
    )
    plt.title(f"SHAP Force Plot — {target} (sample #{index})")
    plt.tight_layout()
    plt.savefig(EXPLAIN_DIR / f"{target}_force.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    explain_predictions(target="burnout_level", n_samples=15, n_background=40)
    print(f"Explainability plots written to: {EXPLAIN_DIR}")
