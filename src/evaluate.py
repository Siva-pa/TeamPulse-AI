"""
evaluate.py
============
Loads the trained TeamPulse AI model and computes a full evaluation
report across all six prediction heads: accuracy, precision, recall,
F1, ROC/AUC and confusion matrices for the two binary heads
(conflict, delivery delay), and MAE / RMSE / R^2 for the four
regression heads (burnout, morale, productivity, collaboration).

Run directly to evaluate the currently-saved model on the held-out
test split and write a JSON + PNG report to `reports/`:
    python -m src.evaluate
"""

from __future__ import annotations

from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras

from src.preprocessing import BINARY_TARGETS, REGRESSION_TARGETS, run_preprocessing_pipeline
from src.train import REG_SCALE, _prepare_targets
from src.utils import MODEL_PATH, REPORTS_DIR, get_logger, save_json, timeit

logger = get_logger(__name__)


@timeit
def load_trained_model() -> keras.Model:
    """Load the persisted `.keras` model from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"No trained model found at {MODEL_PATH}. Run `python -m src.train` first.")
    return keras.models.load_model(MODEL_PATH)


def evaluate_binary_head(y_true: np.ndarray, y_prob: np.ndarray, name: str, threshold: float = 0.5) -> Dict:
    """Compute classification metrics for one binary output head."""
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    logger.info(
        "[%s] acc=%.3f prec=%.3f recall=%.3f f1=%.3f auc=%s",
        name,
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1_score"],
        f"{metrics['auc']:.3f}" if metrics["auc"] is not None else "N/A",
    )
    return metrics


def evaluate_regression_head(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> Dict:
    """Compute regression metrics (on the original 0-100 scale) for one output head."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    r2 = float(r2_score(y_true, y_pred))
    metrics = {"mae": mae, "rmse": rmse, "r2_score": r2}
    logger.info("[%s] MAE=%.2f RMSE=%.2f R2=%.3f", name, mae, rmse, r2)
    return metrics


def _plot_roc_curves(roc_data: Dict[str, Dict], out_path) -> None:
    """Plot ROC curves for the binary heads on a single figure."""
    fig, ax = plt.subplots(figsize=(6, 6))
    for name, data in roc_data.items():
        ax.plot(data["fpr"], data["tpr"], label=f"{name} (AUC={data['auc']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("TeamPulse AI — ROC Curves")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved ROC curve plot -> %s", out_path)


def _plot_confusion_matrices(cms: Dict[str, np.ndarray], out_path) -> None:
    """Plot confusion matrices for the binary heads side by side."""
    fig, axes = plt.subplots(1, len(cms), figsize=(6 * len(cms), 5))
    if len(cms) == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, cms.items()):
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"Confusion Matrix — {name}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=14)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved confusion matrix plot -> %s", out_path)


@timeit
def run_evaluation() -> Dict:
    """
    Full evaluation pipeline: load the model + test split, compute
    metrics for every head, save plots, and return the combined
    metrics dict (also persisted as `reports/evaluation_report.json`).
    """
    model = load_trained_model()
    _, X_test, _, y_test, _ = run_preprocessing_pipeline(save_artifacts=False)
    X_test_np = X_test.to_numpy(dtype="float32")
    y_test_dict = _prepare_targets(y_test)

    preds = model.predict(X_test_np, verbose=0)
    # Keras returns a dict when the model has named outputs
    if not isinstance(preds, dict):
        preds = dict(zip(model.output_names, preds))

    report: Dict[str, Dict] = {}
    roc_data = {}
    cms = {}

    for target in BINARY_TARGETS:
        y_true = y_test_dict[target].astype(int)
        y_prob = preds[target].ravel()
        metrics = evaluate_binary_head(y_true, y_prob, target)
        report[target] = metrics
        if metrics["auc"] is not None:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_data[target] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": metrics["auc"]}
        cms[target] = np.array(metrics["confusion_matrix"])

    for target in REGRESSION_TARGETS:
        y_true = y_test_dict[target] * REG_SCALE
        y_pred = preds[target].ravel() * REG_SCALE
        report[target] = evaluate_regression_head(y_true, y_pred, target)

    if roc_data:
        _plot_roc_curves(roc_data, REPORTS_DIR / "roc_curves.png")
    if cms:
        _plot_confusion_matrices(cms, REPORTS_DIR / "confusion_matrices.png")

    save_json(report, REPORTS_DIR / "evaluation_report.json")
    logger.info("Evaluation report saved -> %s", REPORTS_DIR / "evaluation_report.json")
    return report


if __name__ == "__main__":
    evaluation_report = run_evaluation()
    print("\n=== TeamPulse AI — Evaluation Report ===")
    for head, metrics in evaluation_report.items():
        print(f"\n{head}:")
        for k, v in metrics.items():
            if k != "confusion_matrix":
                print(f"  {k}: {v}")
