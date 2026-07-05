"""
train.py
========
Builds and trains the TeamPulse AI Artificial Neural Network: a single
shared-trunk, multi-output Keras model that simultaneously predicts:

    * conflict_label          (binary classification -> sigmoid)
    * delivery_delay          (binary classification -> sigmoid)
    * burnout_level           (bounded regression 0-100 -> sigmoid * 100)
    * morale_score            (bounded regression 0-100 -> sigmoid * 100)
    * productivity_score      (bounded regression 0-100 -> sigmoid * 100)
    * collaboration_score     (bounded regression 0-100 -> sigmoid * 100)

Architecture (shared trunk feeding six output heads):

    Input -> Dense(256) -> BatchNorm -> Dropout
          -> Dense(128) -> Dense(64) -> Dropout
          -> Dense(32)  -> Dense(16)
          -> [six output heads]

Run directly to train from scratch and persist the model:
    python -m src.train
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.preprocessing import ALL_TARGETS, BINARY_TARGETS, REGRESSION_TARGETS, run_preprocessing_pipeline
from src.utils import MODEL_PATH, MODELS_DIR, RANDOM_SEED, REPORTS_DIR, get_logger, save_json, set_global_seed, timeit

logger = get_logger(__name__)

REG_SCALE = 100.0  # regression targets are 0-100; model heads output 0-1 via sigmoid


def build_model(input_dim: int, seed: int = RANDOM_SEED) -> keras.Model:
    """
    Construct the multi-output ANN described in the architecture above.

    Parameters
    ----------
    input_dim : int
        Number of input features after preprocessing.
    seed : int
        Random seed for weight initialization.

    Returns
    -------
    keras.Model
        An uncompiled-at-return-time (compiled inside this function)
        Keras functional-API model with six named output heads.
    """
    initializer = keras.initializers.HeNormal(seed=seed)
    inputs = keras.Input(shape=(input_dim,), name="employee_features")

    x = layers.Dense(256, activation="relu", kernel_initializer=initializer, name="dense_256")(inputs)
    x = layers.BatchNormalization(name="batch_norm_1")(x)
    x = layers.Dropout(0.30, name="dropout_1")(x)

    x = layers.Dense(128, activation="relu", kernel_initializer=initializer, name="dense_128")(x)
    x = layers.Dense(64, activation="relu", kernel_initializer=initializer, name="dense_64")(x)
    x = layers.Dropout(0.20, name="dropout_2")(x)

    x = layers.Dense(32, activation="relu", kernel_initializer=initializer, name="dense_32")(x)
    shared_repr = layers.Dense(16, activation="relu", kernel_initializer=initializer, name="dense_16_shared")(x)

    outputs: Dict[str, tf.Tensor] = {}
    for target in BINARY_TARGETS:
        outputs[target] = layers.Dense(1, activation="sigmoid", name=target)(shared_repr)
    for target in REGRESSION_TARGETS:
        outputs[target] = layers.Dense(1, activation="sigmoid", name=target)(shared_repr)

    model = keras.Model(inputs=inputs, outputs=outputs, name="TeamPulseAI_ANN")

    losses = {t: "binary_crossentropy" for t in BINARY_TARGETS}
    losses.update({t: "mse" for t in REGRESSION_TARGETS})

    loss_weights = {t: 1.0 for t in BINARY_TARGETS}
    loss_weights.update({t: 1.0 for t in REGRESSION_TARGETS})

    metrics = {t: [keras.metrics.AUC(name="auc"), keras.metrics.BinaryAccuracy(name="acc")] for t in BINARY_TARGETS}
    metrics.update({t: [keras.metrics.MeanAbsoluteError(name="mae")] for t in REGRESSION_TARGETS})

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=losses,
        loss_weights=loss_weights,
        metrics=metrics,
    )
    return model


def _prepare_targets(y: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Split the target DataFrame into a dict of per-head numpy arrays,
    scaling regression targets from [0, 100] down to [0, 1]."""
    target_dict: Dict[str, np.ndarray] = {}
    for col in BINARY_TARGETS:
        target_dict[col] = y[col].to_numpy(dtype="float32")
    for col in REGRESSION_TARGETS:
        target_dict[col] = (y[col].to_numpy(dtype="float32") / REG_SCALE)
    return target_dict


@timeit
def train_model(epochs: int = 60, batch_size: int = 256) -> tuple[keras.Model, keras.callbacks.History]:
    """
    Run the full training pipeline: preprocess data, build the ANN,
    train with early stopping / LR scheduling / checkpointing, and
    persist the best model plus training-history artifacts.

    Parameters
    ----------
    epochs : int
        Maximum number of training epochs (early stopping will
        typically halt sooner).
    batch_size : int
        Mini-batch size.

    Returns
    -------
    (model, history)
    """
    set_global_seed(RANDOM_SEED)
    X_train, X_test, y_train, y_test, feature_columns = run_preprocessing_pipeline()

    X_train_np = X_train.to_numpy(dtype="float32")
    X_test_np = X_test.to_numpy(dtype="float32")
    y_train_dict = _prepare_targets(y_train)
    y_test_dict = _prepare_targets(y_test)

    model = build_model(input_dim=X_train_np.shape[1])
    model.summary(print_fn=lambda line: logger.info(line))

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH), monitor="val_loss", save_best_only=True, verbose=1
        ),
    ]

    logger.info("Starting training: %d max epochs, batch size %d", epochs, batch_size)
    history = model.fit(
        X_train_np,
        y_train_dict,
        validation_data=(X_test_np, y_test_dict),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    model.save(MODEL_PATH)
    logger.info("Model saved -> %s", MODEL_PATH)

    _save_training_history_plot(history)
    save_json(
        {k: [float(v) for v in vals] for k, vals in history.history.items()},
        MODELS_DIR / "training_history.json",
    )

    return model, history


def _save_training_history_plot(history: keras.callbacks.History) -> None:
    """Plot total training/validation loss curves and save to reports/."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Validation Loss")
    axes[0].set_title("TeamPulse AI — Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    conflict_auc_key = "conflict_label_auc"
    val_conflict_auc_key = "val_conflict_label_auc"
    if conflict_auc_key in history.history:
        axes[1].plot(history.history[conflict_auc_key], label="Train Conflict AUC")
        axes[1].plot(history.history[val_conflict_auc_key], label="Validation Conflict AUC")
        axes[1].set_title("Conflict Head — AUC")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("AUC")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    out_path = REPORTS_DIR / "training_history.png"
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved training history plot -> %s", out_path)


if __name__ == "__main__":
    trained_model, hist = train_model()
    print("Training complete.")
    print(f"Final validation loss: {hist.history['val_loss'][-1]:.4f}")
