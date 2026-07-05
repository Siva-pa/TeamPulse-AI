"""
predict.py
==========
End-to-end inference path for TeamPulse AI: takes raw employee-level
input (as a dict or DataFrame), replays the exact preprocessing steps
used at training time (feature engineering -> one-hot encode -> scale),
runs the trained ANN, and returns human-readable predictions in the
original 0-100 / 0-1 scales.

This module is the single source of truth used by both the Streamlit
dashboard and the FastAPI service, so predictions are guaranteed to be
consistent across both surfaces.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List

import numpy as np
import pandas as pd
from tensorflow import keras

from src.feature_engineering import engineer_features
from src.preprocessing import BINARY_TARGETS, CATEGORICAL_COLUMNS, REGRESSION_TARGETS
from src.train import REG_SCALE
from src.utils import (
    ENCODER_PATH,
    FEATURE_LIST_PATH,
    MODEL_PATH,
    SCALER_PATH,
    get_logger,
    load_joblib,
    load_json,
    score_to_level,
)

logger = get_logger(__name__)

REQUIRED_RAW_FIELDS = [
    "department",
    "team_size",
    "daily_messages",
    "positive_sentiment",
    "negative_sentiment",
    "meeting_hours",
    "working_hours",
    "weekend_work",
    "response_time",
    "commit_frequency",
    "jira_updates",
    "code_reviews",
    "reopened_tasks",
    "task_completion_rate",
    "stress_index",
    "communication_score",
    "manager_feedback",
    "peer_feedback",
]


@lru_cache(maxsize=1)
def _load_artifacts():
    """Load and cache the model, scaler, encoder, and feature-column list."""
    logger.info("Loading model + preprocessing artifacts...")
    model = keras.models.load_model(MODEL_PATH)
    scaler = load_joblib(SCALER_PATH)
    encoder = load_joblib(ENCODER_PATH)
    feature_columns: List[str] = load_json(FEATURE_LIST_PATH)
    return model, scaler, encoder, feature_columns


def _prepare_inference_frame(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Replay feature engineering + encoding + scaling for inference rows."""
    model, scaler, encoder, feature_columns = _load_artifacts()

    engineered = engineer_features(raw_df)

    encoded = encoder.transform(engineered[CATEGORICAL_COLUMNS])
    encoded_cols = encoder.get_feature_names_out(CATEGORICAL_COLUMNS)
    encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=engineered.index)

    merged = pd.concat([engineered.drop(columns=CATEGORICAL_COLUMNS), encoded_df], axis=1)

    # Ensure every training-time feature column is present, in the right order.
    for col in feature_columns:
        if col not in merged.columns:
            merged[col] = 0.0
    merged = merged[feature_columns]

    scaled_values = scaler.transform(merged)
    return pd.DataFrame(scaled_values, columns=feature_columns, index=merged.index)


def _format_predictions(raw_preds: Dict[str, np.ndarray], row_idx: int) -> Dict:
    """Convert one row of raw model outputs into a human-readable dict."""
    result: Dict = {}
    for target in BINARY_TARGETS:
        prob = float(raw_preds[target][row_idx][0])
        result[f"{target.replace('_label', '')}_probability" if target == "conflict_label" else f"{target}_probability"] = prob
    for target in REGRESSION_TARGETS:
        value = float(raw_preds[target][row_idx][0]) * REG_SCALE
        result[target] = round(value, 1)

    result["burnout_risk_level"] = score_to_level(result["burnout_level"])
    result["morale_level"] = score_to_level(result["morale_score"])
    result["productivity_level"] = score_to_level(result["productivity_score"])
    result["collaboration_level"] = score_to_level(result["collaboration_score"])
    result["conflict_risk_level"] = score_to_level(result["conflict_probability"] * 100)
    result["delivery_delay_risk_level"] = score_to_level(result["delivery_delay_probability"] * 100)
    return result


def predict_batch(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run inference for a batch of raw employee records.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Rows containing (at minimum) the columns in ``REQUIRED_RAW_FIELDS``.

    Returns
    -------
    pd.DataFrame
        One row per input record with all predicted scores/probabilities
        and risk levels appended.
    """
    model, *_ = _load_artifacts()
    X = _prepare_inference_frame(raw_df)
    raw_preds = model.predict(X.to_numpy(dtype="float32"), verbose=0)
    if not isinstance(raw_preds, dict):
        raw_preds = dict(zip(model.output_names, raw_preds))

    records = [_format_predictions(raw_preds, i) for i in range(len(raw_df))]
    result_df = pd.DataFrame(records)
    result_df.index = raw_df.index
    return pd.concat([raw_df.reset_index(drop=True), result_df.reset_index(drop=True)], axis=1)


def predict_single(record: dict) -> Dict:
    """
    Run inference for a single employee record supplied as a dict.

    Parameters
    ----------
    record : dict
        Raw feature values; missing optional fields default sensibly.

    Returns
    -------
    dict
        Predicted scores, probabilities, and risk levels for this employee.
    """
    missing = [f for f in REQUIRED_RAW_FIELDS if f not in record]
    if missing:
        raise ValueError(f"Missing required fields for prediction: {missing}")

    raw_df = pd.DataFrame([record])
    result_df = predict_batch(raw_df)
    prediction_columns = [c for c in result_df.columns if c not in raw_df.columns]
    return result_df.iloc[0][prediction_columns].to_dict()


if __name__ == "__main__":
    sample = {
        "department": "Engineering",
        "team_size": 8,
        "daily_messages": 55,
        "positive_sentiment": 0.35,
        "negative_sentiment": 0.55,
        "meeting_hours": 9.5,
        "working_hours": 11.2,
        "weekend_work": 3,
        "response_time": 80,
        "commit_frequency": 3,
        "jira_updates": 4,
        "code_reviews": 2,
        "reopened_tasks": 5,
        "task_completion_rate": 0.58,
        "stress_index": 78,
        "communication_score": 40,
        "manager_feedback": 4.5,
        "peer_feedback": 5.0,
    }
    prediction = predict_single(sample)
    print("Prediction for sample overloaded engineer:")
    for k, v in prediction.items():
        print(f"  {k}: {v}")
