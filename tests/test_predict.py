"""
Integration tests for src/predict.py.

These tests require the trained model + preprocessing artifacts to
exist on disk (run `python -m src.train` first, which also runs
preprocessing). They are skipped automatically if artifacts are
missing, so `pytest` remains runnable in a fresh checkout before
training.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.predict import REQUIRED_RAW_FIELDS, predict_batch, predict_single
from src.utils import ENCODER_PATH, MODEL_PATH, SCALER_PATH

ARTIFACTS_AVAILABLE = MODEL_PATH.exists() and SCALER_PATH.exists() and ENCODER_PATH.exists()

pytestmark = pytest.mark.skipif(
    not ARTIFACTS_AVAILABLE, reason="Trained model artifacts not found; run `python -m src.train` first."
)

SAMPLE_RECORD = {
    "department": "Engineering",
    "team_size": 8,
    "daily_messages": 45,
    "positive_sentiment": 0.5,
    "negative_sentiment": 0.3,
    "meeting_hours": 6,
    "working_hours": 9,
    "weekend_work": 1,
    "response_time": 35,
    "commit_frequency": 6,
    "jira_updates": 8,
    "code_reviews": 5,
    "reopened_tasks": 1,
    "task_completion_rate": 0.85,
    "stress_index": 35,
    "communication_score": 65,
    "manager_feedback": 7.0,
    "peer_feedback": 7.0,
}


def test_predict_single_returns_all_expected_keys():
    result = predict_single(SAMPLE_RECORD)
    expected_keys = {
        "conflict_probability",
        "delivery_delay_probability",
        "burnout_level",
        "morale_score",
        "productivity_score",
        "collaboration_score",
        "burnout_risk_level",
        "morale_level",
        "productivity_level",
        "collaboration_level",
        "conflict_risk_level",
        "delivery_delay_risk_level",
    }
    assert expected_keys <= result.keys()


def test_predict_single_scores_within_valid_ranges():
    result = predict_single(SAMPLE_RECORD)
    assert 0 <= result["burnout_level"] <= 100
    assert 0 <= result["morale_score"] <= 100
    assert 0 <= result["productivity_score"] <= 100
    assert 0 <= result["collaboration_score"] <= 100
    assert 0 <= result["conflict_probability"] <= 1
    assert 0 <= result["delivery_delay_probability"] <= 1


def test_predict_single_missing_field_raises_value_error():
    incomplete_record = {k: v for k, v in SAMPLE_RECORD.items() if k != "stress_index"}
    with pytest.raises(ValueError):
        predict_single(incomplete_record)


def test_predict_batch_returns_one_row_per_input():
    batch_df = pd.DataFrame([SAMPLE_RECORD, SAMPLE_RECORD])
    result = predict_batch(batch_df)
    assert len(result) == 2


def test_required_raw_fields_all_present_in_sample():
    assert set(REQUIRED_RAW_FIELDS) <= set(SAMPLE_RECORD.keys())
