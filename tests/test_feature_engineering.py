"""Unit tests for src/feature_engineering.py"""

from __future__ import annotations

import pandas as pd
import pytest

from src.feature_engineering import ENGINEERED_FEATURES, engineer_features, engineer_single_record


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "daily_messages": [40, 60],
            "positive_sentiment": [0.6, 0.3],
            "negative_sentiment": [0.2, 0.6],
            "meeting_hours": [5, 10],
            "working_hours": [8, 12],
            "weekend_work": [0, 4],
            "response_time": [30, 90],
            "commit_frequency": [8, 2],
            "jira_updates": [10, 3],
            "code_reviews": [6, 1],
            "reopened_tasks": [1, 6],
            "task_completion_rate": [0.9, 0.5],
            "stress_index": [25, 80],
            "manager_feedback": [8.0, 4.0],
            "team_size": [6, 10],
        }
    )


def test_engineer_features_adds_all_expected_columns(sample_df):
    result = engineer_features(sample_df)
    for feature in ENGINEERED_FEATURES:
        assert feature in result.columns


def test_engineer_features_preserves_row_count(sample_df):
    result = engineer_features(sample_df)
    assert len(result) == len(sample_df)


def test_burnout_index_higher_for_overworked_row(sample_df):
    result = engineer_features(sample_df)
    # Row 1 has higher stress, more weekend work, and lower task completion than row 0.
    assert result.loc[1, "burnout_index"] > result.loc[0, "burnout_index"]


def test_conflict_risk_score_does_not_reference_collaboration_score(sample_df):
    # Regression test: conflict_risk_score must never depend on the
    # collaboration_score *target* column, since that column is not
    # available as raw input at inference time.
    assert "collaboration_score" not in sample_df.columns
    result = engineer_features(sample_df)
    assert "conflict_risk_score" in result.columns
    assert not result["conflict_risk_score"].isna().any()


def test_engineer_single_record_returns_dict(sample_df):
    record = sample_df.iloc[0].to_dict()
    result = engineer_single_record(record)
    assert isinstance(result, dict)
    for feature in ENGINEERED_FEATURES:
        assert feature in result


def test_engineered_values_are_bounded(sample_df):
    result = engineer_features(sample_df)
    assert result["burnout_index"].between(0, 100).all()
    assert result["conflict_risk_score"].between(0, 100).all()
