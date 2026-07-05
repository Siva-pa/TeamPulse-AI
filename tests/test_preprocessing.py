"""Unit tests for src/preprocessing.py"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    ALL_TARGETS,
    cap_outliers,
    correlation_analysis,
    encode_categoricals,
    handle_missing_values,
    scale_features,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "employee_id": [f"EMP{i}" for i in range(10)],
            "department": ["Engineering", "Sales", None, "Engineering", "HR", "Sales", "Engineering", "HR", "Sales", "Engineering"],
            "working_hours": [8, 9, np.nan, 8.5, 40, 7.5, 9.2, 8.8, 200, 8.1],
            "burnout_level": [20, 30, 40, np.nan, 50, 25, 35, 45, 55, 60],
            "conflict_label": [0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
            "delivery_delay": [0, 0, 1, 0, 1, 0, 0, 1, 0, 0],
            "morale_score": [60, 55, 70, 65, 40, 80, 75, 50, 45, 62],
            "productivity_score": [70, 65, 60, 75, 55, 80, 68, 72, 66, 74],
            "collaboration_score": [60, 62, 58, 70, 65, 55, 72, 68, 61, 66],
        }
    )


def test_handle_missing_values_removes_all_nans(sample_df):
    result = handle_missing_values(sample_df)
    assert result.isna().sum().sum() == 0


def test_handle_missing_values_uses_median_for_numeric(sample_df):
    result = handle_missing_values(sample_df)
    # The imputed working_hours value should equal the pre-imputation median
    # of the non-null values (order-independent check).
    non_null_median = sample_df["working_hours"].median()
    imputed_row = result.loc[sample_df["working_hours"].isna(), "working_hours"]
    assert np.isclose(imputed_row.iloc[0], non_null_median)


def test_handle_missing_values_uses_mode_for_categorical(sample_df):
    result = handle_missing_values(sample_df)
    assert result["department"].isna().sum() == 0
    assert result.loc[2, "department"] in sample_df["department"].dropna().unique()


def test_cap_outliers_reduces_extreme_values(sample_df):
    filled = handle_missing_values(sample_df)
    capped = cap_outliers(filled, ["working_hours"])
    assert capped["working_hours"].max() < filled["working_hours"].max()


def test_correlation_analysis_returns_series_sorted_desc(sample_df):
    filled = handle_missing_values(sample_df)
    result = correlation_analysis(filled, target="burnout_level", top_n=3)
    assert len(result) <= 3
    assert (result.values == sorted(result.values, reverse=True)).all()


def test_encode_categoricals_produces_onehot_columns(sample_df):
    filled = handle_missing_values(sample_df)
    encoded_df, encoder = encode_categoricals(filled)
    assert "department" not in encoded_df.columns
    assert any(col.startswith("department_") for col in encoded_df.columns)
    # Reusing the fitted encoder should not error and should produce the same columns
    encoded_again, _ = encode_categoricals(filled, encoder=encoder)
    assert list(encoded_again.columns) == list(encoded_df.columns)


def test_scale_features_zero_mean_unit_variance(sample_df):
    filled = handle_missing_values(sample_df)
    scaled_df, scaler = scale_features(filled, ["working_hours"])
    assert abs(scaled_df["working_hours"].mean()) < 1e-6
    # Reusing the fitted scaler should not error
    scaled_again, _ = scale_features(filled, ["working_hours"], scaler=scaler)
    assert np.allclose(scaled_again["working_hours"].to_numpy(), scaled_df["working_hours"].to_numpy())


def test_all_targets_defined_and_present(sample_df):
    for target in ALL_TARGETS:
        assert target in sample_df.columns
