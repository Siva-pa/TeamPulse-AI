"""
preprocessing.py
=================
Data cleaning and preparation pipeline for TeamPulse AI:
missing-value imputation, outlier capping (IQR winsorization),
one-hot encoding of categoricals, feature scaling, correlation
analysis, and the final train/test split used by ``train.py``.

The fitted ``StandardScaler`` and the one-hot encoder's column layout
are persisted to disk so the exact same transformation can be replayed
at inference time by ``predict.py`` / ``api.py``.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import ENGINEERED_FEATURES, engineer_features
from src.utils import (
    ENCODER_PATH,
    FEATURE_LIST_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
    SCALER_PATH,
    get_logger,
    save_joblib,
    save_json,
    timeit,
)

logger = get_logger(__name__)

ID_COLUMNS = ["employee_id"]
CATEGORICAL_COLUMNS = ["department"]
BINARY_TARGETS = ["conflict_label", "delivery_delay"]
REGRESSION_TARGETS = ["burnout_level", "morale_score", "productivity_score", "collaboration_score"]
ALL_TARGETS = BINARY_TARGETS + REGRESSION_TARGETS

NUMERIC_RAW_COLUMNS = [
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
# Note: collaboration_score is treated as both a raw input signal and a
# prediction target elsewhere in the pipeline is avoided; here it is a
# target only, so it is intentionally excluded from NUMERIC_RAW_COLUMNS.


@timeit
def load_raw_dataset(path=RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw synthetic dataset from CSV."""
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Run `python -m src.data_generator` first."
        )
    df = pd.read_csv(path)
    logger.info("Loaded raw dataset: %d rows x %d columns", *df.shape)
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing values: median for numeric columns, mode for
    categorical columns. Target columns are imputed the same way so
    that no rows need to be dropped purely due to a missing label.
    """
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=["object"]).columns.difference(ID_COLUMNS)

    for col in numeric_cols:
        if df[col].isna().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)

    for col in categorical_cols:
        if df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode_val.iloc[0] if not mode_val.empty else "Unknown")

    logger.info("Missing values handled. Remaining NaNs: %d", int(df.isna().sum().sum()))
    return df


def cap_outliers(df: pd.DataFrame, columns: list[str], iqr_multiplier: float = 1.5) -> pd.DataFrame:
    """
    Winsorize outliers in the given numeric columns using the IQR rule:
    values are clipped to [Q1 - k*IQR, Q3 + k*IQR].
    """
    df = df.copy()
    for col in columns:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        n_outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        if n_outliers:
            df[col] = df[col].clip(lower=lower, upper=upper)
            logger.info("Capped %d outliers in '%s' to [%.2f, %.2f]", n_outliers, col, lower, upper)
    return df


def correlation_analysis(df: pd.DataFrame, target: str = "burnout_level", top_n: int = 10) -> pd.Series:
    """
    Return the ``top_n`` numeric features most correlated (absolute
    Pearson correlation) with a given target column. Used both for
    reporting/EDA and as a lightweight feature-selection sanity check.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    if target not in numeric_df.columns:
        raise ValueError(f"Target '{target}' not found in numeric columns.")
    correlations = numeric_df.corr()[target].drop(labels=[target]).abs().sort_values(ascending=False)
    return correlations.head(top_n)


@timeit
def encode_categoricals(
    df: pd.DataFrame, encoder: OneHotEncoder | None = None
) -> Tuple[pd.DataFrame, OneHotEncoder]:
    """
    One-hot encode the categorical columns. If ``encoder`` is provided
    (inference-time path), it is reused (not refit) to guarantee the
    exact same output columns as training time.
    """
    df = df.copy()
    if encoder is None:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        encoded = encoder.fit_transform(df[CATEGORICAL_COLUMNS])
    else:
        encoded = encoder.transform(df[CATEGORICAL_COLUMNS])

    encoded_cols = encoder.get_feature_names_out(CATEGORICAL_COLUMNS)
    encoded_df = pd.DataFrame(encoded, columns=encoded_cols, index=df.index)

    df = df.drop(columns=CATEGORICAL_COLUMNS)
    df = pd.concat([df, encoded_df], axis=1)
    return df, encoder


@timeit
def scale_features(
    df: pd.DataFrame, feature_columns: list[str], scaler: StandardScaler | None = None
) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Standardize the given feature columns (zero mean, unit variance).
    If ``scaler`` is provided, it is reused (inference-time path)
    rather than refit.
    """
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
        df[feature_columns] = scaler.fit_transform(df[feature_columns])
    else:
        df[feature_columns] = scaler.transform(df[feature_columns])
    return df, scaler


@timeit
def build_feature_target_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Split the fully processed DataFrame into (X, y, feature_column_names).
    """
    feature_columns = [c for c in df.columns if c not in ALL_TARGETS + ID_COLUMNS]
    X = df[feature_columns].copy()
    y = df[ALL_TARGETS].copy()
    return X, y, feature_columns


@timeit
def run_preprocessing_pipeline(
    save_artifacts: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Full end-to-end preprocessing pipeline: load -> clean -> engineer
    features -> encode -> scale -> split. Persists the processed CSV,
    fitted scaler, and fitted encoder to disk for reuse at inference
    time, and returns the train/test split ready for model training.

    Returns
    -------
    X_train, X_test, y_train, y_test, feature_columns
    """
    df = load_raw_dataset()
    df = handle_missing_values(df)

    outlier_cols = ["working_hours", "meeting_hours", "response_time", "reopened_tasks"]
    df = cap_outliers(df, outlier_cols)

    df = engineer_features(df)

    df, encoder = encode_categoricals(df)

    feature_columns_to_scale = [
        c
        for c in df.columns
        if c not in ALL_TARGETS + ID_COLUMNS
    ]
    df, scaler = scale_features(df, feature_columns_to_scale)

    X, y, feature_columns = build_feature_target_split(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED
    )

    if save_artifacts:
        processed_full = pd.concat([X, y], axis=1)
        processed_full.insert(0, "employee_id", df.index.map(lambda i: f"EMP{100000+i}"))
        processed_full.to_csv(PROCESSED_DATA_PATH, index=False)
        save_joblib(scaler, SCALER_PATH)
        save_joblib(encoder, ENCODER_PATH)
        save_json(feature_columns, FEATURE_LIST_PATH)
        logger.info("Saved processed dataset -> %s", PROCESSED_DATA_PATH)

    logger.info(
        "Preprocessing complete. Train: %s, Test: %s, Features: %d",
        X_train.shape,
        X_test.shape,
        len(feature_columns),
    )
    return X_train, X_test, y_train, y_test, feature_columns


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, feature_columns = run_preprocessing_pipeline()
    print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    print(f"Features ({len(feature_columns)}): {feature_columns}")
    print("\nTop correlations with burnout_level (pre-scaling not shown here, see notebooks/EDA.ipynb)")
