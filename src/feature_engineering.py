"""
feature_engineering.py
=======================
Derives higher-order, business-meaningful features from the raw
TeamPulse dataset. These engineered features give the ANN stronger,
more directly-informative signals than the raw columns alone and are
also the features surfaced to end users in the dashboard and SHAP
explanations.

All functions are pure (take a DataFrame, return a new DataFrame) so
they can be unit tested and safely re-run at inference time on a
single-row DataFrame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import get_logger, timeit

logger = get_logger(__name__)

ENGINEERED_FEATURES = [
    "communication_efficiency",
    "burnout_index",
    "team_collaboration_ratio",
    "task_pressure",
    "manager_influence_score",
    "weekend_stress_score",
    "productivity_trend",
    "conflict_risk_score",
]


@timeit
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add the full set of engineered features to a copy of ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataset containing at minimum the raw TeamPulse columns
        (already imputed — engineered features assume no NaNs remain in
        the inputs they depend on).

    Returns
    -------
    pd.DataFrame
        A new DataFrame with the original columns plus every column in
        :data:`ENGINEERED_FEATURES`.
    """
    out = df.copy()

    # ------------------------------------------------------------
    # Communication Efficiency:
    # how much useful signal (positive sentiment, fast response)
    # per unit of communication volume (messages + meetings).
    # ------------------------------------------------------------
    comm_volume = out["daily_messages"].clip(lower=1) + out["meeting_hours"] * 10
    out["communication_efficiency"] = (
        (out["positive_sentiment"] * 100 - out["response_time"] / 5) / np.log1p(comm_volume)
    ).clip(-50, 50)

    # ------------------------------------------------------------
    # Burnout Index:
    # combines overwork (hours + weekend work), stress, and low
    # recovery/resilience signal (proxied by task completion drop).
    # ------------------------------------------------------------
    out["burnout_index"] = (
        0.4 * out["stress_index"]
        + 0.25 * (out["working_hours"] - 8).clip(lower=0) * 8
        + 0.20 * out["weekend_work"] * 6
        + 0.15 * (1 - out["task_completion_rate"]) * 100
    ).clip(0, 100)

    # ------------------------------------------------------------
    # Team Collaboration Ratio:
    # code reviews + jira updates relative to raw commit activity —
    # a proxy for "working together" vs. "working alone".
    # ------------------------------------------------------------
    out["team_collaboration_ratio"] = (
        (out["code_reviews"] + out["jira_updates"])
        / (out["commit_frequency"].clip(lower=1) + 1)
    ).clip(0, 10)

    # ------------------------------------------------------------
    # Task Pressure:
    # reopened work and low completion rate relative to team size.
    # ------------------------------------------------------------
    out["task_pressure"] = (
        (out["reopened_tasks"] * 5 + (1 - out["task_completion_rate"]) * 100)
        / np.log1p(out["team_size"])
    ).clip(0, 150)

    # ------------------------------------------------------------
    # Manager Influence Score:
    # blend of manager feedback and its dampening effect on stress.
    # ------------------------------------------------------------
    out["manager_influence_score"] = (
        out["manager_feedback"] * 10 - out["stress_index"] * 0.2
    ).clip(0, 100)

    # ------------------------------------------------------------
    # Weekend Stress Score:
    # weekend work weighted by how it compounds with overall stress.
    # ------------------------------------------------------------
    out["weekend_stress_score"] = (
        out["weekend_work"] * (1 + out["stress_index"] / 100) * 8
    ).clip(0, 100)

    # ------------------------------------------------------------
    # Productivity Trend:
    # completion rate and commit/review activity vs. task pressure.
    # Positive = trending up, negative = trending down.
    # ------------------------------------------------------------
    out["productivity_trend"] = (
        out["task_completion_rate"] * 60
        + out["commit_frequency"] * 1.2
        - out["task_pressure"] * 0.3
    ).clip(-50, 100)

    # ------------------------------------------------------------
    # Conflict Risk Score:
    # negative sentiment, low team-collaboration activity, low manager
    # quality signal. Deliberately built only from raw *input* fields
    # (never from collaboration_score, which is a prediction target)
    # so this feature is available identically at training and
    # inference time.
    # ------------------------------------------------------------
    out["conflict_risk_score"] = (
        out["negative_sentiment"] * 60
        + (10 - out["team_collaboration_ratio"]).clip(lower=0) * 2.5
        + (100 - out["manager_influence_score"]) * 0.15
    ).clip(0, 100)

    logger.info("Engineered %d new features.", len(ENGINEERED_FEATURES))
    return out


def engineer_single_record(record: dict) -> dict:
    """
    Convenience wrapper to engineer features for a single employee
    record supplied as a dict (used by the live prediction / API path).

    Parameters
    ----------
    record : dict
        Raw feature values for one employee.

    Returns
    -------
    dict
        The original record merged with its engineered features.
    """
    df = pd.DataFrame([record])
    engineered = engineer_features(df)
    return engineered.iloc[0].to_dict()
