"""
data_generator.py
==================
Generates a realistic, internally-consistent synthetic enterprise
collaboration dataset for TeamPulse AI.

Rather than drawing every column independently at random, values are
built from latent per-employee factors (baseline stress propensity,
workload pressure, manager quality, team health) so that the resulting
correlations resemble a real organisation: e.g. high weekend work and
low manager feedback push burnout and conflict up together, while high
code review / collaboration activity pushes productivity and morale up.

Run directly to regenerate `data/synthetic_dataset.csv`:
    python -m src.data_generator
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from faker import Faker

from src.utils import RANDOM_SEED, RAW_DATA_PATH, get_logger, set_global_seed, timeit

logger = get_logger(__name__)

DEPARTMENTS = [
    "Engineering",
    "Product",
    "Design",
    "Data Science",
    "QA",
    "DevOps",
    "Sales",
    "Marketing",
    "Customer Support",
    "HR",
]

N_RECORDS_DEFAULT = 52_000


@timeit
def generate_dataset(n_records: int = N_RECORDS_DEFAULT, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """
    Build the synthetic TeamPulse dataset.

    Parameters
    ----------
    n_records : int
        Number of employee-record rows to generate (default 52,000).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Fully populated synthetic enterprise collaboration dataset.
    """
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    fake = Faker()
    Faker.seed(seed)

    logger.info("Generating %d synthetic employee records...", n_records)

    # ---------------------------------------------------------------
    # Latent per-employee factors (not directly exposed as columns)
    # These drive correlated downstream behaviour.
    # ---------------------------------------------------------------
    workload_pressure = rng.beta(2.2, 2.5, n_records)         # 0-1, higher = more overloaded
    manager_quality = rng.beta(2.8, 2.0, n_records)           # 0-1, higher = better manager
    team_health = rng.beta(2.5, 2.2, n_records)               # 0-1, higher = healthier team
    personal_resilience = rng.beta(2.5, 2.2, n_records)       # 0-1, higher = more resilient

    # ---------------------------------------------------------------
    # Categorical / identifier columns
    # ---------------------------------------------------------------
    employee_id = [f"EMP{100000 + i}" for i in range(n_records)]
    department = rng.choice(DEPARTMENTS, size=n_records, p=_department_weights())
    team_size = rng.integers(3, 16, n_records)

    # ---------------------------------------------------------------
    # Communication & activity metrics
    # ---------------------------------------------------------------
    daily_messages = np.clip(
        rng.normal(35 + workload_pressure * 25, 12, n_records), 0, 150
    ).round(0)

    positive_sentiment = np.clip(
        rng.normal(0.55 + team_health * 0.25 - workload_pressure * 0.15, 0.12, n_records),
        0.0,
        1.0,
    )
    negative_sentiment = np.clip(
        1.0 - positive_sentiment + rng.normal(0, 0.08, n_records), 0.0, 1.0
    )
    # renormalize so they don't both hit ceiling
    total_sent = positive_sentiment + negative_sentiment
    positive_sentiment = np.where(total_sent > 0, positive_sentiment / np.maximum(total_sent, 1e-6), 0.5)
    negative_sentiment = 1.0 - positive_sentiment

    meeting_hours = np.clip(
        rng.normal(4 + workload_pressure * 5, 2.2, n_records), 0, 30
    ).round(1)

    working_hours = np.clip(
        rng.normal(8.2 + workload_pressure * 3.2 - personal_resilience * 0.4, 1.3, n_records),
        5,
        16,
    ).round(1)

    weekend_work = np.clip(
        rng.poisson(workload_pressure * 2.2, n_records), 0, 8
    )

    response_time = np.clip(
        rng.normal(45 - manager_quality * 15 + workload_pressure * 20, 18, n_records), 2, 240
    ).round(0)  # minutes

    commit_frequency = np.clip(
        rng.normal(6 + team_health * 4 - workload_pressure * 2, 2.5, n_records), 0, 25
    ).round(0)

    jira_updates = np.clip(
        rng.normal(8 + team_health * 5 - workload_pressure * 2, 3.5, n_records), 0, 30
    ).round(0)

    code_reviews = np.clip(
        rng.normal(5 + team_health * 4 - workload_pressure * 1.5, 2.5, n_records), 0, 20
    ).round(0)

    reopened_tasks = np.clip(
        rng.poisson(1.2 + workload_pressure * 2.5 - team_health * 0.8, n_records), 0, 15
    )

    task_completion_rate = np.clip(
        rng.normal(
            0.82 + team_health * 0.1 - workload_pressure * 0.18 + personal_resilience * 0.05,
            0.09,
            n_records,
        ),
        0.2,
        1.0,
    )

    manager_feedback = np.clip(
        rng.normal(6.2 + manager_quality * 3.0, 1.4, n_records), 1, 10
    ).round(1)

    peer_feedback = np.clip(
        rng.normal(6.5 + team_health * 2.6, 1.3, n_records), 1, 10
    ).round(1)

    collaboration_score = np.clip(
        rng.normal(
            55 + team_health * 30 - workload_pressure * 10 + manager_quality * 8,
            10,
            n_records,
        ),
        0,
        100,
    ).round(1)

    communication_score = np.clip(
        rng.normal(
            55 + positive_sentiment * 25 + manager_quality * 10 - negative_sentiment * 15,
            9,
            n_records,
        ),
        0,
        100,
    ).round(1)

    # ---------------------------------------------------------------
    # Composite latent stress index (drives the labels below)
    # ---------------------------------------------------------------
    stress_index = np.clip(
        rng.normal(
            30
            + workload_pressure * 45
            + (weekend_work / 8.0) * 12
            - manager_quality * 18
            - personal_resilience * 15
            - team_health * 10
            + negative_sentiment * 15,
            10,
            n_records,
        ),
        0,
        100,
    ).round(1)

    # ---------------------------------------------------------------
    # Target labels (what the ANN will learn to predict)
    # ---------------------------------------------------------------
    burnout_level = np.clip(
        15
        + 45 * workload_pressure
        + 20 * (weekend_work / 8.0)
        + 15 * negative_sentiment
        - 20 * personal_resilience
        - 10 * team_health
        + rng.normal(0, 10, n_records),
        0,
        100,
    ).round(1)

    conflict_logit = (
        -2.4
        + 0.035 * stress_index
        + 0.03 * negative_sentiment * 100
        - 0.025 * manager_quality * 100
        - 0.015 * collaboration_score
        + 0.02 * reopened_tasks
    )
    conflict_prob = 1 / (1 + np.exp(-conflict_logit))
    conflict_label = (rng.uniform(0, 1, n_records) < conflict_prob).astype(int)

    productivity_score = np.clip(
        30
        + 15 * team_health
        + 10 * personal_resilience
        + 35 * task_completion_rate
        - 20 * workload_pressure
        - 2.0 * reopened_tasks
        + rng.normal(0, 9, n_records),
        0,
        100,
    ).round(1)

    delivery_delay_logit = (
        -2.2
        + 0.03 * stress_index
        - 0.02 * task_completion_rate * 100
        + 0.04 * reopened_tasks
        - 0.01 * commit_frequency
    )
    delivery_delay_prob = 1 / (1 + np.exp(-delivery_delay_logit))
    delivery_delay = (rng.uniform(0, 1, n_records) < delivery_delay_prob).astype(int)

    morale_score = np.clip(
        20
        + 25 * team_health
        + 20 * manager_quality
        + 20 * (peer_feedback / 10.0)
        - 20 * workload_pressure
        - 20 * negative_sentiment
        + rng.normal(0, 9, n_records),
        0,
        100,
    ).round(1)

    df = pd.DataFrame(
        {
            "employee_id": employee_id,
            "department": department,
            "team_size": team_size,
            "daily_messages": daily_messages,
            "positive_sentiment": positive_sentiment.round(3),
            "negative_sentiment": negative_sentiment.round(3),
            "meeting_hours": meeting_hours,
            "working_hours": working_hours,
            "weekend_work": weekend_work,
            "response_time": response_time,
            "commit_frequency": commit_frequency,
            "jira_updates": jira_updates,
            "code_reviews": code_reviews,
            "reopened_tasks": reopened_tasks,
            "task_completion_rate": task_completion_rate.round(3),
            "stress_index": stress_index,
            "collaboration_score": collaboration_score,
            "communication_score": communication_score,
            "manager_feedback": manager_feedback,
            "peer_feedback": peer_feedback,
            "burnout_level": burnout_level,
            "conflict_label": conflict_label,
            "delivery_delay": delivery_delay,
            "morale_score": morale_score,
            "productivity_score": productivity_score,
        }
    )

    # Inject a small, realistic proportion of missing values & outliers
    # so the preprocessing pipeline has real work to do.
    df = _inject_missing_values(df, rng, frac=0.015)
    df = _inject_outliers(df, rng, frac=0.005)

    logger.info("Dataset generated: %d rows x %d columns", *df.shape)
    return df


def _department_weights() -> np.ndarray:
    """Realistic (non-uniform) department size distribution."""
    weights = np.array([0.22, 0.11, 0.09, 0.10, 0.10, 0.08, 0.12, 0.08, 0.07, 0.03])
    return weights / weights.sum()


def _inject_missing_values(df: pd.DataFrame, rng: np.random.Generator, frac: float) -> pd.DataFrame:
    """Randomly null out a small fraction of numeric cells (missing-at-random)."""
    df = df.copy()
    numeric_cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in ("conflict_label", "delivery_delay")
    ]
    n_rows = len(df)
    for col in numeric_cols:
        mask = rng.random(n_rows) < frac
        df.loc[mask, col] = np.nan
    return df


def _inject_outliers(df: pd.DataFrame, rng: np.random.Generator, frac: float) -> pd.DataFrame:
    """Inject a small number of extreme (but plausible) outlier values."""
    df = df.copy()
    n_rows = len(df)
    outlier_targets = {
        "working_hours": (16, 20),
        "meeting_hours": (25, 35),
        "response_time": (200, 400),
        "reopened_tasks": (12, 25),
    }
    for col, (low, high) in outlier_targets.items():
        mask = rng.random(n_rows) < frac
        df.loc[mask, col] = rng.uniform(low, high, mask.sum())
    return df


@timeit
def save_dataset(df: pd.DataFrame, path=RAW_DATA_PATH) -> None:
    """Persist the generated dataset to CSV."""
    df.to_csv(path, index=False)
    logger.info("Saved synthetic dataset -> %s (%.2f MB)", path, path.stat().st_size / 1e6)


if __name__ == "__main__":
    dataset = generate_dataset()
    save_dataset(dataset)
    print(dataset.head())
    print(f"\nShape: {dataset.shape}")
    print(f"\nMissing values per column:\n{dataset.isna().sum()}")
