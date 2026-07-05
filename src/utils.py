"""
utils.py
=========
Shared utilities for the TeamPulse AI project: centralized logging,
path configuration, reproducibility helpers, and generic I/O helpers
(joblib persistence, JSON persistence, timing decorator).

All other modules in `src/` import from here so that logging format,
random seeds, and directory paths stay consistent across the project.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import time
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np

# --------------------------------------------------------------------------
# Project paths
# --------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
DATABASE_DIR: Path = PROJECT_ROOT / "database"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"

for _dir in (DATA_DIR, MODELS_DIR, DATABASE_DIR, REPORTS_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

RAW_DATA_PATH: Path = DATA_DIR / "synthetic_dataset.csv"
PROCESSED_DATA_PATH: Path = DATA_DIR / "processed_dataset.csv"
MODEL_PATH: Path = MODELS_DIR / "ann_model.keras"
SCALER_PATH: Path = MODELS_DIR / "scaler.pkl"
ENCODER_PATH: Path = MODELS_DIR / "encoder.pkl"
FEATURE_LIST_PATH: Path = MODELS_DIR / "feature_columns.json"
DATABASE_PATH: Path = DATABASE_DIR / "teampulse.db"

RANDOM_SEED: int = 42


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------
def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Create (or retrieve) a configured logger with a consistent format.

    Parameters
    ----------
    name : str
        Name of the logger, typically ``__name__`` of the calling module.
    level : int
        Logging level, defaults to ``logging.INFO``.

    Returns
    -------
    logging.Logger
        A logger instance writing to stdout with a timestamped format.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger


logger = get_logger("teampulse.utils")


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy (and TensorFlow if importable) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf  # local import: TF is optional at import time

        tf.random.set_seed(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------
# Timing decorator
# --------------------------------------------------------------------------
def timeit(func: Callable) -> Callable:
    """Decorator that logs the execution time of the wrapped function."""

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("%s completed in %.2fs", func.__name__, elapsed)
        return result

    return wrapper


# --------------------------------------------------------------------------
# Persistence helpers
# --------------------------------------------------------------------------
def save_joblib(obj: Any, path: Path) -> None:
    """Persist an arbitrary Python object with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved artifact -> %s", path)


def load_joblib(path: Path) -> Any:
    """Load a joblib-persisted object, raising a clear error if missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Artifact not found at {path}. Run the training pipeline first."
        )
    return joblib.load(path)


def save_json(obj: Any, path: Path) -> None:
    """Persist a JSON-serializable object to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    logger.info("Saved JSON -> %s", path)


def load_json(path: Path) -> Any:
    """Load a JSON file from disk, raising a clear error if missing."""
    if not path.exists():
        raise FileNotFoundError(f"JSON artifact not found at {path}.")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------
# Risk-level bucketing (shared across recommendation engine / dashboard)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RiskThresholds:
    """Threshold cut points (0-100 scale) used to bucket continuous scores."""

    low_max: float = 40.0
    medium_max: float = 70.0


DEFAULT_THRESHOLDS = RiskThresholds()


def score_to_level(score: float, thresholds: RiskThresholds = DEFAULT_THRESHOLDS) -> str:
    """
    Convert a 0-100 risk/health score into a categorical level.

    Parameters
    ----------
    score : float
        A value between 0 and 100.
    thresholds : RiskThresholds
        Cut points that separate Low / Medium / High.

    Returns
    -------
    str
        One of ``"Low"``, ``"Medium"``, ``"High"``.
    """
    if score < thresholds.low_max:
        return "Low"
    if score < thresholds.medium_max:
        return "Medium"
    return "High"


def clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    """Clamp a numeric value to the ``[low, high]`` range."""
    return max(low, min(high, value))
