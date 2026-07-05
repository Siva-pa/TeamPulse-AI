"""Unit tests for src/database.py, using a temporary SQLite file."""

from __future__ import annotations

import importlib
import sys

import pytest


@pytest.fixture
def db_module(tmp_path, monkeypatch):
    """Reload src.database against a temporary, isolated SQLite file."""
    tmp_db_path = tmp_path / "test_teampulse.db"
    monkeypatch.setattr("src.utils.DATABASE_PATH", tmp_db_path)

    for mod_name in ["src.database"]:
        sys.modules.pop(mod_name, None)
    import src.database as database_module

    importlib.reload(database_module)
    database_module.ENGINE = database_module.create_engine(f"sqlite:///{tmp_db_path}", echo=False, future=True)
    database_module.SessionLocal = database_module.sessionmaker(
        bind=database_module.ENGINE, autoflush=False, autocommit=False, future=True
    )
    database_module.init_db()
    return database_module


def test_init_db_creates_file(db_module, tmp_path):
    assert (tmp_path / "test_teampulse.db").exists()


def test_save_and_retrieve_prediction(db_module):
    prediction = {
        "burnout_level": 55.0,
        "conflict_probability": 0.4,
        "delivery_delay_probability": 0.2,
        "morale_score": 60.0,
        "productivity_score": 65.0,
        "collaboration_score": 70.0,
    }
    record_id = db_module.save_prediction(prediction, raw_input={"a": 1}, employee_id="EMP1", department="Engineering")
    assert record_id > 0

    history = db_module.get_prediction_history(limit=10)
    assert len(history) == 1
    assert history[0]["employee_id"] == "EMP1"
    assert history[0]["burnout_level"] == 55.0


def test_save_and_retrieve_model_metadata(db_module):
    record_id = db_module.save_model_metadata("ann_v1", epochs_trained=20, final_val_loss=0.55, metrics={"loss": 0.55})
    assert record_id > 0
    history = db_module.get_model_history()
    assert len(history) == 1
    assert history[0]["model_version"] == "ann_v1"


def test_save_and_retrieve_report_record(db_module, tmp_path):
    fake_report_path = tmp_path / "report.pdf"
    fake_report_path.write_text("fake pdf content")
    record_id = db_module.save_report_record("prediction_pdf", str(fake_report_path), employee_id="EMP1")
    assert record_id > 0
    reports = db_module.get_report_history()
    assert len(reports) == 1
    assert reports[0]["report_type"] == "prediction_pdf"


def test_prediction_history_respects_limit(db_module):
    prediction = {
        "burnout_level": 10.0,
        "conflict_probability": 0.1,
        "delivery_delay_probability": 0.1,
        "morale_score": 90.0,
        "productivity_score": 90.0,
        "collaboration_score": 90.0,
    }
    for i in range(5):
        db_module.save_prediction(prediction, employee_id=f"EMP{i}")
    history = db_module.get_prediction_history(limit=3)
    assert len(history) == 3
