"""
database.py
============
SQLite persistence layer for TeamPulse AI, built on SQLAlchemy's ORM.
Stores every prediction made through the dashboard/API, model training
run metadata, and generated report records so the dashboard can show
prediction history and audit trails.
"""

from __future__ import annotations

import datetime as dt
from typing import List, Optional

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from src.utils import DATABASE_PATH, get_logger

logger = get_logger(__name__)

ENGINE = create_engine(f"sqlite:///{DATABASE_PATH}", echo=False, future=True)
SessionLocal = sessionmaker(bind=ENGINE, autoflush=False, autocommit=False, future=True)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    """One stored prediction event (single employee or batch row)."""

    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)
    employee_id: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    department: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    burnout_level: Mapped[float] = mapped_column(Float)
    conflict_probability: Mapped[float] = mapped_column(Float)
    delivery_delay_probability: Mapped[float] = mapped_column(Float)
    morale_score: Mapped[float] = mapped_column(Float)
    productivity_score: Mapped[float] = mapped_column(Float)
    collaboration_score: Mapped[float] = mapped_column(Float)
    recommendations: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    raw_input: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)


class ModelMetadata(Base):
    """Metadata for a single trained model version / training run."""

    __tablename__ = "model_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)
    model_version: Mapped[str] = mapped_column(String(50))
    epochs_trained: Mapped[int] = mapped_column(Integer)
    final_val_loss: Mapped[float] = mapped_column(Float)
    metrics: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)


class ReportRecord(Base):
    """A generated PDF (or other) report, tracked for the Reports page."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[dt.datetime] = mapped_column(DateTime, default=dt.datetime.utcnow)
    report_type: Mapped[str] = mapped_column(String(50))
    file_path: Mapped[str] = mapped_column(String(500))
    employee_id: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)


def init_db() -> None:
    """Create all tables if they do not already exist."""
    Base.metadata.create_all(ENGINE)
    logger.info("Database initialized at %s", DATABASE_PATH)


def get_session() -> Session:
    """Return a new SQLAlchemy session."""
    return SessionLocal()


# --------------------------------------------------------------------------
# CRUD helpers
# --------------------------------------------------------------------------
def save_prediction(
    prediction: dict,
    raw_input: Optional[dict] = None,
    recommendations: Optional[List[dict]] = None,
    employee_id: Optional[str] = None,
    department: Optional[str] = None,
) -> int:
    """Persist a single prediction event. Returns the new row's id."""
    with get_session() as session:
        record = PredictionRecord(
            employee_id=employee_id,
            department=department,
            burnout_level=prediction.get("burnout_level", 0.0),
            conflict_probability=prediction.get("conflict_probability", 0.0),
            delivery_delay_probability=prediction.get("delivery_delay_probability", 0.0),
            morale_score=prediction.get("morale_score", 0.0),
            productivity_score=prediction.get("productivity_score", 0.0),
            collaboration_score=prediction.get("collaboration_score", 0.0),
            recommendations=recommendations,
            raw_input=raw_input,
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        logger.info("Saved prediction record id=%d", record.id)
        return record.id


def get_prediction_history(limit: int = 100) -> List[dict]:
    """Return the most recent ``limit`` prediction records as dicts."""
    with get_session() as session:
        stmt = select(PredictionRecord).order_by(PredictionRecord.timestamp.desc()).limit(limit)
        rows = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat(),
                "employee_id": r.employee_id,
                "department": r.department,
                "burnout_level": r.burnout_level,
                "conflict_probability": r.conflict_probability,
                "delivery_delay_probability": r.delivery_delay_probability,
                "morale_score": r.morale_score,
                "productivity_score": r.productivity_score,
                "collaboration_score": r.collaboration_score,
                "recommendations": r.recommendations,
            }
            for r in rows
        ]


def save_model_metadata(
    model_version: str, epochs_trained: int, final_val_loss: float, metrics: Optional[dict] = None, notes: str = ""
) -> int:
    """Persist metadata for a completed training run. Returns the new row's id."""
    with get_session() as session:
        record = ModelMetadata(
            model_version=model_version,
            epochs_trained=epochs_trained,
            final_val_loss=final_val_loss,
            metrics=metrics,
            notes=notes,
        )
        session.add(record)
        session.commit()
        session.refresh(record)
        logger.info("Saved model metadata id=%d (version=%s)", record.id, model_version)
        return record.id


def get_model_history(limit: int = 20) -> List[dict]:
    """Return recent training-run metadata records."""
    with get_session() as session:
        stmt = select(ModelMetadata).order_by(ModelMetadata.timestamp.desc()).limit(limit)
        rows = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat(),
                "model_version": r.model_version,
                "epochs_trained": r.epochs_trained,
                "final_val_loss": r.final_val_loss,
                "metrics": r.metrics,
                "notes": r.notes,
            }
            for r in rows
        ]


def save_report_record(report_type: str, file_path: str, employee_id: Optional[str] = None) -> int:
    """Persist a record of a generated report file. Returns the new row's id."""
    with get_session() as session:
        record = ReportRecord(report_type=report_type, file_path=file_path, employee_id=employee_id)
        session.add(record)
        session.commit()
        session.refresh(record)
        return record.id


def get_report_history(limit: int = 50) -> List[dict]:
    """Return recent generated-report records."""
    with get_session() as session:
        stmt = select(ReportRecord).order_by(ReportRecord.timestamp.desc()).limit(limit)
        rows = session.execute(stmt).scalars().all()
        return [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat(),
                "report_type": r.report_type,
                "file_path": r.file_path,
                "employee_id": r.employee_id,
            }
            for r in rows
        ]


if __name__ == "__main__":
    init_db()
    print(f"Database ready at {DATABASE_PATH}")
