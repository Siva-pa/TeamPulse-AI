"""
pdf_report.py
=============
Generates polished PDF reports for a single employee's TeamPulse AI
prediction: summary scores, a risk-radar chart, the recommendation
list, and (optionally) an embedded SHAP explanation image. Built with
ReportLab's Platypus layout engine.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.recommendation_engine import Recommendation, generate_recommendations
from src.utils import REPORTS_DIR, get_logger, score_to_level

logger = get_logger(__name__)

RISK_COLORS = {"Low": colors.HexColor("#2E7D32"), "Medium": colors.HexColor("#F9A825"), "High": colors.HexColor("#C62828")}


def _make_radar_chart(prediction: dict, out_path: Path) -> Path:
    """Render a radar/spider chart summarizing the six TeamPulse scores."""
    labels = ["Burnout", "Conflict Risk", "Delay Risk", "Morale", "Productivity", "Collaboration"]
    values = [
        prediction.get("burnout_level", 0),
        prediction.get("conflict_probability", 0) * 100,
        prediction.get("delivery_delay_probability", 0) * 100,
        prediction.get("morale_score", 0),
        prediction.get("productivity_score", 0),
        prediction.get("collaboration_score", 0),
    ]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values += values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5, 5), subplot_kw=dict(polar=True))
    ax.plot(angles, values, color="#1f6fb2", linewidth=2)
    ax.fill(angles, values, color="#1f6fb2", alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_title("TeamPulse Risk & Health Radar", y=1.1, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _score_table(prediction: dict) -> Table:
    """Build the summary scores table with color-coded risk levels."""
    rows = [
        ["Metric", "Score", "Level"],
        ["Burnout Level", f"{prediction.get('burnout_level', 0):.1f} / 100", score_to_level(prediction.get("burnout_level", 0))],
        [
            "Conflict Probability",
            f"{prediction.get('conflict_probability', 0) * 100:.1f}%",
            score_to_level(prediction.get("conflict_probability", 0) * 100),
        ],
        [
            "Delivery Delay Probability",
            f"{prediction.get('delivery_delay_probability', 0) * 100:.1f}%",
            score_to_level(prediction.get("delivery_delay_probability", 0) * 100),
        ],
        ["Morale Score", f"{prediction.get('morale_score', 0):.1f} / 100", score_to_level(prediction.get("morale_score", 0))],
        ["Productivity Score", f"{prediction.get('productivity_score', 0):.1f} / 100", score_to_level(prediction.get("productivity_score", 0))],
        ["Collaboration Score", f"{prediction.get('collaboration_score', 0):.1f} / 100", score_to_level(prediction.get("collaboration_score", 0))],
    ]
    table = Table(rows, colWidths=[2.6 * inch, 1.8 * inch, 1.4 * inch])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f6fb2")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
    ]
    for i, row in enumerate(rows[1:], start=1):
        level = row[2]
        style.append(("TEXTCOLOR", (2, i), (2, i), RISK_COLORS.get(level, colors.black)))
        style.append(("FONTNAME", (2, i), (2, i), "Helvetica-Bold"))
    table.setStyle(TableStyle(style))
    return table


def _recommendations_table(recommendations: List[Recommendation]) -> Table:
    """Build the recommendations table sorted by priority."""
    rows = [["Priority", "Category", "Recommendation"]]
    for rec in recommendations:
        rows.append([rec.priority, rec.category, rec.message])
    table = Table(rows, colWidths=[0.9 * inch, 1.2 * inch, 4.0 * inch])
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f6fb2")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
    ]
    priority_colors = {"Critical": colors.HexColor("#C62828"), "High": colors.HexColor("#EF6C00"), "Medium": colors.HexColor("#F9A825"), "Low": colors.HexColor("#2E7D32")}
    for i, rec in enumerate(recommendations, start=1):
        style.append(("TEXTCOLOR", (0, i), (0, i), priority_colors.get(rec.priority, colors.black)))
        style.append(("FONTNAME", (0, i), (0, i), "Helvetica-Bold"))
    table.setStyle(TableStyle(style))
    return table


def generate_pdf_report(
    prediction: dict,
    employee_id: Optional[str] = "N/A",
    department: Optional[str] = "N/A",
    shap_image_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> Path:
    """
    Generate a complete PDF report for one employee's prediction.

    Parameters
    ----------
    prediction : dict
        Output of ``predict.predict_single``.
    employee_id, department : str
        Identifying info shown in the report header.
    shap_image_path : Path, optional
        Path to a SHAP explanation image to embed, if available.
    output_path : Path, optional
        Destination path; defaults to ``reports/report_<employee_id>_<timestamp>.pdf``.

    Returns
    -------
    Path
        Path to the generated PDF file.
    """
    timestamp = dt.datetime.now()
    if output_path is None:
        import re
        raw_id = employee_id or "employee"
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", raw_id)
        output_path = REPORTS_DIR / f"report_{safe_id}_{timestamp.strftime('%Y%m%d_%H%M%S')}.pdf"

    recommendations = generate_recommendations(prediction).sorted_by_priority()

    radar_path = REPORTS_DIR / f"_radar_tmp_{timestamp.strftime('%Y%m%d_%H%M%S')}.png"
    _make_radar_chart(prediction, radar_path)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Title"], textColor=colors.HexColor("#1f6fb2"))
    heading_style = ParagraphStyle("HeadingStyle", parent=styles["Heading2"], textColor=colors.HexColor("#1f6fb2"), spaceBefore=14)
    normal_style = styles["Normal"]

    doc = SimpleDocTemplate(str(output_path), pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    story = []

    story.append(Paragraph("TeamPulse AI — Prediction Report", title_style))
    story.append(Paragraph(f"Generated: {timestamp.strftime('%Y-%m-%d %H:%M:%S')}", normal_style))
    story.append(Paragraph(f"Employee ID: {employee_id}  |  Department: {department}", normal_style))
    story.append(Spacer(1, 0.25 * inch))

    story.append(Paragraph("Prediction Summary", heading_style))
    story.append(_score_table(prediction))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Image(str(radar_path), width=4.2 * inch, height=4.2 * inch))
    story.append(Spacer(1, 0.2 * inch))

    story.append(Paragraph("Personalized Recommendations", heading_style))
    story.append(_recommendations_table(recommendations))
    story.append(Spacer(1, 0.2 * inch))

    if shap_image_path is not None and Path(shap_image_path).exists():
        story.append(Paragraph("AI Explainability (SHAP)", heading_style))
        story.append(Image(str(shap_image_path), width=5.5 * inch, height=4.0 * inch))
        story.append(Spacer(1, 0.15 * inch))

    story.append(Paragraph(
        "This report was generated automatically by TeamPulse AI. Scores are model-derived estimates "
        "intended to support, not replace, human judgement in people-management decisions.",
        ParagraphStyle("Footer", parent=normal_style, fontSize=8, textColor=colors.grey),
    ))

    doc.build(story)
    radar_path.unlink(missing_ok=True)

    logger.info("PDF report generated -> %s", output_path)
    return output_path


if __name__ == "__main__":
    sample_prediction = {
        "burnout_level": 78.0,
        "conflict_probability": 0.62,
        "delivery_delay_probability": 0.35,
        "morale_score": 38.0,
        "productivity_score": 45.0,
        "collaboration_score": 55.0,
    }
    path = generate_pdf_report(sample_prediction, employee_id="EMP100042", department="Engineering")
    print(f"Report generated at: {path}")
