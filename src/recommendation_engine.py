"""
recommendation_engine.py
=========================
Generates dynamic, personalized recommendations from a set of
TeamPulse AI predictions. Recommendations are rule-based (not
hard-coded per employee) so they scale to any input and combine
cleanly across multiple simultaneous risk factors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from src.utils import score_to_level


@dataclass
class Recommendation:
    """A single actionable recommendation with a priority level."""

    category: str
    priority: str  # "Critical" | "High" | "Medium" | "Low"
    message: str


@dataclass
class RecommendationBundle:
    """The full set of recommendations generated for one prediction."""

    recommendations: List[Recommendation] = field(default_factory=list)

    def add(self, category: str, priority: str, message: str) -> None:
        self.recommendations.append(Recommendation(category, priority, message))

    def as_list(self) -> List[dict]:
        return [r.__dict__ for r in self.recommendations]

    def sorted_by_priority(self) -> List[Recommendation]:
        order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
        return sorted(self.recommendations, key=lambda r: order.get(r.priority, 4))


def generate_recommendations(predictions: dict) -> RecommendationBundle:
    """
    Build a :class:`RecommendationBundle` from a predictions dict
    produced by ``predict.py`` / the API. Expected keys (0-100 unless
    noted):

        burnout_level, conflict_probability (0-1), delivery_delay_probability (0-1),
        morale_score, productivity_score, collaboration_score

    Parameters
    ----------
    predictions : dict
        Output of ``predict.predict_single`` / ``predict.predict_batch`` row.

    Returns
    -------
    RecommendationBundle
    """
    bundle = RecommendationBundle()

    burnout = predictions.get("burnout_level", 0.0)
    conflict_prob = predictions.get("conflict_probability", 0.0) * 100
    delay_prob = predictions.get("delivery_delay_probability", 0.0) * 100
    morale = predictions.get("morale_score", 50.0)
    productivity = predictions.get("productivity_score", 50.0)
    collaboration = predictions.get("collaboration_score", 50.0)

    # --- Burnout ---------------------------------------------------
    burnout_level = score_to_level(burnout)
    if burnout_level == "High":
        bundle.add(
            "Burnout",
            "Critical",
            "Burnout risk is high (>=70). Recommend an immediate workload reduction, "
            "encourage the employee to take accrued leave, and schedule a 1:1 wellness check-in with their manager.",
        )
        bundle.add("Burnout", "High", "Connect the employee with the organization's Employee Assistance / wellness support program.")
    elif burnout_level == "Medium":
        bundle.add(
            "Burnout",
            "Medium",
            "Burnout risk is elevated (40-70). Suggest reviewing current sprint/task load and reducing "
            "after-hours or weekend work over the next 2 weeks.",
        )
    else:
        bundle.add("Burnout", "Low", "Burnout risk is low. Continue monitoring workload trends monthly.")

    # --- Conflict ----------------------------------------------------
    if conflict_prob >= 70:
        bundle.add(
            "Conflict",
            "Critical",
            "Conflict probability is high (>=70%). Recommend scheduling a facilitated one-to-one discussion "
            "between the affected parties, with manager or HR-led mediation if tension persists.",
        )
    elif conflict_prob >= 40:
        bundle.add(
            "Conflict",
            "Medium",
            "Moderate conflict risk detected (40-70%). Recommend a proactive team check-in and open feedback "
            "session to surface concerns before they escalate.",
        )
    else:
        bundle.add("Conflict", "Low", "Conflict risk is low. No intervention currently needed.")

    # --- Delivery delay ------------------------------------------------
    if delay_prob >= 70:
        bundle.add(
            "Delivery Risk",
            "Critical",
            "High probability of delivery delay (>=70%). Recommend re-scoping the current sprint, "
            "reallocating tasks, or flagging the timeline risk to stakeholders now.",
        )
    elif delay_prob >= 40:
        bundle.add(
            "Delivery Risk",
            "Medium",
            "Elevated delivery delay risk (40-70%). Recommend a mid-sprint checkpoint to re-validate "
            "scope and blockers.",
        )
    else:
        bundle.add("Delivery Risk", "Low", "Delivery timeline risk is low.")

    # --- Morale ------------------------------------------------------
    morale_level = score_to_level(morale)
    if morale_level == "High":
        bundle.add("Morale", "Low", f"Morale is strong ({morale:.0f}/100). Recognize recent wins publicly to reinforce momentum.")
    elif morale_level == "Medium":
        bundle.add("Morale", "Medium", f"Morale is moderate ({morale:.0f}/100). Recommend a team-building activity or recognition initiative.")
    else:
        bundle.add(
            "Morale",
            "High",
            f"Morale is low ({morale:.0f}/100). Recommend a manager-led listening session to understand root causes "
            "and share a concrete follow-up plan with the team.",
        )

    # --- Productivity --------------------------------------------------
    productivity_level = score_to_level(productivity)
    if productivity_level == "Low":
        bundle.add(
            "Productivity",
            "High",
            f"Productivity score is low ({productivity:.0f}/100). Recommend identifying and removing blockers, "
            "and reviewing whether task assignments match current capacity.",
        )
    elif productivity_level == "Medium":
        bundle.add("Productivity", "Medium", f"Productivity is moderate ({productivity:.0f}/100). Monitor trend over the next reporting cycle.")
    else:
        bundle.add("Productivity", "Low", f"Productivity is strong ({productivity:.0f}/100). No action needed.")

    # --- Collaboration ---------------------------------------------
    collab_level = score_to_level(collaboration)
    if collab_level == "Low":
        bundle.add(
            "Collaboration",
            "High",
            f"Collaboration health is low ({collaboration:.0f}/100). Recommend pairing sessions, more frequent "
            "code reviews, or restructuring standups to increase cross-team visibility.",
        )
    elif collab_level == "Medium":
        bundle.add("Collaboration", "Medium", f"Collaboration health is moderate ({collaboration:.0f}/100). Encourage more knowledge-sharing touchpoints.")
    else:
        bundle.add("Collaboration", "Low", f"Collaboration health is strong ({collaboration:.0f}/100).")

    # --- Compounding risk flag ---------------------------------------
    high_risk_count = sum(
        [burnout_level == "High", conflict_prob >= 70, delay_prob >= 70, morale_level == "Low"]
    )
    if high_risk_count >= 2:
        bundle.add(
            "Overall",
            "Critical",
            "Multiple high-risk indicators detected simultaneously. This employee/team should be prioritized "
            "for immediate manager and HR attention — compounding risks (e.g. burnout + conflict) tend to "
            "escalate faster than any single factor alone.",
        )

    return bundle


if __name__ == "__main__":
    sample_prediction = {
        "burnout_level": 82.0,
        "conflict_probability": 0.74,
        "delivery_delay_probability": 0.55,
        "morale_score": 32.0,
        "productivity_score": 48.0,
        "collaboration_score": 60.0,
    }
    result = generate_recommendations(sample_prediction)
    for rec in result.sorted_by_priority():
        print(f"[{rec.priority}] {rec.category}: {rec.message}")
