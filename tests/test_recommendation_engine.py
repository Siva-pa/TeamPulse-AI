"""Unit tests for src/recommendation_engine.py"""

from __future__ import annotations

from src.recommendation_engine import generate_recommendations


def test_high_burnout_triggers_critical_recommendation():
    predictions = {
        "burnout_level": 85.0,
        "conflict_probability": 0.1,
        "delivery_delay_probability": 0.1,
        "morale_score": 80.0,
        "productivity_score": 80.0,
        "collaboration_score": 80.0,
    }
    bundle = generate_recommendations(predictions)
    categories_and_priorities = [(r.category, r.priority) for r in bundle.recommendations]
    assert ("Burnout", "Critical") in categories_and_priorities


def test_high_conflict_probability_triggers_critical_recommendation():
    predictions = {
        "burnout_level": 10.0,
        "conflict_probability": 0.8,
        "delivery_delay_probability": 0.1,
        "morale_score": 80.0,
        "productivity_score": 80.0,
        "collaboration_score": 80.0,
    }
    bundle = generate_recommendations(predictions)
    categories_and_priorities = [(r.category, r.priority) for r in bundle.recommendations]
    assert ("Conflict", "Critical") in categories_and_priorities


def test_low_risk_everything_produces_only_low_priority_recommendations():
    predictions = {
        "burnout_level": 5.0,
        "conflict_probability": 0.05,
        "delivery_delay_probability": 0.05,
        "morale_score": 90.0,
        "productivity_score": 90.0,
        "collaboration_score": 90.0,
    }
    bundle = generate_recommendations(predictions)
    priorities = {r.priority for r in bundle.recommendations}
    assert "Critical" not in priorities
    assert "High" not in priorities


def test_compounding_risk_flag_triggers_with_multiple_high_risks():
    predictions = {
        "burnout_level": 90.0,
        "conflict_probability": 0.9,
        "delivery_delay_probability": 0.9,
        "morale_score": 5.0,
        "productivity_score": 50.0,
        "collaboration_score": 50.0,
    }
    bundle = generate_recommendations(predictions)
    overall_recs = [r for r in bundle.recommendations if r.category == "Overall"]
    assert len(overall_recs) == 1
    assert overall_recs[0].priority == "Critical"


def test_sorted_by_priority_orders_critical_first():
    predictions = {
        "burnout_level": 90.0,
        "conflict_probability": 0.9,
        "delivery_delay_probability": 0.1,
        "morale_score": 90.0,
        "productivity_score": 90.0,
        "collaboration_score": 90.0,
    }
    bundle = generate_recommendations(predictions)
    sorted_recs = bundle.sorted_by_priority()
    priority_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
    values = [priority_order[r.priority] for r in sorted_recs]
    assert values == sorted(values)


def test_as_list_returns_list_of_dicts():
    predictions = {
        "burnout_level": 20.0,
        "conflict_probability": 0.2,
        "delivery_delay_probability": 0.2,
        "morale_score": 70.0,
        "productivity_score": 70.0,
        "collaboration_score": 70.0,
    }
    bundle = generate_recommendations(predictions)
    as_list = bundle.as_list()
    assert isinstance(as_list, list)
    assert all(isinstance(item, dict) for item in as_list)
    assert all({"category", "priority", "message"} <= item.keys() for item in as_list)
