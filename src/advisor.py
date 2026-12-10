"""
Input validation and personalized study advice helpers.

Validates the four student inputs and generates actionable study
recommendations based on weak input areas.
"""

from __future__ import annotations

import math
from typing import Any

from src.preprocessing import FEATURE_BOUNDS


def validate_inputs(
    study_hours: float,
    previous_exam_score: float,
    attendance: float,
    assignment_score: float,
) -> list[str]:
    """
    Validate user-supplied academic inputs against expected bounds.

    Returns a list of human-readable error messages (empty if all inputs are valid).
    """
    errors: list[str] = []
    checks = [
        ("Study Hours", study_hours, FEATURE_BOUNDS["Study_Hours"], "hours/day"),
        ("Previous Exam Score", previous_exam_score, FEATURE_BOUNDS["Previous_Exam_Score"], "0-100"),
        ("Attendance", attendance, FEATURE_BOUNDS["Attendance"], "%"),
        ("Assignment Score", assignment_score, FEATURE_BOUNDS["Assignment_Score"], "0-100"),
    ]

    for label, value, (low, high), unit in checks:
        try:
            numeric_val = float(value)
        except (TypeError, ValueError):
            errors.append(f"{label} must be a valid number.")
            continue

        if math.isnan(numeric_val) or math.isinf(numeric_val):
            errors.append(f"{label} must be a finite number.")
        elif numeric_val < low or numeric_val > high:
            errors.append(f"{label} must be between {low:g} and {high:g} ({unit}).")

    return errors


def generate_study_advice(
    study_hours: float,
    previous_exam_score: float,
    attendance: float,
    assignment_score: float,
    predicted_score: float,
) -> list[dict[str, str]]:
    """
    Produce targeted study advice based on weak academic inputs.

    Returns a list of advice dicts with 'area', 'priority', and 'tip'.
    """
    advice_list: list[dict[str, str]] = []

    if attendance < 75.0:
        advice_list.append(
            {
                "area": f"Attendance ({attendance:.1f}%)",
                "priority": "High",
                "tip": (
                    "Your attendance is below the standard 75% threshold. Attending lectures "
                    "regularly helps clarify core concepts early and keeps you aligned with "
                    "exam topics."
                ),
            }
        )
    elif attendance < 85.0:
        advice_list.append(
            {
                "area": f"Attendance ({attendance:.1f}%)",
                "priority": "Medium",
                "tip": (
                    "Aim to raise attendance above 85% so you do not miss key problem-solving "
                    "sessions and faculty hints."
                ),
            }
        )

    if study_hours < 2.5:
        advice_list.append(
            {
                "area": f"Daily Study Hours ({study_hours:.1f} hrs/day)",
                "priority": "High",
                "tip": (
                    "Increase focused self-study to at least 3-4 hours per day using short, "
                    "distraction-free blocks (e.g., Pomodoro 45/10) and daily revision."
                ),
            }
        )
    elif study_hours < 4.0:
        advice_list.append(
            {
                "area": f"Daily Study Hours ({study_hours:.1f} hrs/day)",
                "priority": "Medium",
                "tip": (
                    "Adding 1 extra hour per day for numerical practice and past-paper questions "
                    "can meaningfully boost your final score."
                ),
            }
        )

    if assignment_score < 60.0:
        advice_list.append(
            {
                "area": f"Assignment Score ({assignment_score:.1f}/100)",
                "priority": "High",
                "tip": (
                    "Low assignment scores indicate gaps in applying lecture concepts. Review "
                    "graded feedback, solve tutorial sheets independently, and submit all work on time."
                ),
            }
        )
    elif assignment_score < 75.0:
        advice_list.append(
            {
                "area": f"Assignment Score ({assignment_score:.1f}/100)",
                "priority": "Medium",
                "tip": (
                    "Strengthen your assignment quality by checking rubric requirements and "
                    "discussing difficult questions during lab or office hours."
                ),
            }
        )

    if previous_exam_score < 55.0:
        advice_list.append(
            {
                "area": f"Previous Exam Score ({previous_exam_score:.1f}/100)",
                "priority": "High",
                "tip": (
                    "Revisit foundational topics from the previous exam, list recurring mistakes, "
                    "and take timed mock tests two weeks before finals."
                ),
            }
        )
    elif previous_exam_score < 70.0:
        advice_list.append(
            {
                "area": f"Previous Exam Score ({previous_exam_score:.1f}/100)",
                "priority": "Medium",
                "tip": (
                    "Focus on weak chapters from your last exam and practice structured answer "
                    "writing to convert partial knowledge into full marks."
                ),
            }
        )

    if not advice_list:
        advice_list.append(
            {
                "area": "Overall Academic Profile",
                "priority": "On Track",
                "tip": (
                    f"All four inputs are strong (predicted score: {predicted_score:.1f}/100). "
                    "Maintain your current routine, solve previous years' question papers under "
                    "timed conditions, and prioritize sleep before exams."
                ),
            }
        )

    return advice_list


def get_input_benchmarks() -> dict[str, Any]:
    """Return recommended student benchmark values for visual comparison charts."""
    return {
        "Study_Hours": {"label": "Study Hours\n(scaled /10 hrs)", "target_pct": 50.0},
        "Previous_Exam_Score": {"label": "Previous Exam\nScore (%)", "target_pct": 75.0},
        "Attendance": {"label": "Attendance\n(%)", "target_pct": 85.0},
        "Assignment_Score": {"label": "Assignment\nScore (%)", "target_pct": 80.0},
    }
