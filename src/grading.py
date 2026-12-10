"""
Grading scheme utilities.

Loads an editable grading configuration from config/grading_scheme.json
and converts numeric exam scores (0-100) into letter grades.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Default path to the editable grading configuration file
DEFAULT_GRADING_PATH = Path(__file__).resolve().parent.parent / "config" / "grading_scheme.json"

# Fallback grading scheme used if the JSON file is missing
DEFAULT_GRADING_SCHEME: list[dict[str, Any]] = [
    {"grade": "O", "min_score": 90.0, "description": "Outstanding (90+)"},
    {"grade": "E", "min_score": 80.0, "description": "Excellent (80 to <90)"},
    {"grade": "A", "min_score": 70.0, "description": "Very Good (70 to <80)"},
    {"grade": "B", "min_score": 60.0, "description": "Good (60 to <70)"},
    {"grade": "C", "min_score": 50.0, "description": "Average (50 to <60)"},
    {"grade": "D", "min_score": 40.0, "description": "Pass (40 to <50)"},
    {"grade": "F", "min_score": 0.0, "description": "Fail (below 40)"},
]


def load_grading_scheme(config_path: Path | str = DEFAULT_GRADING_PATH) -> list[dict[str, Any]]:
    """
    Load the grading scheme from a JSON file and sort it from highest
    minimum score to lowest so grade matching is deterministic.
    """
    path = Path(config_path)
    if not path.exists():
        return sorted(DEFAULT_GRADING_SCHEME, key=lambda item: float(item["min_score"]), reverse=True)

    with path.open("r", encoding="utf-8") as file:
        scheme = json.load(file)

    return sorted(scheme, key=lambda item: float(item["min_score"]), reverse=True)


def save_grading_scheme(
    scheme: list[dict[str, Any]],
    config_path: Path | str = DEFAULT_GRADING_PATH,
) -> None:
    """Save an updated grading scheme back to the JSON configuration file."""
    path = Path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sorted_scheme = sorted(scheme, key=lambda item: float(item["min_score"]), reverse=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(sorted_scheme, file, indent=2)


def assign_grade(
    score: float,
    scheme: list[dict[str, Any]] | None = None,
) -> str:
    """
    Convert a numeric exam score into a grade using the active grading scheme.

    Parameters
    ----------
    score : float
        Numeric score (expected in 0-100; scores outside are clipped).
    scheme : list of dict, optional
        Custom grading thresholds. Loads from config/grading_scheme.json if omitted.
    """
    active_scheme = scheme if scheme is not None else load_grading_scheme()
    sorted_scheme = sorted(active_scheme, key=lambda item: float(item["min_score"]), reverse=True)

    clipped_score = max(0.0, min(100.0, float(score)))
    for rule in sorted_scheme:
        if clipped_score >= float(rule["min_score"]):
            return str(rule["grade"])

    return str(sorted_scheme[-1]["grade"])
