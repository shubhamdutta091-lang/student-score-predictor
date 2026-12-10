"""
FastAPI Web Application for the Exam Score & Grade Predictor website.

Run locally with:
    uvicorn web_app:app --reload
Then open:
    http://127.0.0.1:8000
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.advisor import generate_study_advice, validate_inputs
from src.grading import (
    DEFAULT_GRADING_SCHEME,
    assign_grade,
    load_grading_scheme,
    save_grading_scheme,
)
from src.preprocessing import FEATURE_COLUMNS
from src.train_models import (
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PLOT_PATH,
    train_and_evaluate,
)

PROJECT_ROOT = Path(__file__).resolve().parent
WEB_DIR = PROJECT_ROOT / "web"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

app = FastAPI(
    title="Exam Score & Grade Predictor",
    description="B.Tech 3rd-Semester AI/ML Web Application",
    version="1.0.0",
)

# Ensure artifacts exist on startup if someone runs the website directly
if not DEFAULT_MODEL_PATH.exists() or not DEFAULT_METRICS_PATH.exists():
    train_and_evaluate()

_CACHED_MODEL: Any | None = None


def get_model() -> Any:
    """Load and cache the trained scikit-learn pipeline."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        if not DEFAULT_MODEL_PATH.exists():
            train_and_evaluate()
        _CACHED_MODEL = joblib.load(DEFAULT_MODEL_PATH)
    return _CACHED_MODEL


def load_metrics_data() -> dict[str, Any]:
    """Read saved model comparison metrics and cleaning summary."""
    if not DEFAULT_METRICS_PATH.exists():
        return train_and_evaluate()
    with DEFAULT_METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


class PredictRequest(BaseModel):
    study_hours: float
    previous_exam_score: float
    attendance: float
    assignment_score: float


class GradeRulePayload(BaseModel):
    grade: str
    min_score: float
    description: str | None = ""


class GradingSchemeUpdateRequest(BaseModel):
    scheme: list[GradeRulePayload]


@app.get("/")
def serve_home() -> FileResponse:
    """Serve the main website page."""
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    """Return model comparison metrics, dataset summary, and active grading scheme."""
    metrics = load_metrics_data()
    return {
        "metrics": metrics,
        "grading_scheme": load_grading_scheme(),
        "plot_available": DEFAULT_PLOT_PATH.exists(),
        "plot_url": "/outputs/actual_vs_predicted.png",
    }


@app.post("/api/predict")
def predict_score(payload: PredictRequest) -> dict[str, Any]:
    """Validate inputs, predict exam score (0-100), assign grade, and return study advice."""
    errors = validate_inputs(
        payload.study_hours,
        payload.previous_exam_score,
        payload.attendance,
        payload.assignment_score,
    )
    if errors:
        raise HTTPException(status_code=422, detail=errors)

    model = get_model()
    input_df = pd.DataFrame(
        [
            [
                payload.study_hours,
                payload.previous_exam_score,
                payload.attendance,
                payload.assignment_score,
            ]
        ],
        columns=FEATURE_COLUMNS,
    )

    raw_pred = float(model.predict(input_df)[0])
    predicted_score = round(float(np.clip(raw_pred, 0.0, 100.0)), 1)
    active_scheme = load_grading_scheme()
    predicted_grade = assign_grade(predicted_score, scheme=active_scheme)

    advice = generate_study_advice(
        study_hours=payload.study_hours,
        previous_exam_score=payload.previous_exam_score,
        attendance=payload.attendance,
        assignment_score=payload.assignment_score,
        predicted_score=predicted_score,
    )

    metrics = load_metrics_data()
    return {
        "predicted_score": predicted_score,
        "predicted_grade": predicted_grade,
        "active_model": metrics.get("best_model", "Linear Regression"),
        "grading_scheme": active_scheme,
        "advice": advice,
        "disclaimer": (
            "This prediction is a statistical estimate based on synthetic academic data "
            "and is not a guaranteed exam result."
        ),
    }


@app.put("/api/grading-scheme")
def update_grading_scheme(payload: GradingSchemeUpdateRequest) -> dict[str, Any]:
    """Validate and save updated grading thresholds."""
    expected_order = ["O", "E", "A", "B", "C", "D"]
    by_grade = {rule.grade.strip().upper(): rule.model_dump() for rule in payload.scheme}

    missing = [g for g in expected_order if g not in by_grade]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required grade thresholds: {missing}")

    ordered_rules = [by_grade[g] for g in expected_order]
    thresholds = [float(r["min_score"]) for r in ordered_rules]

    if any(val <= 0 or val > 100 for val in thresholds):
        raise HTTPException(status_code=422, detail="Thresholds O through D must be > 0 and <= 100.")
    if thresholds != sorted(thresholds, reverse=True) or len(set(thresholds)) != len(thresholds):
        raise HTTPException(
            status_code=422,
            detail="Thresholds from O down to D must be strictly decreasing.",
        )

    d_min = thresholds[-1]
    ordered_rules.append(
        {"grade": "F", "min_score": 0.0, "description": f"Fail (below {d_min:g})"}
    )
    save_grading_scheme(ordered_rules)
    return {"grading_scheme": load_grading_scheme(), "message": "Grading scheme updated."}


@app.post("/api/grading-scheme/reset")
def reset_grading_scheme() -> dict[str, Any]:
    """Restore the default B.Tech grading scheme."""
    save_grading_scheme(DEFAULT_GRADING_SCHEME)
    return {"grading_scheme": load_grading_scheme(), "message": "Grading scheme reset to default."}


# Mount static frontend assets and generated Matplotlib charts
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
