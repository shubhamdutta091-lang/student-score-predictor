"""Automated tests for the Exam Score & Grade Predictor pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.advisor import generate_study_advice, validate_inputs
from src.data_generator import generate_synthetic_dataset
from src.grading import assign_grade, load_grading_scheme
from src.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
    clean_dataset,
    split_data,
)
from src.train_models import train_and_evaluate


def test_grading_boundaries() -> None:
    """Verify default B.Tech grading boundaries."""
    assert assign_grade(95.0) == "O"
    assert assign_grade(90.0) == "O"
    assert assign_grade(89.9) == "E"
    assert assign_grade(80.0) == "E"
    assert assign_grade(75.0) == "A"
    assert assign_grade(60.0) == "B"
    assert assign_grade(50.0) == "C"
    assert assign_grade(40.0) == "D"
    assert assign_grade(39.9) == "F"
    assert assign_grade(-5.0) == "F"
    assert assign_grade(105.0) == "O"


def test_custom_editable_grading_scheme() -> None:
    """Verify assign_grade respects an edited custom grading scheme."""
    custom_scheme = [
        {"grade": "O", "min_score": 95.0},
        {"grade": "A", "min_score": 75.0},
        {"grade": "F", "min_score": 0.0},
    ]
    assert assign_grade(92.0, scheme=custom_scheme) == "A"
    assert assign_grade(95.0, scheme=custom_scheme) == "O"
    assert assign_grade(70.0, scheme=custom_scheme) == "F"
    assert len(load_grading_scheme()) == 7


def test_synthetic_data_and_preprocessing_no_leakage(tmp_path: Path) -> None:
    """Verify synthetic generation, cleaning, Grade exclusion, and train-only fit."""
    csv_path = tmp_path / "synthetic.csv"
    raw_df = generate_synthetic_dataset(num_records=100, random_seed=42, output_path=csv_path)
    assert (raw_df["Data_Source"] == "SYNTHETIC (seed=42)").all()

    cleaned_df, report = clean_dataset(raw_df)
    assert report.duplicates_removed == 5
    assert report.clean_rows == 100
    assert "Grade" not in cleaned_df.columns
    assert list(cleaned_df.columns) == FEATURE_COLUMNS + [TARGET_COLUMN]

    X_train, X_test, y_train, y_test = split_data(cleaned_df, test_size=0.2, random_state=42)
    assert len(X_train) == 80
    assert len(X_test) == 20

    # Fit preprocessor only on X_train; verify imputer medians match X_train medians
    preprocessor = build_preprocessor(scale_features=True)
    preprocessor.fit(X_train, y_train)
    train_medians = X_train.median().to_numpy()
    imputer_stats = preprocessor.named_steps["imputer"].statistics_
    np.testing.assert_allclose(imputer_stats, train_medians)


def test_end_to_end_training_and_artifacts(tmp_path: Path) -> None:
    """Verify training runs cleanly and writes model, metrics, and plot."""
    csv_path = tmp_path / "synthetic.csv"
    model_path = tmp_path / "best_model.joblib"
    metrics_path = tmp_path / "metrics.json"
    plot_path = tmp_path / "plot.png"

    generate_synthetic_dataset(num_records=200, random_seed=42, output_path=csv_path)
    results = train_and_evaluate(
        data_path=csv_path,
        model_path=model_path,
        metrics_path=metrics_path,
        plot_path=plot_path,
        random_state=42,
    )

    assert model_path.exists()
    assert metrics_path.exists()
    assert plot_path.exists()
    assert len(results["model_comparison"]) == 4

    loaded_model = joblib.load(model_path)
    sample = pd.DataFrame([[5.0, 75.0, 88.0, 80.0]], columns=FEATURE_COLUMNS)
    pred = float(loaded_model.predict(sample)[0])
    assert 0.0 <= np.clip(pred, 0.0, 100.0) <= 100.0

    with metrics_path.open("r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["dataset"]["is_synthetic"] is True


def test_input_validation_and_advice() -> None:
    """Verify input validation catches out-of-range values and advice targets weak areas."""
    assert validate_inputs(4.5, 70.0, 85.0, 75.0) == []
    errors = validate_inputs(-1.0, 110.0, 120.0, -5.0)
    assert len(errors) == 4

    advice = generate_study_advice(
        study_hours=1.5,
        previous_exam_score=48.0,
        attendance=62.0,
        assignment_score=55.0,
        predicted_score=46.0,
    )
    assert len(advice) == 4
    assert all(item["priority"] == "High" for item in advice)


def test_website_endpoints(tmp_path: Path, monkeypatch) -> None:
    """Verify the FastAPI website routes, grading editor API, and prediction API."""
    import pytest
    from fastapi import HTTPException
    import src.grading as grading_mod
    import web_app
    from web_app import (
        GradeRulePayload,
        GradingSchemeUpdateRequest,
        PredictRequest,
        get_overview,
        predict_score,
        reset_grading_scheme,
        serve_home,
        update_grading_scheme,
    )

    # Isolate grading config writes to a temp file during the test
    temp_grading = tmp_path / "grading_scheme.json"
    monkeypatch.setattr(grading_mod, "DEFAULT_GRADING_PATH", temp_grading)
    monkeypatch.setattr(
        web_app,
        "load_grading_scheme",
        lambda: grading_mod.load_grading_scheme(temp_grading),
    )
    monkeypatch.setattr(
        web_app,
        "save_grading_scheme",
        lambda scheme: grading_mod.save_grading_scheme(scheme, temp_grading),
    )

    home_res = serve_home()
    assert Path(home_res.path).exists()

    overview = get_overview()
    assert overview["metrics"]["best_model"] == "Linear Regression"
    assert len(overview["grading_scheme"]) == 7

    pred_data = predict_score(
        PredictRequest(
            study_hours=4.5,
            previous_exam_score=68.0,
            attendance=82.0,
            assignment_score=74.0,
        )
    )
    assert 0.0 <= pred_data["predicted_score"] <= 100.0
    assert pred_data["predicted_grade"] in {"O", "E", "A", "B", "C", "D", "F"}
    assert "not a guaranteed" in pred_data["disclaimer"].lower()

    with pytest.raises(HTTPException) as exc_info:
        predict_score(
            PredictRequest(
                study_hours=25.0,
                previous_exam_score=110.0,
                attendance=-5.0,
                assignment_score=74.0,
            )
        )
    assert exc_info.value.status_code == 422

    # Verify grading scheme update (even out-of-order input) and reset
    updated = update_grading_scheme(
        GradingSchemeUpdateRequest(
            scheme=[
                GradeRulePayload(grade="D", min_score=45),
                GradeRulePayload(grade="C", min_score=55),
                GradeRulePayload(grade="B", min_score=65),
                GradeRulePayload(grade="A", min_score=75),
                GradeRulePayload(grade="E", min_score=85),
                GradeRulePayload(grade="O", min_score=92),
            ]
        )
    )
    assert updated["grading_scheme"][0]["min_score"] == 92.0
    reset = reset_grading_scheme()
    assert reset["grading_scheme"][0]["min_score"] == 90.0
