"""
Streamlit Web Application for the Exam Score & Grade Predictor.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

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

st.set_page_config(
    page_title="Exam Score & Grade Predictor",
    page_icon="🎓",
    layout="wide",
)


@st.cache_resource
def load_trained_model(model_path: Path = DEFAULT_MODEL_PATH):
    """Load the saved scikit-learn pipeline; train it if missing."""
    if not model_path.exists():
        train_and_evaluate()
    return joblib.load(model_path)


def load_metrics(metrics_path: Path = DEFAULT_METRICS_PATH) -> dict[str, Any]:
    """Load saved model comparison metrics from JSON."""
    if not metrics_path.exists():
        return train_and_evaluate()
    with metrics_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def build_input_comparison_chart(
    study_hours: float,
    previous_exam: float,
    attendance: float,
    assignment: float,
) -> plt.Figure:
    """Plot the student's inputs against recommended academic benchmarks (0-100 scale)."""
    categories = [
        "Study Hours\n(hrs x 10)",
        "Previous Exam\nScore",
        "Attendance\n(%)",
        "Assignment\nScore",
    ]
    student_values = [
        min(100.0, study_hours * 10.0),
        previous_exam,
        attendance,
        assignment,
    ]
    targets = [40.0, 70.0, 80.0, 75.0]  # 4.0 hrs/day, 70%, 80%, 75%

    bar_colors = [
        "#2ca02c" if val >= tgt else "#e67e22"
        for val, tgt in zip(student_values, targets)
    ]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x = np.arange(len(categories))
    width = 0.36

    bars_student = ax.bar(x - width / 2, student_values, width, label="Your Input", color=bar_colors)
    ax.bar(x + width / 2, targets, width, label="Recommended Target", color="#95a5a6", alpha=0.75)

    for bar in bars_student:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    ax.set_ylim(0, 112)
    ax.set_ylabel("Normalized Score / % (Study Hours scaled x10)")
    ax.set_title("Your Academic Profile vs Recommended Targets", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    return fig


def build_grade_bar_chart(predicted_score: float, scheme: list[dict[str, Any]]) -> plt.Figure:
    """Plot where the predicted score sits on the 0-100 grading scale."""
    sorted_asc = sorted(scheme, key=lambda item: float(item["min_score"]))
    fig, ax = plt.subplots(figsize=(7.5, 2.3))

    for idx, rule in enumerate(sorted_asc):
        start = float(rule["min_score"])
        end = float(sorted_asc[idx + 1]["min_score"]) if idx + 1 < len(sorted_asc) else 100.0
        width = max(0.0, end - start)
        ax.barh(
            [0],
            [width],
            left=start,
            height=0.5,
            edgecolor="white",
            alpha=0.82,
        )
        if width >= 5:
            ax.text(
                start + width / 2,
                0,
                f"{rule['grade']}\n({start:g}+)",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="white",
            )

    ax.axvline(predicted_score, color="black", linestyle="--", linewidth=2.2)
    ax.text(
        min(96.0, max(4.0, predicted_score)),
        0.34,
        f"Predicted: {predicted_score:.1f}",
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="black",
    )

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.45, 0.65)
    ax.set_yticks([])
    ax.set_xlabel("Exam Score (0 - 100)")
    ax.set_title("Predicted Score on Active Grading Scale", fontweight="bold")
    plt.tight_layout()
    return fig


def render_sidebar_grading_editor() -> list[dict[str, Any]]:
    """Render an editable grading scheme panel in the Streamlit sidebar."""
    st.sidebar.header("Editable Grading Scheme")
    st.sidebar.caption(
        "Customize minimum score thresholds below. Changes update grade calculations immediately."
    )

    current_scheme = load_grading_scheme()
    scheme_map = {item["grade"]: float(item["min_score"]) for item in current_scheme}

    edited_scheme: list[dict[str, Any]] = []
    with st.sidebar.form("grading_scheme_form"):
        for rule in DEFAULT_GRADING_SCHEME:
            grade = rule["grade"]
            if grade == "F":
                st.text(f"F: Below {scheme_map.get('D', 40.0):g}")
                edited_scheme.append(
                    {"grade": "F", "min_score": 0.0, "description": f"Fail (below {scheme_map.get('D', 40.0):g})"}
                )
            else:
                val = st.number_input(
                    f"Min score for Grade {grade}",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(scheme_map.get(grade, rule["min_score"])),
                    step=1.0,
                    key=f"grade_min_{grade}",
                )
                edited_scheme.append(
                    {"grade": grade, "min_score": float(val), "description": rule["description"]}
                )

        col1, col2 = st.columns(2)
        save_clicked = col1.form_submit_button("Apply & Save")
        reset_clicked = col2.form_submit_button("Reset Default")

    if reset_clicked:
        save_grading_scheme(DEFAULT_GRADING_SCHEME)
        for rule in DEFAULT_GRADING_SCHEME:
            st.session_state.pop(f"grade_min_{rule['grade']}", None)
        st.sidebar.success("Reset to default B.Tech grading scheme.")
        st.rerun()

    if save_clicked:
        # Validate strictly descending thresholds from O down to D, with D > 0
        thresholds = [item["min_score"] for item in edited_scheme if item["grade"] != "F"]
        if (
            thresholds != sorted(thresholds, reverse=True)
            or len(set(thresholds)) != len(thresholds)
            or thresholds[-1] <= 0.0
        ):
            st.sidebar.error("Thresholds from O down to D must be strictly decreasing and D must be > 0.")
        else:
            save_grading_scheme(edited_scheme)
            st.sidebar.success("Grading scheme updated!")
            return load_grading_scheme()

    return load_grading_scheme()


def main() -> None:
    """Render the Streamlit Exam Score & Grade Predictor app."""
    active_scheme = render_sidebar_grading_editor()
    model = load_trained_model()
    metrics_data = load_metrics()

    st.title("🎓 Exam Score & Grade Predictor")
    st.markdown(
        "Predict your expected exam score and letter grade from four core academic inputs, "
        "visualize weak areas, and receive targeted study recommendations."
    )
    st.warning(
        "**Disclaimer:** This prediction is an **estimate** generated by a machine learning model "
        "trained on **synthetic student data** (`seed=42`). It is **not a guaranteed exam result**."
    )

    tab_predict, tab_evaluation = st.tabs(["Predict Score & Study Advice", "Model Comparison & Data Info"])

    with tab_predict:
        st.subheader("Enter Student Academic Details")
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            with col1:
                study_hours = st.number_input(
                    "Study Hours (per day)",
                    min_value=0.0,
                    max_value=16.0,
                    value=4.5,
                    step=0.5,
                    help="Average daily self-study hours (0 to 16).",
                )
                attendance = st.number_input(
                    "Attendance (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=82.0,
                    step=1.0,
                    help="Class attendance percentage (0 to 100%).",
                )
            with col2:
                previous_exam = st.number_input(
                    "Previous Exam Score (0-100)",
                    min_value=0.0,
                    max_value=100.0,
                    value=68.0,
                    step=1.0,
                    help="Score from your most recent exam (0 to 100).",
                )
                assignment_score = st.number_input(
                    "Assignment Score (0-100)",
                    min_value=0.0,
                    max_value=100.0,
                    value=74.0,
                    step=1.0,
                    help="Average assignment/internal score (0 to 100).",
                )

            submitted = st.form_submit_button("Predict Exam Score & Grade", type="primary")

        if submitted:
            errors = validate_inputs(study_hours, previous_exam, attendance, assignment_score)
            if errors:
                for err in errors:
                    st.error(err)
            else:
                input_df = pd.DataFrame(
                    [[study_hours, previous_exam, attendance, assignment_score]],
                    columns=FEATURE_COLUMNS,
                )
                raw_prediction = float(model.predict(input_df)[0])
                predicted_score = float(np.clip(raw_prediction, 0.0, 100.0))
                predicted_grade = assign_grade(predicted_score, scheme=active_scheme)

                st.divider()
                st.subheader("Prediction Summary")

                m1, m2, m3 = st.columns(3)
                m1.metric("Predicted Exam Score", f"{predicted_score:.1f} / 100")
                m2.metric("Predicted Grade", predicted_grade)
                m3.metric("Active Model", metrics_data.get("best_model", "Linear Regression"))

                st.info(
                    "**Important:** This score and grade are statistical estimates based on your inputs, "
                    "not a guaranteed outcome. Actual exam results depend on exam difficulty, health, "
                    "and revision consistency."
                )

                chart_col1, chart_col2 = st.columns(2)
                with chart_col1:
                    st.pyplot(
                        build_input_comparison_chart(
                            study_hours, previous_exam, attendance, assignment_score
                        )
                    )
                with chart_col2:
                    st.pyplot(build_grade_bar_chart(predicted_score, active_scheme))

                st.subheader("Personalized Study Advice")
                advice_items = generate_study_advice(
                    study_hours=study_hours,
                    previous_exam_score=previous_exam,
                    attendance=attendance,
                    assignment_score=assignment_score,
                    predicted_score=predicted_score,
                )
                for item in advice_items:
                    priority = item["priority"]
                    badge = "🔴" if priority == "High" else ("🟠" if priority == "Medium" else "🟢")
                    st.markdown(f"**{badge} {item['area']} — Priority: {priority}**")
                    st.write(item["tip"])

    with tab_evaluation:
        st.subheader("Model Comparison (20% Holdout Test Set)")
        comparison_df = pd.DataFrame(metrics_data["model_comparison"])
        st.dataframe(comparison_df, width="stretch", hide_index=True)

        st.markdown(f"**Selected Best Model:** `{metrics_data['best_model']}`")
        st.write(metrics_data["selection_reason"])

        if DEFAULT_PLOT_PATH.exists():
            st.image(
                str(DEFAULT_PLOT_PATH),
                caption="Actual vs Predicted Exam Scores across all four models (Synthetic Data).",
                width="stretch",
            )

        with st.expander("Dataset & Preprocessing Details"):
            ds = metrics_data["dataset"]
            cr = metrics_data["cleaning_report"]
            st.write(
                f"- **Data Source:** Synthetic dataset (`seed={ds['random_seed']}`), "
                f"{cr['raw_rows']} raw rows -> {cr['clean_rows']} clean unique rows."
            )
            st.write(f"- **Train / Test Split:** {ds['train_rows']} train (80%) / {ds['test_rows']} test (20%).")
            st.write(f"- **Dropped Redundant/Target-Leaking Columns:** `{cr['dropped_columns']}`")
            st.write(f"- **Missing Values (imputed on training split only):** `{cr['missing_values_before_imputation']}`")
            st.write(f"- **Out-of-Range Values Clipped:** `{cr['out_of_range_fixed']}`")


if __name__ == "__main__":
    main()
