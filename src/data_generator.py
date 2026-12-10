"""
Synthetic dataset generator for the Exam Score & Grade Predictor.

Generates 1,000 unique synthetic student records with realistic academic
relationships and Gaussian noise using a fixed random seed (42).
A small number of missing values, out-of-range entries, and duplicate rows
are intentionally added to the raw CSV so the preprocessing pipeline can
demonstrate data cleaning end to end.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.grading import assign_grade

RANDOM_SEED = 42
DEFAULT_NUM_RECORDS = 1000
DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "synthetic_student_scores.csv"


def generate_synthetic_dataset(
    num_records: int = DEFAULT_NUM_RECORDS,
    random_seed: int = RANDOM_SEED,
    output_path: Path | str = DEFAULT_DATA_PATH,
    include_raw_noise_issues: bool = True,
) -> pd.DataFrame:
    """
    Generate synthetic student performance records and save them to CSV.

    Inputs:
        - Study_Hours (hours/day)
        - Previous_Exam_Score (0-100)
        - Attendance (0-100%)
        - Assignment_Score (0-100)
    Target:
        - Exam_Score (0-100)
    Derived (NOT an input feature):
        - Grade
    Metadata / Redundant columns:
        - Student_ID
        - Data_Source (explicitly labeled as synthetic)
    """
    rng = np.random.default_rng(random_seed)

    # Generate realistic correlated student features
    study_hours = np.clip(rng.normal(loc=4.5, scale=1.9, size=num_records), 0.5, 10.0)
    previous_exam = np.clip(rng.normal(loc=67.0, scale=14.0, size=num_records), 20.0, 98.0)

    # Students who study more tend to attend more classes and score higher on assignments
    attendance = np.clip(
        68.0 + 2.4 * study_hours + rng.normal(loc=0.0, scale=9.5, size=num_records),
        35.0,
        100.0,
    )
    assignment_score = np.clip(
        0.55 * previous_exam + 2.1 * study_hours + 20.0 + rng.normal(loc=0.0, scale=8.0, size=num_records),
        20.0,
        100.0,
    )

    # Realistic linear exam score relationship + random noise
    noise = rng.normal(loc=0.0, scale=4.2, size=num_records)
    raw_exam_score = (
        0.42 * previous_exam
        + 2.80 * study_hours
        + 0.16 * attendance
        + 0.24 * assignment_score
        - 7.5
        + noise
    )
    exam_score = np.clip(raw_exam_score, 0.0, 100.0)

    # Round values for readability
    study_hours = np.round(study_hours, 1)
    previous_exam = np.round(previous_exam, 1)
    attendance = np.round(attendance, 1)
    assignment_score = np.round(assignment_score, 1)
    exam_score = np.round(exam_score, 1)

    df = pd.DataFrame(
        {
            "Student_ID": [f"SYN-{i + 1:04d}" for i in range(num_records)],
            "Study_Hours": study_hours,
            "Previous_Exam_Score": previous_exam,
            "Attendance": attendance,
            "Assignment_Score": assignment_score,
            "Exam_Score": exam_score,
            "Grade": [assign_grade(score) for score in exam_score],
            "Data_Source": f"SYNTHETIC (seed={random_seed})",
        }
    )

    if include_raw_noise_issues and num_records >= 50:
        # Inject a few realistic data-quality issues for preprocessing to clean
        missing_indices = rng.choice(num_records, size=12, replace=False)
        df.loc[missing_indices[0:3], "Study_Hours"] = np.nan
        df.loc[missing_indices[3:6], "Previous_Exam_Score"] = np.nan
        df.loc[missing_indices[6:9], "Attendance"] = np.nan
        df.loc[missing_indices[9:12], "Assignment_Score"] = np.nan

        # Inject a few realistic boundary typo out-of-range values
        df.loc[df["Attendance"].idxmax(), "Attendance"] = 105.0
        df.loc[df["Assignment_Score"].idxmin(), "Assignment_Score"] = -4.0
        df.loc[df["Study_Hours"].idxmin(), "Study_Hours"] = -2.0
        df.loc[df["Previous_Exam_Score"].idxmax(), "Previous_Exam_Score"] = 104.0

        # Append 5 duplicate rows (after deduplication, 1,000 unique records remain)
        duplicates = df.iloc[[10, 20, 30, 40, 50]].copy()
        df = pd.concat([df, duplicates], ignore_index=True)

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, index=False)

    print(
        f"[Data Generator] Saved {len(df)} synthetic rows "
        f"(seed={random_seed}, clearly labeled as SYNTHETIC) to {output_file}"
    )
    return df


if __name__ == "__main__":
    generate_synthetic_dataset()
