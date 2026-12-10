"""
Data preprocessing module for the Exam Score & Grade Predictor.

Responsibilities:
1. Load dataset and inspect/coerce numeric data types.
2. Remove duplicate rows and redundant/target-leaking columns (including Grade).
3. Correct out-of-range values using domain bounds.
4. Split into 80% training and 20% test sets.
5. Build a scikit-learn preprocessing Pipeline (imputer + scaler) that is
   fitted strictly on the training data only to prevent data leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: list[str] = [
    "Study_Hours",
    "Previous_Exam_Score",
    "Attendance",
    "Assignment_Score",
]
TARGET_COLUMN: str = "Exam_Score"
REDUNDANT_COLUMNS: list[str] = ["Student_ID", "Data_Source", "Grade"]

FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "Study_Hours": (0.0, 16.0),
    "Previous_Exam_Score": (0.0, 100.0),
    "Attendance": (0.0, 100.0),
    "Assignment_Score": (0.0, 100.0),
    "Exam_Score": (0.0, 100.0),
}


@dataclass
class CleaningReport:
    """Summary of preprocessing actions performed before train/test split."""

    raw_rows: int
    duplicates_removed: int
    dropped_columns: list[str]
    missing_values_before_imputation: dict[str, int]
    out_of_range_fixed: dict[str, int]
    missing_target_rows_dropped: int
    clean_rows: int


def load_dataset(csv_path: Path | str) -> pd.DataFrame:
    """Load the student dataset from a CSV file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningReport]:
    """
    Clean raw student records without leaking training statistics.

    Note: Missing feature values (NaN) are intentionally left intact here so
    that SimpleImputer fits strictly on the training split later.
    """
    cleaned = df.copy()
    raw_rows = len(cleaned)

    # 1. Remove exact duplicate rows
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(cleaned)

    # 2. Remove redundant columns and Grade (Grade must NOT be an input feature)
    cols_to_drop = [col for col in REDUNDANT_COLUMNS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    # Keep only expected feature columns and target column
    required_cols = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_required = [col for col in required_cols if col not in cleaned.columns]
    if missing_required:
        raise ValueError(f"Missing required columns in dataset: {missing_required}")

    cleaned = cleaned[required_cols].copy()

    # 3. Check and coerce data types to numeric
    for col in required_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # 4. Drop rows where the target Exam_Score is missing
    before_target_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    missing_target_rows_dropped = before_target_drop - len(cleaned)

    # 5. Count missing feature values (to be imputed on training set only)
    missing_counts = {
        col: int(cleaned[col].isna().sum()) for col in FEATURE_COLUMNS
    }

    # 6. Handle out-of-range values by clipping to valid domain bounds
    out_of_range_fixed: dict[str, int] = {}
    for col, (low, high) in FEATURE_BOUNDS.items():
        invalid_mask = cleaned[col].notna() & ((cleaned[col] < low) | (cleaned[col] > high))
        out_of_range_fixed[col] = int(invalid_mask.sum())
        cleaned[col] = cleaned[col].clip(lower=low, upper=high)

    report = CleaningReport(
        raw_rows=raw_rows,
        duplicates_removed=duplicates_removed,
        dropped_columns=cols_to_drop,
        missing_values_before_imputation=missing_counts,
        out_of_range_fixed=out_of_range_fixed,
        missing_target_rows_dropped=missing_target_rows_dropped,
        clean_rows=len(cleaned),
    )
    return cleaned, report


def split_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split cleaned dataset into 80% training and 20% test sets."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_preprocessor(scale_features: bool = True) -> Pipeline:
    """
    Build a preprocessing pipeline fitted strictly on training data.

    Uses median imputation for missing feature values and optional
    StandardScaler for feature scaling.
    """
    steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_features:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)
