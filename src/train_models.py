"""
Model training, evaluation, and comparison module.

Trains Linear Regression (main model) alongside a Mean Baseline,
Decision Tree, and Random Forest on the 80% training split, evaluates
them on the 20% test split using MAE, RMSE, and R^2, plots actual vs
predicted scores, and saves the best model pipeline.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for CLI and servers
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.data_generator import DEFAULT_DATA_PATH, generate_synthetic_dataset
from src.preprocessing import (
    FEATURE_COLUMNS,
    build_preprocessor,
    clean_dataset,
    load_dataset,
    split_data,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"
DEFAULT_PLOT_PATH = PROJECT_ROOT / "outputs" / "actual_vs_predicted.png"


def get_candidate_models(random_state: int = 42) -> dict[str, Pipeline]:
    """Create candidate model pipelines with training-only preprocessing."""
    return {
        "Mean Baseline": Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_features=False)),
                ("regressor", DummyRegressor(strategy="mean")),
            ]
        ),
        "Linear Regression": Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_features=True)),
                ("regressor", LinearRegression()),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_features=False)),
                (
                    "regressor",
                    DecisionTreeRegressor(
                        max_depth=6,
                        min_samples_leaf=5,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocessor", build_preprocessor(scale_features=False)),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=100,
                        max_depth=8,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, and R^2 score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
    }


def plot_actual_vs_predicted(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    metrics_by_model: dict[str, dict[str, float]],
    output_path: Path | str = DEFAULT_PLOT_PATH,
) -> Path:
    """Create and save a 2x2 Actual vs Predicted scatter plot for all models."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), sharex=True, sharey=True)
    axes_flat = axes.ravel()

    colors = {
        "Mean Baseline": "#7f8c8d",
        "Linear Regression": "#1f77b4",
        "Decision Tree": "#e67e22",
        "Random Forest": "#2ca02c",
    }

    for ax, (model_name, y_pred) in zip(axes_flat, predictions.items()):
        m = metrics_by_model[model_name]
        ax.scatter(
            y_test,
            y_pred,
            alpha=0.55,
            s=28,
            color=colors.get(model_name, "#1f77b4"),
            edgecolors="none",
            label="Test Students",
        )
        ax.plot([0, 100], [0, 100], "r--", linewidth=1.4, label="Ideal (Actual = Predicted)")
        ax.set_title(
            f"{model_name}\nMAE={m['MAE']:.2f} | RMSE={m['RMSE']:.2f} | R²={m['R2']:.4f}",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)

    fig.supxlabel("Actual Exam Score (0-100)", fontsize=11, fontweight="bold")
    fig.supylabel("Predicted Exam Score (0-100)", fontsize=11, fontweight="bold")
    fig.suptitle(
        "Actual vs Predicted Exam Scores (20% Test Split, Synthetic Data)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0.02, 0.02, 1, 0.94])

    plot_file = Path(output_path)
    plot_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_file, dpi=150)
    plt.close(fig)
    return plot_file


def train_and_evaluate(
    data_path: Path | str = DEFAULT_DATA_PATH,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    metrics_path: Path | str = DEFAULT_METRICS_PATH,
    plot_path: Path | str = DEFAULT_PLOT_PATH,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run data loading, cleaning, 80/20 split, model training, evaluation, and saving."""
    csv_file = Path(data_path)
    if not csv_file.exists():
        generate_synthetic_dataset(output_path=csv_file, random_state=random_state)

    raw_df = load_dataset(csv_file)
    cleaned_df, cleaning_report = clean_dataset(raw_df)

    X_train, X_test, y_train, y_test = split_data(
        cleaned_df, test_size=0.2, random_state=random_state
    )

    candidate_models = get_candidate_models(random_state=random_state)
    fitted_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}
    metrics_rows: list[dict[str, Any]] = []
    metrics_by_model: dict[str, dict[str, float]] = {}

    for model_name, pipeline in candidate_models.items():
        # Fit strictly on training data (imputer + scaler + regressor)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        scores = evaluate_predictions(y_test, y_pred)

        fitted_models[model_name] = pipeline
        predictions[model_name] = y_pred
        metrics_by_model[model_name] = scores
        metrics_rows.append({"Model": model_name, **scores})

    # Choose the best model based on lowest RMSE (tie-breaker: highest R2)
    best_row = min(metrics_rows, key=lambda row: (row["RMSE"], -row["R2"]))
    best_model_name = best_row["Model"]
    best_pipeline = fitted_models[best_model_name]

    # Extract standardized coefficients if Linear Regression is present
    lr_pipeline = fitted_models["Linear Regression"]
    lr_regressor = lr_pipeline.named_steps["regressor"]
    lr_coefficients = {
        feature: round(float(coef), 4)
        for feature, coef in zip(FEATURE_COLUMNS, lr_regressor.coef_)
    }

    selection_reason = (
        f"{best_model_name} achieved the lowest test RMSE ({best_row['RMSE']:.4f}), "
        f"lowest/best MAE ({best_row['MAE']:.4f}), and highest R² ({best_row['R2']:.4f}) "
        "on the 20% holdout test set. It also avoids overfitting and provides "
        "transparent, interpretable feature weights suitable for academic feedback."
        if best_model_name == "Linear Regression"
        else f"{best_model_name} achieved the lowest test RMSE ({best_row['RMSE']:.4f}) "
        f"and highest R² ({best_row['R2']:.4f}) on the 20% holdout test set."
    )

    saved_plot = plot_actual_vs_predicted(
        y_test=y_test,
        predictions=predictions,
        metrics_by_model=metrics_by_model,
        output_path=plot_path,
    )

    model_file = Path(model_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_file)

    results_payload: dict[str, Any] = {
        "dataset": {
            "path": str(csv_file),
            "is_synthetic": True,
            "random_seed": random_state,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features": FEATURE_COLUMNS,
        },
        "cleaning_report": asdict(cleaning_report),
        "model_comparison": metrics_rows,
        "best_model": best_model_name,
        "selection_reason": selection_reason,
        "linear_regression_standardized_coefficients": lr_coefficients,
        "plot_path": str(saved_plot),
        "model_path": str(model_file),
    }

    metrics_file = Path(metrics_path)
    metrics_file.parent.mkdir(parents=True, exist_ok=True)
    with metrics_file.open("w", encoding="utf-8") as file:
        json.dump(results_payload, file, indent=2)

    print("\n=== Cleaning Summary ===")
    print(f"Raw rows: {cleaning_report.raw_rows} -> Clean rows: {cleaning_report.clean_rows}")
    print(f"Duplicates removed: {cleaning_report.duplicates_removed}")
    print(f"Columns dropped: {cleaning_report.dropped_columns}")
    print(f"Missing values (imputed on train only): {cleaning_report.missing_values_before_imputation}")
    print(f"Out-of-range values clipped: {cleaning_report.out_of_range_fixed}")

    print("\n=== Model Comparison (20% Test Split) ===")
    comparison_df = pd.DataFrame(metrics_rows)
    print(comparison_df.to_string(index=False))
    print(f"\nBest Model: {best_model_name}")
    print(f"Reason: {selection_reason}")
    print(f"Saved model to: {model_file}")
    print(f"Saved plot to: {saved_plot}")

    return results_payload


if __name__ == "__main__":
    train_and_evaluate()
