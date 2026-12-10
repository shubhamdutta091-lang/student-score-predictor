# Exam Score & Grade Predictor (B.Tech 3rd-Semester AI/ML Project)

An end-to-end machine learning web application that predicts a student's exam score (0–100) and letter grade from four core academic inputs, visualizes weak areas, and provides personalized study advice.

> **Disclaimer:** The model is trained on a **synthetic dataset** (`seed=42`, clearly labeled in `data/synthetic_student_scores.csv`). Predictions are statistical estimates, **not guaranteed exam results**.

---

## Folder Structure

```text
student score predictor/
├── app.py                         # Streamlit dashboard application
├── web_app.py                     # FastAPI website backend (HTML/CSS/JS + REST API)
├── run_pipeline.py                # Runs data generation -> preprocessing -> training
├── requirements.txt               # Python dependencies
├── web/
│   ├── index.html                 # Website HTML UI
│   ├── styles.css                 # Responsive website styling
│   └── app.js                     # Client-side validation, API calls, Canvas/bar charts
├── config/
│   └── grading_scheme.json        # Editable grade threshold configuration
├── data/
│   └── synthetic_student_scores.csv  # Generated synthetic dataset (1,000 unique rows)
├── models/
│   ├── best_model.joblib          # Saved best scikit-learn pipeline
│   └── model_metrics.json         # Saved evaluation metrics and cleaning report
├── outputs/
│   └── actual_vs_predicted.png    # Actual vs Predicted scatter plot for all 4 models
├── src/
│   ├── __init__.py
│   ├── advisor.py                 # Input validation & personalized study advice
│   ├── data_generator.py          # Synthetic dataset generator (fixed seed = 42)
│   ├── grading.py                 # Editable grading scheme loader & grade mapper
│   ├── preprocessing.py           # Cleaning, validation, 80/20 split, train-only fit pipeline
│   └── train_models.py            # Model training, comparison, plotting, and saving
└── tests/
    └── test_pipeline.py           # Automated unit & integration tests
```

---

## Steps to Run the Project

1. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the ML pipeline (generates synthetic data, trains & compares models, saves plot/model):**
   ```bash
   python run_pipeline.py
   ```

4. **Launch the Website (HTML/CSS/JS + FastAPI):**
   ```bash
   uvicorn web_app:app --reload
   ```
   Then open **http://127.0.0.1:8000** in your browser.

5. **Or launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

6. **Run automated tests:**
   ```bash
   pytest -v
   ```

---

## Model Comparison Results (20% Holdout Test Set, Synthetic Data)

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Mean Baseline | 9.7208 | 11.9582 | -0.0089 |
| **Linear Regression (Best)** | **3.2372** | **4.2388** | **0.8732** |
| Decision Tree | 4.3042 | 5.4814 | 0.7880 |
| Random Forest | 3.5957 | 4.6222 | 0.8493 |

**Why Linear Regression was chosen:**
Linear Regression achieved the lowest MAE (`3.2372`), lowest RMSE (`4.2388`), and highest R² (`0.8732`) on the 20% test split. It generalizes cleanly without overfitting and offers transparent feature weights.

---

## Viva Explanation of Each Module

- `config/grading_scheme.json` & `src/grading.py`: Stores editable score-to-grade thresholds (`O: 90+`, `E: 80 to <90`, `A: 70 to <80`, `B: 60 to <70`, `C: 50 to <60`, `D: 40 to <50`, `F: <40`) and maps any predicted score to its letter grade.
- `src/data_generator.py`: Uses NumPy with a fixed seed (`42`) to synthesize 1,000 unique student records with realistic correlations and Gaussian noise, explicitly tagged as `SYNTHETIC (seed=42)`.
- `src/preprocessing.py`: Removes duplicates, drops redundant/leaking columns (`Student_ID`, `Data_Source`, `Grade`), clips out-of-range values, splits 80/20 into train/test, and wraps `SimpleImputer` + `StandardScaler` inside a scikit-learn `Pipeline` fit **strictly on training data** to avoid data leakage.
- `src/train_models.py`: Trains Linear Regression (main model), Mean Baseline (`DummyRegressor`), Decision Tree, and Random Forest; evaluates them with MAE, RMSE, and R²; saves `outputs/actual_vs_predicted.png` and `models/best_model.joblib`.
- `src/advisor.py`: Validates user inputs and generates prioritized study advice for weak areas (low attendance, low study hours, low assignment scores, or weak previous exam score).
- `app.py`: Interactive Streamlit frontend with input form validation, score/grade output, Matplotlib charts, live editable grading scheme in the sidebar, and model evaluation tab.
- `web_app.py` & `web/`: Standalone website powered by FastAPI + HTML/CSS/JavaScript with REST endpoints (`/api/predict`, `/api/overview`, `/api/grading-scheme`), Canvas benchmark charts, and live grading threshold editing.

---

## Limitations & Future Scope

- **Limitations:** Trained on synthetic data rather than real institutional records; only four quantitative inputs are modeled; cannot account for exam paper difficulty, mental health, or subject-specific complexity; predictions are estimates only.
- **Future Scope:**
  1. **Richer Features:** Include sleep quality, mock-test trends, lab performance, subject difficulty, and LMS quiz activity.
  2. **Advanced Models:** Evaluate regularized regression (Ridge/Lasso), Gradient Boosting (XGBoost/LightGBM), and cross-validated hyperparameter tuning on real college datasets.
  3. **Web / Mobile Deployment:** Deploy as a full-stack web or mobile app with student login and historical progress tracking.
  4. **LMS Integration:** Sync attendance, assignment marks, and quiz scores automatically from Moodle, Canvas, or Google Classroom.
  5. **Personalised AI Study Plans:** Generate weekly topic-by-topic revision schedules tailored to each student's weak subjects and target grade.
