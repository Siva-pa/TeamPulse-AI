# 🧠 TeamPulse AI

**AI-Powered Team Collaboration, Burnout & Conflict Prediction using Artificial Neural Networks**

TeamPulse AI is an enterprise-grade decision-support system that learns workplace
collaboration patterns from real activity signals — communication, workload, delivery
cadence, and feedback — and uses a multi-output Artificial Neural Network to predict
six simultaneous outcomes for any employee or team:

| Prediction | Type |
|---|---|
| 🔥 Team Conflict Probability | Binary classification |
| 😩 Employee Burnout Risk | Regression (0–100) |
| 📉 Delivery Delay Probability | Binary classification |
| 🤝 Collaboration Health Score | Regression (0–100) |
| 📈 Productivity Score | Regression (0–100) |
| 🙂 Team Morale Score | Regression (0–100) |

Unlike sentiment-only tools, TeamPulse AI combines communication metadata, delivery
telemetry (commits, Jira updates, code reviews), workload signals, and feedback scores
into a single shared-trunk neural network with six task-specific output heads.

---

## Table of Contents

1. [Features](#features)
2. [Folder Structure](#folder-structure)
3. [Installation](#installation)
4. [Usage](#usage)
5. [Model Architecture](#model-architecture)
6. [Current Model Performance](#current-model-performance)
7. [API Documentation](#api-documentation)
8. [Testing](#testing)
9. [Future Enhancements](#future-enhancements)
10. [License](#license)

---

## Features

- **Synthetic enterprise dataset generator** — 52,000 realistic employee-activity
  records built from correlated latent factors (workload pressure, manager quality,
  team health, personal resilience), including injected missing values and outliers.
- **Full preprocessing pipeline** — missing-value imputation, IQR outlier capping,
  one-hot encoding, standard scaling, and correlation analysis.
- **Advanced feature engineering** — Communication Efficiency, Burnout Index, Team
  Collaboration Ratio, Task Pressure, Manager Influence Score, Weekend Stress Score,
  Productivity Trend, and Conflict Risk Score.
- **Multi-output Deep ANN** (TensorFlow/Keras) — a shared trunk feeding six
  prediction heads, trained with early stopping, LR scheduling, and checkpointing.
- **Explainable AI** — SHAP feature importance, summary/beeswarm, waterfall,
  decision, and force plots for any prediction head.
- **Dynamic recommendation engine** — rule-based, personalized action items that
  scale to any combination of risk factors (not hard-coded per employee).
- **10-page Streamlit dashboard** — Dashboard, Dataset Explorer, EDA, Train Model,
  Predictions (single + batch), Team Analytics (with a collaboration network graph),
  Explain AI, Reports, Settings, and About.
- **FastAPI REST service** — `/predict`, `/predict/batch`, `/train`, `/evaluate`,
  `/explain`, `/health`, `/history/predictions`, with interactive Swagger docs.
- **SQLite persistence** — every prediction, training run, and generated report is
  logged for history and audit purposes.
- **Automated PDF reports** — per-employee report with a risk radar chart, score
  table, prioritized recommendations, and (optionally) an embedded SHAP explanation.
- **Unit + integration tests** — 30 tests across preprocessing, feature engineering,
  the recommendation engine, the database layer, and the end-to-end prediction path.

---

## Folder Structure

```text
TeamPulseAI/
│
├── app.py                     # Streamlit dashboard (10 pages)
├── requirements.txt
├── README.md
├── .gitignore
├── LICENSE
│
├── data/
│   ├── synthetic_dataset.csv      # 52,000-row generated dataset
│   └── processed_dataset.csv      # Cleaned + engineered + encoded + scaled
│
├── notebooks/
│   ├── EDA.ipynb                  # Exploratory data analysis walkthrough
│   └── Model_Training.ipynb       # Step-by-step training walkthrough
│
├── src/
│   ├── data_generator.py          # Synthetic dataset generator
│   ├── preprocessing.py           # Cleaning, encoding, scaling, splitting
│   ├── feature_engineering.py     # 8 engineered features
│   ├── train.py                   # ANN architecture + training loop
│   ├── evaluate.py                # Metrics, ROC, confusion matrices
│   ├── predict.py                 # End-to-end inference (single + batch)
│   ├── explainability.py          # SHAP explanations
│   ├── recommendation_engine.py   # Dynamic recommendations
│   ├── visualization.py           # Plotly chart builders for the dashboard
│   ├── database.py                # SQLAlchemy models + CRUD
│   ├── pdf_report.py              # PDF report generation
│   ├── api.py                     # FastAPI REST service
│   └── utils.py                   # Logging, paths, shared helpers
│
├── models/
│   ├── ann_model.keras
│   ├── scaler.pkl
│   ├── encoder.pkl
│   └── feature_columns.json
│
├── database/
│   └── teampulse.db
│
├── reports/
│   ├── training_history.png, roc_curves.png, confusion_matrices.png
│   ├── evaluation_report.json
│   └── explainability/            # SHAP plots per prediction head
│
├── tests/
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_recommendation_engine.py
│   ├── test_predict.py
│   └── test_database.py
│
└── assets/
```

---

## Installation

Requires **Python 3.12**.

```bash
git clone <this-repo> TeamPulseAI
cd TeamPulseAI

python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Generate the dataset and train the model (first run)

```bash
python -m src.data_generator     # generates data/synthetic_dataset.csv (52,000 rows)
python -m src.preprocessing      # cleans, engineers features, saves scaler/encoder
python -m src.train               # trains the ANN, saves models/ann_model.keras
python -m src.evaluate            # generates the evaluation report + plots
python -m src.explainability      # generates SHAP plots for "burnout_level"
python -m src.database            # initializes database/teampulse.db
```

> `src.train` runs preprocessing internally, so `python -m src.train` alone is
> enough to go from a fresh dataset to a trained model.

---

## Usage

### Streamlit Dashboard

```bash
streamlit run app.py
```
Opens at `http://localhost:8501`. Use **Settings** to (re)generate the dataset if
`data/synthetic_dataset.csv` doesn't exist yet, then **Train Model** to train the ANN
directly from the UI.

### FastAPI Service

```bash
uvicorn src.api:app --reload --port 8000
```
Interactive docs at `http://localhost:8000/docs`.

### Command-line predictions

```bash
python -m src.predict
```
Runs a sample prediction for a hypothetical overloaded engineer and prints the result.

---

## Model Architecture

A single shared-trunk, multi-output Keras functional-API model:

```text
Input (35 features)
   │
Dense(256, relu) ──► BatchNormalization ──► Dropout(0.30)
   │
Dense(128, relu) ──► Dense(64, relu) ──► Dropout(0.20)
   │
Dense(32, relu) ──► Dense(16, relu)  [shared representation]
   │
   ├── Dense(1, sigmoid) → conflict_label
   ├── Dense(1, sigmoid) → delivery_delay
   ├── Dense(1, sigmoid) → burnout_level        (× 100 at inference)
   ├── Dense(1, sigmoid) → morale_score         (× 100 at inference)
   ├── Dense(1, sigmoid) → productivity_score   (× 100 at inference)
   └── Dense(1, sigmoid) → collaboration_score  (× 100 at inference)
```

- **Optimizer**: Adam (lr=1e-3, reduced on plateau)
- **Losses**: binary cross-entropy for classification heads, MSE for regression heads
- **Callbacks**: `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`
- Regression heads use a sigmoid output over targets pre-scaled to `[0, 1]`, which
  keeps every prediction naturally bounded to a valid 0–100 score.

---

## Current Model Performance

From the bundled `reports/evaluation_report.json` (held-out 20% test split, 10,400 rows):

| Head | Metric | Value |
|---|---|---|
| Conflict Probability | AUC | 0.74 |
| Delivery Delay Probability | AUC | 0.64 |
| Burnout Level | MAE / R² | 9.9 / 0.39 |
| Morale Score | MAE / R² | 8.5 / 0.38 |
| Productivity Score | MAE / R² | 8.0 / 0.37 |
| Collaboration Score | MAE / R² | 9.1 / 0.10 |

**Known limitation**: at the default 0.5 decision threshold, recall on the two binary
heads is low because conflict (11%) and delivery delay (7%) are naturally rare events
in the synthetic data. For production use, tune the decision threshold (e.g. via a
precision-recall curve) rather than using 0.5, or apply class weighting during
training — both are natural next steps and don't require architectural changes.

Re-run `python -m src.evaluate` any time after retraining to refresh these numbers.

---

## API Documentation

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service + model availability check |
| POST | `/predict` | Predict for one employee record |
| POST | `/predict/batch` | Predict for a list of employee records |
| POST | `/train` | Trigger a full retraining run (`epochs`, `batch_size`) |
| POST | `/evaluate` | Evaluate the currently saved model |
| POST | `/explain` | Generate SHAP plots for a given `target` head |
| GET | `/history/predictions` | Recent stored predictions |
| GET | `/docs` | Interactive Swagger UI |

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "department": "Engineering", "team_size": 8, "daily_messages": 55,
    "positive_sentiment": 0.35, "negative_sentiment": 0.55, "meeting_hours": 9.5,
    "working_hours": 11.2, "weekend_work": 3, "response_time": 80,
    "commit_frequency": 3, "jira_updates": 4, "code_reviews": 2,
    "reopened_tasks": 5, "task_completion_rate": 0.58, "stress_index": 78,
    "communication_score": 40, "manager_feedback": 4.5, "peer_feedback": 5.0
  }'
```

---

## Testing

```bash
pytest tests/ -v
```

30 tests covering preprocessing, feature engineering, the recommendation engine, the
SQLite persistence layer, and the end-to-end prediction pipeline (the latter are
skipped automatically if a trained model isn't present yet).

---

## Screenshots

_Add screenshots of the Dashboard, Predictions, and Explain AI pages here once you've
run the app locally — e.g. `assets/dashboard.png`, `assets/predictions.png`._

---

## Future Enhancements

- Threshold tuning / class-weighted loss for the conflict and delivery-delay heads
- Time-series tracking of an employee's scores over multiple reporting periods
- Slack/Teams integration for automated risk alerts
- Role-based access control and manager-vs-HR views in the dashboard
- A/B testing framework for evaluating intervention effectiveness
- Migration path to a managed database (PostgreSQL) for multi-tenant deployments

---

## License

Released under the [MIT License](LICENSE).

---

*TeamPulse AI predictions are model-derived estimates intended to support — not
replace — human judgement in people-management decisions.*
