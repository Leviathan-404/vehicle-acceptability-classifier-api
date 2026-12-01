[![CI](https://github.com/Leviathan-404/vehicle-acceptability-classifier-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Leviathan-404/vehicle-acceptability-classifier-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

# Vehicle Acceptability Classifier API

Production-grade FastAPI service for predicting vehicle acceptability (`unacc`, `acc`, `good`, `vgood`) from categorical vehicle attributes, backed by automated testing, Docker containerization, and GitHub Actions CI/CD.

## Architecture & Project Structure

The codebase separates model training, inference, request/response schemas, and HTTP routing into modular components:

```text
vehicle-acceptability-classifier-api/
├── .github/workflows/       # GitHub Actions CI/CD pipeline
├── models/                  # Serialized trained model pipeline
├── src/
│   ├── config.py            # Paths and configuration settings
│   ├── predicting.py        # Pipeline loading and inference logic
│   ├── schemas.py           # Pydantic request/response schemas
│   └── training.py          # Model training and evaluation workflow
├── tests/
│   ├── test_api.py          # FastAPI endpoint and lifespan integration tests
│   └── test_predicting.py   # Unit tests for prediction logic
├── main.py                  # FastAPI application entrypoint
├── Dockerfile               # Container definition for Uvicorn serving
├── .dockerignore            # Build context exclusions
├── Makefile                 # Local automation and test coverage targets
└── requirements.txt         # Runtime dependencies
```

## Model Comparison

Models were evaluated on a held-out test split of **346 samples** (`unacc`: 235, `acc`: 83, `vgood`: 17, `good`: 11). Because the target classes are imbalanced, **Macro F1** and **Balanced Accuracy** were prioritized alongside overall accuracy.

| Model | Accuracy | Macro F1 | Balanced Accuracy | Minority Class Performance (`good` / `vgood`) |
| :--- | :---: | :---: | :---: | :--- |
| **Logistic Regression** | 0.93 | 0.8777 | 0.9110 | `good`: F1 `0.74` (precision `0.62`, recall `0.91`) · `vgood`: F1 `0.94` |
| **XGBoost** | 0.98 | 0.9217 | 0.9555 | `good`: F1 `0.81` (precision `0.69`, recall `1.00`) · `vgood`: F1 `0.91` |
| **Neural Network** | **0.98** | **0.9499** | **0.9642** | `good`: F1 `0.92` (precision `0.85`, recall `1.00`) · `vgood`: F1 `0.94` |

### Detailed Classification Metrics (Test Set, $N = 346$)

* **Neural Network (Selected):**
  * `unacc` ($n=235$): Precision `0.98` | Recall `1.00` | F1 `0.99`
  * `acc` ($n=83$): Precision `0.99` | Recall `0.92` | F1 `0.95`
  * `good` ($n=11$): Precision `0.85` | Recall `1.00` | F1 `0.92`
  * `vgood` ($n=17$): Precision `0.94` | Recall `0.94` | F1 `0.94`
* **XGBoost:**
  * `unacc` ($n=235$): Precision `1.00` | Recall `1.00` | F1 `1.00`
  * `acc` ($n=83$): Precision `0.99` | Recall `0.94` | F1 `0.96`
  * `good` ($n=11$): Precision `0.69` | Recall `1.00` | F1 `0.81`
  * `vgood` ($n=17$): Precision `0.94` | Recall `0.88` | F1 `0.91`
* **Logistic Regression (Baseline):**
  * `unacc` ($n=235$): Precision `0.96` | Recall `0.97` | F1 `0.97`
  * `acc` ($n=83$): Precision `0.91` | Recall `0.82` | F1 `0.86`
  * `good` ($n=11$): Precision `0.62` | Recall `0.91` | F1 `0.74`
  * `vgood` ($n=17$): Precision `0.94` | Recall `0.94` | F1 `0.94`

## Engineering Decisions & Trade-offs

* **Why Neural Network was selected over XGBoost and Logistic Regression:** While XGBoost matched the Neural Network on overall accuracy (`0.98`), the Neural Network achieved the strongest Macro F1 (`0.9499`) and Balanced Accuracy (`0.9642`). Specifically, it improved precision on the smallest class (`good`, $n=11$) from `0.69` to `0.85` without sacrificing `1.00` recall, while holding `0.94` F1 on `vgood`.
* **Why Logistic Regression was used as the baseline:** It provided a fast, interpretable linear benchmark (`0.93` accuracy, `0.8777` Macro F1) to verify the preprocessing and evaluation pipeline and confirm that non-linear decision boundaries meaningfully improved minority-class separation.
* **Why heavy deep-learning frameworks and model ensembles were avoided:** Given the compact tabular feature space and 346-sample test set, a lightweight Neural Network pipeline captured non-linear feature interactions without adding multi-gigabyte container dependencies, slow cold starts, or ensemble inference overhead.
* **Why FastAPI with `lifespan` state management:** Loading the serialized pipeline once during application startup (`app.state`) avoids reloading model artifacts on every HTTP request and keeps prediction latency low.
* **Why `python:3.12-slim` and `.dockerignore`:** Using a slim base image, installing dependencies before copying application code, and excluding local virtual environments, caches, and test artifacts keeps Docker builds fast and image sizes lean.

## Local Setup & Testing

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash)

# 2. Install dependencies
pip install --no-cache-dir -r requirements.txt

# 3. Run unit and integration tests
pytest
```

### Run the API Locally

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Docker Usage

Build and run the containerized service:

```bash
docker build -t vehicle-acceptability-api .
docker run -d -p 8000:8000 --name vehicle-api vehicle-acceptability-api
```

### Example Inference Request

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "buying": "vhigh",
    "maint": "med",
    "doors": "4",
    "persons": "4",
    "lug_boot": "big",
    "safety": "high"
  }'
```

**Example Response:**

```json
{
  "prediction": "acc"
}
```

### Cleanup

Stop and remove the running container when finished:

```bash
docker rm -f vehicle-api
```

## CI/CD

Automated workflows in `.github/workflows/` run `pytest` on pushes and pull requests to catch regressions before changes are merged."acc"
}
CleanupStop and remove the running container when finished:docker rm -f vehicle-api
CI/CDAutomated workflows in .github/workflows/ run pytest on pushes and pull requests to catch regressions before changes are merged.
