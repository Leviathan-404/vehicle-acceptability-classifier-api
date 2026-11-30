[![CI](https://github.com/Leviathan-404/vehicle-acceptability-classifier-api/actions/workflows/ci.yml/badge.svg)](https://github.com/Leviathan-404/vehicle-acceptability-classifier-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Production-ready FastAPI inference service that predicts vehicle acceptability (`unacc`, `acc`, `good`, `vgood`) using a serialized scikit-learn pipeline (`OrdinalEncoder` + classifier), strict Pydantic schema validation, automated `pytest` coverage, Docker support, and GitHub Actions CI.

---

## Project Structure

```text
vehicle-acceptability-classifier-api/
├── .github/
│   └── workflows/
│       └── ci.yml          # Automated pytest & coverage workflow
├── app/                    # FastAPI application, schemas, and inference logic
├── model/                  # Serialized scikit-learn pipeline (.joblib)
├── tests/                  # Pytest unit & endpoint tests (TestClient + monkeypatch)
├── Dockerfile              # Container build configuration
├── requirements.txt        # Pinned Python dependencies
└── README.md
```
## API Endpoints
GET /health
Verifies service availability and confirms whether the model artifact is loaded.

Response (200 OK):

JSON
{
  "status": "healthy",
  "model_loaded": true
}

POST /predict
Accepts categorical vehicle attributes, validates input schemas via Pydantic, and returns the predicted acceptability class.

Request Body:

JSON
{
  "buying": "vhigh",
  "maint": "med",
  "doors": "4",
  "persons": "4",
  "lug_boot": "big",
  "safety": "high"
}

Response (200 OK):

JSON
{
  "prediction": "acc"
}

# Local Setup
Clone the repository:

Bash
git clone [https://github.com/Leviathan-404/vehicle-acceptability-classifier-api.git](https://github.com/Leviathan-404/vehicle-acceptability-classifier-api.git)
cd vehicle-acceptability-classifier-api

# Create and activate a virtual environment:

Bash
python -m venv .venv
# Windows (Git Bash)
source .venv/Scripts/activate
# macOS / Linux
source .venv/bin/activate

# Install dependencies:

Bash
pip install -r requirements.txt
Start the API server:

Bash
uvicorn app.main:app --reload
Interactive Swagger documentation is available at http://127.0.0.1:8000/docs.

# Running Tests
Execute the test suite with line-by-line coverage reporting:

Bash
python -m pytest --cov=. --cov-report=term-missing -vv
# Docker
Build and run the containerized service locally:

# Bash
### docker build -t vehicle-acceptability-api .
### docker run -p 8000:8000 vehicle-acceptability-api

# License
This project is licensed under the MIT License.


### Push the `README.md` to GitHub
Once you save `README.md` inside your local folder, push it via Git Bash:

```bash
cd "$USERPROFILE/Desktop/car sale prediction api"
git add README.md
git commit -m "Add project README with setup, API docs, and CI badge"
git push origin main
