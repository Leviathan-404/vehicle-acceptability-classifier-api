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
