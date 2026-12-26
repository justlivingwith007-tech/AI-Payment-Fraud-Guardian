# AI Payment Fraud Guardian

**End-to-end machine learning fraud detection | FastAPI | Streamlit | Docker | GitHub Actions**

An educational machine learning application for scoring credit-card transactions using a **Random Forest classifier**. It covers data preparation, model comparison, threshold selection, model evaluation, API-based inference and an interactive CSV dashboard. The engineering workflow includes automated tests, code-quality checks, a reproducible Docker Compose setup and GitHub Actions continuous integration (CI).

> **Educational and portfolio demonstration only.** This is **not a production payment-fraud decision system** and must not be used to approve, reject or block real transactions.

**Python:** 3.11 | **Model:** scikit-learn Random Forest | **API:** FastAPI | **UI:** Streamlit

## At a glance

| Area | Result / implementation |
| --- | --- |
| Validation PR-AUC | **0.8646** (selected Random Forest) |
| Held-out test PR-AUC | **0.7711** |
| Held-out test ROC-AUC | **0.9609** |
| Held-out test precision / recall | **0.8816 / 0.7053** |
| Held-out test F1-score | **0.7836** |
| Selected classification threshold | **0.624495** (62.45%) |
| Automated tests | **14 passing** (latest locally verified run) |
| API endpoints | `GET /health`, `GET /ready`, `POST /predict` |
| Containers | FastAPI and Streamlit orchestrated with Docker Compose |
| CI | GitHub Actions: install, Ruff, Pytest, Compose validation and Docker build |

The model-performance numbers come from the project's historical held-out evaluation. They do not establish prospective, live-data or general-population performance.

## Try the application with Docker

**Requirements:** Git, Docker Desktop with Linux containers and Docker Compose. To train a model locally, also install Python 3.11 and obtain the dataset described below.

**1. Clone the repository.** The engineering enhancements are on `feat/phase1-engineering` until that branch is merged into `main`.

```powershell
git clone https://github.com/justlivingwith007-tech/AI-Payment-Fraud-Guardian.git
cd AI-Payment-Fraud-Guardian
git switch feat/phase1-engineering
```

**2. Provide a trusted trained model.** Docker Compose mounts the local `models/` folder into the API container, read-only. Make sure this file exists before starting:

```text
models/fraud_model.joblib
```

The model file is **not bundled in the Docker image or included in Git**. To generate it yourself, follow [Training and evaluation](#training-and-evaluation). Load Joblib artifacts only from trusted sources.

**3. Build and start the services.**

```powershell
docker compose up --build -d
docker compose ps
```

**4. Open the application.**

| Service | URL |
| --- | --- |
| Streamlit dashboard | http://localhost:8501 |
| FastAPI interactive documentation | http://localhost:8000/docs |
| Liveness check | http://localhost:8000/health |
| Model readiness check | http://localhost:8000/ready |

In Docker, Streamlit connects to the API using `API_BASE_URL=http://api:8000`, the internal Compose service address. When running Streamlit directly on your computer, the default is `http://127.0.0.1:8000`.

**5. Upload a CSV.** The dashboard accepts one or more rows containing the 30 numerical input columns `Time`, `V1`-`V28` and `Amount`. The `Class` label is **not** sent to the API. Select a row and click **Predict fraud risk**.

To create a synthetic file for an **integration smoke test** (not a realistic fraud example), after installing local Python dependencies:

```powershell
python -c "import pandas as pd; from src.preprocess import FEATURES; row = {f: 0.0 for f in FEATURES}; row['Amount'] = 100.0; pd.DataFrame([row]).to_csv('data/docker_smoke_test.csv', index=False); print('Created data/docker_smoke_test.csv')"
```

Upload `data/docker_smoke_test.csv` through the browser. Synthetic inputs can verify the software path, **not** predictive accuracy or real-world transaction safety.

**6. Inspect logs or stop the application.**

```powershell
docker compose logs --tail=50
docker compose down
```

### Readiness and error handling

- `GET /health` is a liveness check: it indicates that the API service is running.
- `GET /ready` checks whether the inference model and required metadata are available and valid; it returns `503` when the model is unavailable or invalid.
- `POST /predict` scores one transaction; invalid inputs are rejected with `422`, and an unavailable model is reported with `503`.
- Prediction responses include `fraud_probability`, `is_flagged`, `threshold`, `risk_level` and `model_name`.

See `/docs` for the current request schema and interactive examples.


### Phase 2 — Reliability and Security

Phase 2 introduces improvements to the FastAPI backend:

- Safe handling of unexpected model prediction failures.
- Protection against exposing internal exception messages.
- Structured HTTP request logging.
- Unique request identifiers using X-Request-ID.
- API key authentication for POST /predict.
- HTTP 401 responses for missing or invalid API keys.
- HTTP 503 when authentication is not configured.
- Secure API integration with the Streamlit dashboard.
- Environment-variable configuration for Docker Compose.
- 21 automated tests passing.

#### API Key Configuration

Create a private `.env` file in the project root:

```dotenv
FRAUD_API_KEY=your-generated-private-key
```

Generate a secure key using Python:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Keep the `.env` file private. Never commit API keys to GitHub.

The Streamlit dashboard sends the API key to FastAPI through the `X-API-Key` request header.

This authentication mechanism is intended for educational demonstration and does not replace production-grade access controls.

## Architecture

```mermaid
flowchart LR
    A["Credit-card dataset"] --> B["Preprocessing"]
    B --> C["Model training and selection"]
    C --> D["Saved model artifact"]
    C --> E["Held-out evaluation"]
    D --> F["Prediction logic"]
    F --> G["FastAPI /predict"]
    H["Streamlit CSV dashboard"] <-->|HTTP| G
    I["/health and /ready"] --- G
    J["Pytest + Ruff"] --> K["GitHub Actions CI"]
    L["Docker Compose"] --> G
    L --> H
```

The API and dashboard run as separate containers in Docker Compose. The API uses the local trained artifact mounted at `models/`; the dashboard sends requests over the Compose network. Tests check preprocessing, prediction behavior, API validation and integration scenarios.

### Project structure

| Path | Responsibility |
| --- | --- |
| `src/preprocess.py` | Prepare features and dataset splits |
| `src/train.py` | Train, compare and select classifiers |
| `src/evaluate.py` | Evaluate the selected model on held-out data |
| `src/predict.py` | Load the trusted model and score transaction features |
| `api/schemas.py` | Request and response schemas |
| `api/main.py` | FastAPI routes and model readiness |
| `dashboard/app.py` | Streamlit CSV upload and prediction interface |
| `tests/` | Unit, API and integration tests |
| `requirements.lock` | Pinned application dependency set |
| `requirements-dev.txt` | Additional development dependencies |
| `pyproject.toml` | Ruff configuration |
| `Dockerfile` | Python-based application image |
| `compose.yaml` | API and dashboard services, read-only model mount and health check |
| `.github/workflows/ci.yml` | Continuous integration workflow |
| `data/README.md` | Dataset notes and guidance |

## Local development (without Docker)

**1. Create a Python 3.11 virtual environment.**

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.lock
python -m pip install -r requirements-dev.txt
```

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install -r requirements-dev.txt
```

**2. Prepare a model.** Place the trusted `fraud_model.joblib` at `models/fraud_model.joblib`, or train your own using the instructions below.

**3. Run the API and dashboard in separate terminals.** Activate the virtual environment in each terminal.

Terminal 1:

```powershell
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
python -m streamlit run dashboard/app.py
```

Open http://localhost:8501 and http://localhost:8000/docs. Use `http://127.0.0.1:8000` as the dashboard's API base URL for a **local, non-Docker** run.

## Dataset

The project uses the [Credit Card Fraud Detection dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), associated with the Machine Learning Group at Universite Libre de Bruxelles (ULB) and Worldline.

| Property | Value |
| --- | --- |
| Total transactions | 284,807 |
| Fraudulent transactions | 492 |
| Legitimate transactions | 284,315 |
| Fraud proportion | Approximately 0.173% |
| Input features | `Time`, `V1`-`V28`, `Amount` |
| Target | `Class` (`0` legitimate, `1` fraudulent) |

**Download:** Obtain the dataset from Kaggle, extract it and save the CSV as `data/creditcard.csv`. The full dataset is not committed to the repository. See `data/README.md` for additional context.

The `V1`-`V28` fields are anonymised PCA-derived features. Ordinary payment-card details cannot be converted directly into these fields for valid inference.

## Training and evaluation

With the dataset at `data/creditcard.csv` and local dependencies installed:

```powershell
python -m src.train
python -m src.evaluate
```

Training compares a **class-weighted Logistic Regression baseline** with **Random Forest**. The model-selection metric is validation PR-AUC, appropriate to examine in this highly imbalanced classification setting. The decision threshold is selected using validation F1-score, not the held-out test set.

| Candidate | Validation PR-AUC |
| --- | ---: |
| Logistic Regression | 0.8139 |
| **Random Forest (selected)** | **0.8646** |

The selected model is saved to `models/fraud_model.joblib`. Evaluation output is documented in `models/metrics.json` when generated by the evaluation workflow.

### Held-out test results

| Metric | Result |
| --- | ---: |
| PR-AUC | 0.7711 |
| ROC-AUC | 0.9609 |
| Precision | 0.8816 |
| Recall | 0.7053 |
| F1-score | 0.7836 |
| Decision threshold | 0.624495 |

**Confusion matrix:**

| Actual / predicted | Legitimate | Fraud |
| --- | ---: | ---: |
| Legitimate | 56,642 | 9 |
| Fraud | 28 | 67 |

The model correctly identified **67** fraud cases and missed **28** on the historical held-out test split. It flagged **9** legitimate transactions. These results depend on the original dataset, splitting procedure and model configuration; they do not guarantee performance on future transactions.

## Tests and code quality

Run these checks in the repository root with the virtual environment activated:

```powershell
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
docker compose config -q
```

**Latest verified local checks:** `14 passed`, Ruff lint clean, all 16 Python files formatted, and Docker Compose configuration valid.

The 14-test suite includes API behavior, model readiness, prediction validation, preprocessing and HTTP-level integration/failure cases. Tests use controlled fixtures and do not require committing a trained model to the repository.

### GitHub Actions CI

The workflow in `.github/workflows/ci.yml` runs on pushes and pull requests and can also be started manually. Its Linux runner:

1. Checks out the repository and sets up Python 3.11.
2. Installs Python dependencies and checks their consistency.
3. Runs Ruff lint and format checks.
4. Runs the Pytest suite.
5. Validates Docker Compose configuration.
6. Builds the Docker image.

The initial CI run on `feat/phase1-engineering` passed. **CI does not deploy the system to a cloud service or validate live fraud-detection quality.**

[View GitHub Actions](https://github.com/justlivingwith007-tech/AI-Payment-Fraud-Guardian/actions)

## Screenshots

### Streamlit fraud-scoring interface

Upload a CSV, select a transaction and inspect the returned probability and flag.

![Streamlit dashboard](reports/screenshots/dashboard_prediction.png)

### Interactive FastAPI documentation

![FastAPI documentation](reports/screenshots/fastapi_docs.png)

### Example API result for a flagged transaction

The earlier captured demonstration shows a predicted fraud probability of `0.724327`, compared against the `0.624495` threshold, resulting in `is_flagged: true` and `risk_level: high`.

![Fraud prediction API response](reports/screenshots/api_prediction.png)

### Earlier Pytest screenshot

The existing screenshot predates the Phase 1 improvements and shows the former eight-test suite. The current locally and CI-verified suite contains **14 tests**; this screenshot should be replaced when a current capture is available.

![Historical Pytest result](reports/screenshots/pytest_results.png)

## Limitations and responsible use

- **Not ready for real payment decisions:** No claim is made that the application satisfies financial-services reliability, security, privacy or regulatory requirements.
- **Historical benchmark:** A stratified random split does not establish performance on future, changing or temporally separated payments. Time-ordered and out-of-distribution evaluation would be useful next steps.
- **Severe class imbalance:** False positives and false negatives can be costly; the decision threshold reflects the evaluated data and objective.
- **Probability calibration:** Model output probabilities have not been demonstrated to be calibrated.
- **Anonymised features:** The dataset's PCA-derived inputs do not represent an interface for raw payment-card information.
- **Operational gaps:** Authentication, access controls, observability, secure secret management, deployment hardening and monitoring would be needed for an operational system.
- **Artifact safety:** Joblib uses Python object deserialisation; do not load untrusted model artifacts.
- **Human oversight:** Fraud review systems require human and organisational controls, not autonomous blocking based on this demonstration.

There is no integration with PayPal, a bank or a live payment gateway.

## Roadmap

**Implemented in Phase 1:** Dependency locking, Ruff, expanded automated tests, API readiness checks, Docker Compose and GitHub Actions CI.

**Potential next steps:** Time-ordered model evaluation, probability calibration, explainability, stronger model/input monitoring, secure API access, and an appropriately governed cloud deployment.

## Suggested reading order

For readers exploring the codebase: `data/README.md` -> `src/preprocess.py` -> `src/train.py` -> `src/evaluate.py` -> `src/predict.py` -> `api/schemas.py` -> `api/main.py` -> `dashboard/app.py` -> `tests/` -> `compose.yaml` -> `.github/workflows/ci.yml`.

## About the developer

**Aswin Balasubramanian** — MSc Artificial Intelligence student at the University of Leicester, United Kingdom. Interested in applied AI/ML engineering and building reliable systems around trained models. Seeking UK AI/ML internships and industrial placements in 2027.

[GitHub](https://github.com/justlivingwith007-tech) | [LinkedIn](https://www.linkedin.com/in/aswin-balasubramanian-10b1aa321/)

---

*An educational portfolio project demonstrating machine learning, backend engineering, testing and reproducible application delivery.*
