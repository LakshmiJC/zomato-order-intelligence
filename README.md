# Zomato Order Intelligence Platform

**Status:** Parts A–E implemented with reproducible reports, model artifacts, API checks, Docker packaging and responsible-AI evidence.

This capstone builds a synthetic food-delivery intelligence platform for delivery-time estimation, cancellation-risk scoring, customer intelligence and a guarded support assistant.

## Project parts

- **A — Data foundation:** deterministic synthetic data, cleaning, leakage-safe train/test split, train-only outlier handling, audit and tests.
- **B — Predictive modelling:** ETA regression, cancellation-risk classification, threshold selection, experiment evidence and a neural challenger.
- **C — Customer intelligence:** customer segmentation, anomaly detection and item-based recommendations.
- **D — Support assistant:** ticket triage, Chroma dense retrieval, BM25 hybrid reciprocal-rank fusion, CrossEncoder reranking, out-of-scope thresholding, prompt-injection and harmful-content checks, and output sanitisation.
- **E — Serving and responsible AI:** FastAPI endpoints, shared serving feature builders, API parity checks, Docker packaging, release gates, JSONL monitoring, drift analysis, fairness summaries, privacy inventory and human-oversight guidance.

## Environment and setup

Python 3.12 is recommended (the Docker image uses Python 3.12). Run commands from the repository root.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The dependency file pins core runtime and test packages and uses bounded version ranges for the transformer and vector-search packages. Some Part D components download pretrained models on first use; those downloads require internet access. No paid API key or hosted inference endpoint is required.

## Reproduce the project

The repository includes generated data, trained models and evaluation evidence. The commands below regenerate the corresponding stages from source; later stages depend on earlier outputs.

### Part A — data preparation

```bash
python data/generate_data.py
python scripts/parta_clean_and_audit.py
python -m pytest -q
```

### Part B — predictive models

```bash
python scripts/partb_eta.py
python scripts/partb_cancel.py
python scripts/partb_neural.py
```

### Part C — customer intelligence

```bash
python scripts/partc_customer_segmentation.py
python scripts/partc_anomaly_detection.py
python scripts/partc_item_recommender.py
```

### Part D — support assistant

```bash
python scripts/partd_ticket_triage.py
python scripts/partd_guardrails.py
python scripts/partd_build_index.py
python scripts/partd_rag_grounded_answers.py
python scripts/partd_retrieval_evaluation.py
python scripts/partd_evaluation.py
```

The persisted Chroma index is rebuilt from `data/help_center.json`. Part D evaluation expects the preceding retrieval and answer-generation outputs to exist.

### Part E — serving, monitoring and responsible AI

```bash
python scripts/partE_wrap_models.py
python mlops/pipeline_gates.py
python scripts/partE_drift_analysis.py
python scripts/partE_responsible_ai.py
python tests/api_checks.py
python -m pytest -q
```

The deliberate negative release-gate test is optional and is expected to return a non-zero exit code because it injects a failing condition:

```bash
python mlops/pipeline_gates.py --self-test-fail
```

### Run the API and monitoring smoke test

Start the API from one terminal:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

In another terminal, run the 200-request smoke test:

```bash
python scripts/partE_monitoring_smoke.py
```

The smoke test uses FastAPI TestClient directly and does not require a separately running server. The server command is for interactive use and external HTTP testing.

## API

Routes:

- `GET /` — welcome message.
- `GET /health` — health status.
- `GET /info` — estimator names, model versions, feature lists and threshold.
- `POST /predict/eta` — returns an ETA estimate and model version.
- `POST /predict/cancel-risk` — returns cancellation probability, saved-threshold flag and model version.
- `POST /support/ask` — guarded policy retrieval and answer.
- `GET /metrics` — process-local request/error counters, recent cancellation flag share and latency percentiles.

The prediction endpoints accept raw order fields and use the same version-controlled feature builders as the offline pipelines. Request validation rejects invalid item counts and unsupported weather values. Interactive OpenAPI documentation is available at `/docs`.

Example prediction request:

```json
{
  "restaurant_id": 88,
  "city": "Delhi",
  "items": 2,
  "order_value_inr": 450.0,
  "distance_km": 3.2,
  "prep_time_min": 18.0,
  "rider_load": 2.0,
  "weather": "clear",
  "payment_mode": "upi",
  "promo_used": 0,
  "order_value_outlier": false,
  "order_ts": "2026-03-17T19:50:00"
}
```

## Docker

The Dockerfile uses `python:3.12-slim`, installs dependencies, copies the application, saved models and persisted Chroma index, and starts Uvicorn on port 8000.

```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

Check `http://localhost:8000/health` after the container starts.

## Monitoring, drift and privacy

Prediction events are written as JSONL with timestamp, endpoint, model version, prediction or confidence where applicable, latency, error and cancellation flag. Raw request bodies and customer/order identifiers are not logged. Runtime logs are excluded from Git. Demonstration metrics are process-local; a production deployment should use durable metrics, alerting and centrally managed log retention.

The drift report compares the training reference with normal and deliberately shifted data using KS and PSI. The shifted set is a stress test, not evidence of live production drift. Investigate retraining candidates using drift and performance evidence together; do not retrain automatically from drift statistics alone.

## Responsible AI and limitations

Cancellation risk is a decision-support signal, not an automatic cancellation instruction. The saved threshold was selected using training out-of-fold probabilities and the assignment's error-cost assumptions. Human review remains necessary for consequential decisions.

Fairness summaries compare synthetic city groups; cities are not protected demographic classes, and small positive counts make rates uncertain. Prompt-injection checks are rules-based demonstrations, not certified security classifiers. The support assistant uses a small policy corpus and a finite evaluation set. ETA values are estimates, not delivery guarantees. Synthetic-data metrics do not establish real-world production performance.

## Evidence and reports

- **Part A:** `reports/parta_data_audit.md`
- **Part B:** `reports/partb_eta_model.md`, `reports/partb_cancel_risk.md`, `reports/partb_neural_challenger.md`
- **Part C:** `reports/partC_customer_intelligence.md` and detailed `reports/partc_*.md` / CSV evidence
- **Part D:** `reports/partD_support_assistant.md` and detailed `reports/partd_*.md` / CSV evidence
- **Part E:** `reports/partE_serving_and_responsible_ai.md`, `reports/partE_drift_report.md`, `reports/partE_monitoring.md`, `docs/responsible_ai_report.md`, `docs/verification_log.md`

## Version-control note

The repository preserves its actual development history. Commits are not backdated or fabricated to satisfy a calendar-day target.
