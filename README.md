# Zomato Order Intelligence Platform

**Status:** Parts A–D completed; Part E API, release gates, monitoring, drift and responsible-AI verification are implemented. Run the commands below from the repository root to reproduce and refresh the verification evidence.

This capstone builds a synthetic food-delivery intelligence system covering delivery-time estimation, cancellation-risk scoring, customer intelligence and guarded support.

## Project parts

- **A — Data foundation:** deterministic synthetic data, cleaning, leakage-safe split, train-only outlier handling, audit and tests.
- **B — Predictive modelling:** ETA regression, cancellation-risk classification, threshold selection and neural challenger.
- **C — Customer intelligence:** customer segmentation, anomaly detection and item-based recommendations.
- **D — Support assistant:** ticket triage, policy retrieval, prompt-injection checks, harmful-content routing and output sanitisation.
- **E — Serving and responsible AI:** FastAPI endpoints, API parity tests, Docker packaging, release gates, JSONL logging, monitoring, drift, fairness, privacy inventory, model cards and human oversight.

## Environment and setup

Use Python 3.12 (recommended) and run commands from the repository root.

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The Part E serving path uses the saved scikit-learn pipelines and local policy corpus. It does not require paid API keys or network inference. The support endpoint uses a transparent local token-overlap retrieval baseline rather than claiming a hosted LLM or vector database is running.

## Reproduction commands (repository root)

Run the following in order when reproducing the complete project from source. Existing generated data and artifacts are committed, so Part E can be verified directly without regenerating earlier parts.

```bash
# Part A: regenerate deterministic data and audit
python data/generate_data.py
python scripts/parta_clean_and_audit.py
python -m pytest -q

# Part E: create serving-ready model wrappers (checks parity before overwriting)
python scripts/partE_wrap_models.py

# Part E: release gates; non-zero exit means release blocked
python mlops/pipeline_gates.py
python mlops/pipeline_gates.py --self-test-fail

# Part E: fairness, privacy and human-oversight evidence
python scripts/partE_responsible_ai.py

# Part E: API contract and offline parity tests
python tests/api_checks.py

# Part E: launch API (keep this terminal running)
uvicorn app.main:app --host 0.0.0.0 --port 8000

# In a second terminal: 200-request monitoring smoke test
python scripts/partE_monitoring_smoke.py
```

Expected high-level outputs:
- Model wrapping: ETA and cancellation parity differences no greater than `1e-9`.
- Release gates: `RELEASE GATES: PASS`; the deliberate negative test must exit non-zero and identify the failed data gate.
- API checks: `API acceptance checks: ALL PASS`.
- Monitoring: `200/200 requests passed` with P50/P95/P99 latency and safe JSONL sample logs written under `reports/`.

The monitoring smoke test uses FastAPI TestClient directly and therefore does not require a separately running server. The API launch command is provided for interactive use and external HTTP testing.

## API

Start the service with:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Routes:
- `GET /` — welcome message.
- `GET /health` — exact health payload `{"status":"ok"}`.
- `GET /info` — estimator names, model versions, feature lists and threshold.
- `POST /predict/eta` — returns `eta_minutes` and `model_version`.
- `POST /predict/cancel-risk` — returns probability, saved-threshold flag, threshold and model version.
- `POST /support/ask` — input guard, harmful-content route, local help-centre retrieval, output sanitisation.
- `GET /metrics` — process-local request/error counters, recent cancellation flag share and latency percentiles.

The order request requires `items >= 1` and weather in `clear`, `rain`, or `heavy_rain`. Unknown request fields are rejected. The two saved pipelines each begin with the same version-controlled feature builder used for serving, so the API passes raw order fields to the pipeline.

Example request:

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

Interactive OpenAPI documentation is available at `/docs` while the service is running.

## Packaging

The Dockerfile uses `python:3.12-slim`, installs pinned dependencies before copying application code, copies the saved model and shared feature modules, and serves Uvicorn on port 8000. Build and run where Docker is available:

```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

Then check `http://localhost:8000/health`. If Docker is unavailable in the execution environment, record that limitation rather than claiming a successful image build.

## Monitoring and privacy

Each prediction appends a JSON object to `logs/predictions.jsonl` with UTC timestamp, endpoint, model version, prediction/confidence where applicable, latency, error and cancellation flag. Raw request bodies, customer IDs and order IDs are not logged. The log file is excluded from Git. Monitoring counters are process-local demonstration metrics; a production deployment should use durable metrics, alerting and centralised log retention controls.

## Drift and retraining

The drift report compares the train reference against the normal and deliberately shifted test sets using KS and PSI. The shifted set is a stress test, not production evidence. Investigate a retraining candidate when at least two monitored inputs exceed PSI 0.20, or when any input exceeds 0.20 and a model-performance release gate fails. Do not retrain automatically from drift statistics alone; validate the cause and candidate against the approved holdout.

## Responsible AI and limitations

The cancellation score is a decision-support signal, not an automatic cancellation instruction. The saved threshold was selected on training out-of-fold probabilities using the assignment's false-positive/false-negative cost assumptions. Low/medium/high bands recommend no action, proactive confirmation or human review; final decisions remain with an authorised human.

Fairness summaries compare synthetic city groups. These groups are not protected demographic classes, and small positive counts make rates uncertain. The support retrieval method is a deterministic local token-overlap baseline; the Level 2 prompt-injection check is a transparent rules-based demonstration, not a certified security classifier. ETA predictions are estimates, not delivery guarantees. Synthetic-data metrics do not establish production performance.

## Evidence

- Part A: `reports/parta_data_audit.md`
- Part B: `reports/partb_eta_model.md`, `reports/partb_cancel_risk.md`
- Part C: `reports/partc_*.md`
- Part D: `reports/partd_*.md` and guardrail evaluation reports
- Part E drift: `reports/partE_drift_report.md`
- Part E monitoring: `reports/partE_monitoring.md`, generated sample logs and summary under `reports/`
- Part E responsible AI: `docs/responsible_ai_report.md`
- Part E acceptance evidence: `docs/verification_log.md`

## Version-control note

Commit history is the actual development history; no commits are backdated or fabricated to satisfy a calendar-day target. The final submission should be evaluated using the repository's real commit history.
