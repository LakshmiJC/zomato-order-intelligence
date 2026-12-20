# Part E — Verification log

This file is the evidence ledger. Replace each **PENDING** section with the exact terminal output from the corresponding command. Do not claim a check passed unless it was actually run in the target environment.

## Environment
- Python version: PENDING
- NumPy / SciPy / pandas / scikit-learn: PENDING
- Docker available: PENDING (if unavailable, state that it could not be run in this environment)

## Model wrapping and parity
Command: `python scripts/partE_wrap_models.py`

Output: PENDING

## Release gates — positive run
Command: `python mlops/pipeline_gates.py`

Output: PENDING

## Release gates — deliberate negative run
Command: `python mlops/pipeline_gates.py --self-test-fail`

Expected: non-zero exit; data-quality gate identifies the deliberately constant `items` feature. Record actual exit code and output.

Output: PENDING

## API acceptance checks
Command: `python tests/api_checks.py`

Expected: all routes pass, invalid items/weather return 422, prompt injection is refused, and API/offline prediction differences are at most 1e-9 for five rows.

Output: PENDING

## Monitoring
Command: `python scripts/partE_monitoring_smoke.py`

Output (Google Colab, user-reported):
```json
{
  "requests_sent": 200,
  "successful_requests": 200,
  "failed_requests": 0,
  "client_latency_p50_ms": 17.933738000010635,
  "client_latency_p95_ms": 21.462464549631477,
  "client_latency_p99_ms": 25.275223500211716,
  "api_metrics": {
    "total_predictions": 200,
    "errors": 0,
    "last_100_cancel_risk_flagged_share": 0.1,
    "latency_observations": 200,
    "latency_ms": {
      "p50": 13.646,
      "p95": 16.871,
      "p99": 20.71
    }
  }
}
```
Result: Monitoring smoke test passed (200/200 requests; zero failures; zero API errors).

## Docker
Commands:
```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

Expected health payload: `{"status":"ok"}`. Record actual output, or explicitly state Docker was unavailable.

Output: PENDING

## Drift and responsible AI
- Drift report: `reports/partE_drift_report.md` (already generated from the committed drift script).
- Fairness/privacy/human-oversight report: `docs/responsible_ai_report.md` (generate with `python scripts/partE_responsible_ai.py`).

Final verification status: PENDING.
