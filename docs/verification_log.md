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

Expected: 200 successful TestClient requests; report P50/P95/P99 and retain 20 safe JSONL samples under reports.

Output: PENDING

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
