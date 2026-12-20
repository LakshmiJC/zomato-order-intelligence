# Part E — Verification log

This evidence ledger records checks actually run in Google Colab. Docker is explicitly marked unverified because the runtime did not have Docker installed.

## Environment

- Python: 3.13.18
- NumPy: 2.3.5
- SciPy: 1.18.1
- pandas: 2.2.3
- scikit-learn: 1.8.0
- Docker available: No. Docker build and container health check could not be run in this Colab environment.

## Model wrapping and parity

Command: `python scripts/partE_wrap_models.py`

Observed output:
```text
ETA maximum prediction difference: 0.0
Cancellation maximum probability difference: 0.0
ETA pipeline steps: ['build_features', 'preprocessor', 'model']
Cancellation pipeline steps: ['build_features', 'pre', 'model']
Both models wrapped and saved successfully.
```

Result: Both wrapped pipelines retained exact prediction parity in the wrapper check (maximum difference 0.0).

## Release gates — positive run

Command: `python mlops/pipeline_gates.py`

Observed results:
- Data quality: PASS. 15 ETA inputs; imputed matrix finite; binary target; no constant raw feature; minority share 0.0655309364548495 (minimum required 0.05).
- Model performance: PASS. ETA RMSE 4.70088231613382 versus baseline RMSE 13.7943481193291; RMSE reduction 0.6592167838981251. Cancellation PR-AUC 0.3630390300843187 versus required 0.131061872909699. Probabilities finite.
- Output validity: PASS. Cancellation labels were [0, 1]; ETA predictions were positive and finite; minimum ETA 17.57528890463651.

Final output: `RELEASE GATES: PASS`.

## Release gates — deliberate negative run

Command: `python mlops/pipeline_gates.py --self-test-fail`

Observed exit code: `1` (expected non-zero).

Observed output:
```text
{"details": {"constant_features": ["items"], "eta_feature_count": 15, "expected_feature_count": 15, "finite_after_pipeline_imputation": true, "minimum_minority_share": 0.05, "minority_class_share": 0.0655309364548495, "target_values": [0, 1]}, "gate": "data_quality", "passed": false, "reason": "expected 15 ETA inputs; imputed matrix finite; binary target; no constant raw feature; minority share >= 5%"}
{"details": {"cancellation_pr_auc": 0.3630390300843187, "eta_baseline_rmse": 13.7943481193291, "eta_rmse": 4.70088231613382, "eta_rmse_reduction": 0.6592167838981251, "probabilities_finite": true, "required_pr_auc": 0.131061872909699, "training_positive_rate": 0.0655309364548495}, "gate": "model_performance", "passed": true, "reason": "ETA RMSE improvement >= 30%; cancellation PR-AUC >= 2x training positive rate; probabilities finite"}
{"details": {"cancellation_labels": [0, 1], "eta_all_positive": true, "eta_min": 17.57528890463651}, "gate": "output_validity", "passed": true, "reason": "ETA predictions positive and finite"}
RELEASE GATES: FAIL
```

Result: The deliberate fault was detected: the `items` input was constant. The data-quality gate failed and the process exited with code 1, while the other gates continued to report their results.

## API acceptance checks

Command: `python tests/api_checks.py`

Observed output:
```text
GET /, /health, /info: PASS
Five-row ETA max API/offline difference: 7.1054273576e-15
Five-row cancellation max API/offline difference: 2.77555756156e-17
POST /predict/eta and /predict/cancel-risk: PASS
Pydantic invalid items/weather (422): PASS
POST /support/ask retrieval and prompt-injection refusal: PASS
GET /metrics: PASS
API acceptance checks: ALL PASS
```

Result: API acceptance checks passed. Both API/offline parity differences were below 1e-9.

## Monitoring

Command: `python scripts/partE_monitoring_smoke.py`

Observed output (Google Colab):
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

Result: 200/200 requests passed; zero failed requests and zero API errors. Sample structured logs and monitoring summary were generated under `reports/`.

## Docker

Docker availability check returned `False` (`shutil.which("docker")` was `None`). The following checks were therefore not run:
```bash
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

The Dockerfile and ignore files are included in the repository, but a successful image build or container health check is not claimed.

## Drift and responsible AI

- Drift evidence: `reports/partE_drift_report.md`, `reports/partE_drift_metrics.csv`, and `reports/partE_drift_summary.json`. The reference/test comparison and deliberately shifted heavy-rain stress test were generated. In the shifted test, distance_km PSI was 9.557331 and weather PSI was 0.231483; these are stress-test results, not production drift evidence.
- Responsible AI evidence: `docs/responsible_ai_report.md`, `reports/partE_fairness_by_city.csv`, `reports/partE_privacy_inventory.csv`, and `reports/partE_human_oversight.csv`.
- Fairness summary: five synthetic city groups; demographic parity difference 0.0552, equal opportunity difference 0.1677, and selection ratio 0.7327. The selection ratio is below the 0.80 review heuristic and is flagged for further review, not presented as proof of fairness.
- Privacy inventory: 38 fields/keys reviewed.
- Human-oversight risk bands are documented as operational suggestions; the cancellation score does not automatically cancel orders.
- Model cards and decision/risk documentation are in `docs/model_card_eta.md`, `docs/model_card_cancel_risk.md`, and `docs/decisions.md`.

## Final verification status

Part E code and evidence checks recorded above passed where executed, including model parity, positive and deliberate-negative release-gate behavior, API acceptance, monitoring, drift generation, and responsible-AI reporting. Docker image build and runtime verification remain unverified because Docker was unavailable in Google Colab. Run the Docker commands on a machine with Docker installed before claiming container verification.
