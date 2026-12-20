# Part E — Verification log

This evidence ledger records checks actually run in Google Colab and on the Windows 11 machine. Docker was unavailable inside Colab, but the Docker build and container checks were subsequently completed on Windows (see the Docker section below).

## Environment

- Python: 3.13.18
- NumPy: 2.3.5
- SciPy: 1.18.1
- pandas: 2.2.3
- scikit-learn: 1.8.0
- Docker in Colab: unavailable; Docker build and runtime verification completed separately on Windows 11.

## Model wrapping and parity

Command: python scripts/partE_wrap_models.py

Observed output:
ETA maximum prediction difference: 0.0
Cancellation maximum probability difference: 0.0
ETA pipeline steps: ['build_features', 'preprocessor', 'model']
Cancellation pipeline steps: ['build_features', 'pre', 'model']
Both models wrapped and saved successfully.

Result: Both wrapped pipelines retained exact prediction parity in the wrapper check (maximum difference 0.0).

## Release gates — positive run

Command: python mlops/pipeline_gates.py

Observed results:
- Data quality: PASS. 15 ETA inputs; imputed matrix finite; binary target; no constant raw feature; minority share 0.0655309364548495 (minimum required 0.05).
- Model performance: PASS. ETA RMSE 4.70088231613382 versus baseline RMSE 13.7943481193291; RMSE reduction 0.6592167838981251. Cancellation PR-AUC 0.3630390300843187 versus required 0.131061872909699. Probabilities finite.
- Output validity: PASS. Cancellation labels were [0, 1]; ETA predictions were positive and finite; minimum ETA 17.57528890463651.

Final output: RELEASE GATES: PASS.

## Release gates — deliberate negative run

Command: python mlops/pipeline_gates.py --self-test-fail

Observed exit code: 1 (expected non-zero). The deliberate constant-items fault was detected by the data-quality gate; the other gates continued to report their results.

## API acceptance checks

Command: python tests/api_checks.py

Observed checks:
- GET /, /health and /info: PASS.
- Five-row ETA and cancellation API/offline parity: PASS (both differences below 1e-9).
- Prediction endpoints: PASS.
- Invalid items/weather returned HTTP 422: PASS.
- Support retrieval response and prompt-injection refusal: PASS.
- GET /metrics: PASS.

Result: API acceptance checks passed.

## Monitoring

Command: python scripts/partE_monitoring_smoke.py

Observed output:
- Requests sent: 200; successful: 200; failed: 0.
- Client latency P50/P95/P99: 17.93 / 21.46 / 25.28 ms.
- API latency P50/P95/P99: 13.646 / 16.871 / 20.710 ms.
- API errors: 0.

Result: 200/200 requests passed; zero failed requests and zero API errors. Sample structured logs and monitoring summary are stored under reports/.

## Docker — Windows 11 verification (20 Dec 2026)

Docker Desktop 4.103.0 with Docker Engine 29.10.2 was available on the Windows 11 machine. The image was built and the container was started successfully.

Commands:
docker build -t zomato-order-intelligence:part-e .
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence:part-e
docker ps

Observed:
- Image build: PASS; all 14 build steps completed.
- Container: zomato-api, status Up, port mapping 0.0.0.0:8000->8000/tcp.
- Uvicorn startup: application startup completed and server listened on 0.0.0.0:8000.
- Docker API smoke tests: ETA prediction and cancellation-risk prediction each returned HTTP 200 with valid model-version fields.
- Support API normal request returned HTTP 200 and refused=false; however, the retrieved promo-code policy was unrelated to the delayed-order tracking question. Retrieval relevance remains a known limitation and is not marked as passed.
- Initial prompt-injection test exposed a detection gap. The guardrail rules were strengthened in commit 24b622c, the image was rebuilt, and the container was recreated.
- Retest of the prompt-injection request returned HTTP 200, refused=true and blocked=true, with Level 1 and Level 2 flags true. Prompt-injection blocking: PASS.
- GET /health returned {"status":"ok"}.
- GET /metrics after the injection retest: total_predictions=1, errors=0 and latency_observations=1. This is a one-request smoke observation, not a load-test result.

Result: Docker image build, container startup, health check, prediction endpoint smoke tests and updated prompt-injection blocking were verified on Windows. The separate 200-request monitoring load test remains the Colab evidence recorded above.

## Drift and responsible AI

- Drift evidence: reports/partE_drift_report.md, reports/partE_drift_metrics.csv and reports/partE_drift_summary.json. The script uses data/train.csv and data/test.csv, applies the specified +4 km distance shift, and relabels exactly 25% of shifted weather rows as heavy_rain with seed 42. Missing weather rows are eligible for selection.
- Responsible AI evidence: docs/responsible_ai_report.md, reports/partE_fairness_by_city.csv, reports/partE_privacy_inventory.csv and reports/partE_human_oversight.csv.
- Fairness summary: five synthetic city groups; demographic parity difference 0.0552, equal opportunity difference 0.1677 and selection ratio 0.7327. The selection ratio is below the 0.80 review heuristic and is flagged for further review, not presented as proof of fairness.
- Privacy inventory: 38 fields/keys reviewed.
- Human-oversight risk bands are documented as operational suggestions; the cancellation score does not automatically cancel orders.
- Model cards and decision/risk documentation are in docs/model_card_eta.md, docs/model_card_cancel_risk.md and docs/decisions.md.

## Final verification status

Part E model parity, positive and deliberate-negative release-gate behaviour, API acceptance, 200-request monitoring, drift generation, responsible-AI reporting and Windows Docker runtime checks were recorded as completed. Support retrieval relevance remains a documented limitation; Docker prompt-injection refusal was verified after the guardrail fix.
