# Part E — API monitoring verification

- Requests: 200; successful: 200; failed: 0.
- Client P50/P95/P99 latency: 17.934 / 21.462 / 25.275 ms.
- API metrics: `{"errors": 0, "last_100_cancel_risk_flagged_share": 0.1, "latency_ms": {"p50": 13.646, "p95": 16.871, "p99": 20.71}, "latency_observations": 200, "total_predictions": 200}`

P99 is the latency below which 99% of these requests completed; it is higher than the average/median because it captures the slow tail. These are local TestClient measurements, not production-network latency.

The 20 sample JSONL records are in `partE_monitoring_sample_logs.jsonl`. Logs contain timestamps, endpoint, model version, prediction/confidence, latency and flags only; request bodies and identifiers are excluded.
