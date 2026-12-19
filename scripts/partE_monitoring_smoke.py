"""Generate 200 local API requests and record latency/monitoring evidence."""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE_URL = "http://127.0.0.1:8000"
N_REQUESTS = 200


def sample_payload(row):
    return {
        "restaurant_id": int(row.restaurant_id),
        "city": str(row.city),
        "items": int(row.items),
        "order_value_inr": float(row.order_value_inr),
        "distance_km": None if pd.isna(row.distance_km) else float(row.distance_km),
        "prep_time_min": None if pd.isna(row.prep_time_min) else float(row.prep_time_min),
        "rider_load": None if pd.isna(row.rider_load) else float(row.rider_load),
        "weather": str(row.weather),
        "payment_mode": str(row.payment_mode),
        "promo_used": int(row.promo_used),
        "order_value_outlier": bool(row.order_value_outlier),
        "order_ts": str(row.order_ts),
    }


def main():
    frame = pd.read_csv(ROOT / "data/test_imputed.csv").head(20)
    payloads = [sample_payload(row) for row in frame.itertuples(index=False)]
    rows = []
    for i in range(N_REQUESTS):
        endpoint = "/eta" if i % 2 == 0 else "/cancellation"
        payload = payloads[i % len(payloads)]
        start = time.perf_counter()
        response = requests.post(BASE_URL + endpoint, json=payload, timeout=30)
        elapsed = (time.perf_counter() - start) * 1000
        rows.append({
            "request_id": i + 1,
            "endpoint": endpoint,
            "status_code": response.status_code,
            "latency_ms_client": elapsed,
            "success": response.status_code == 200,
        })
    results = pd.DataFrame(rows)
    (ROOT / "reports").mkdir(exist_ok=True)
    results.to_csv(ROOT / "reports/partE_api_load_test.csv", index=False)
    metrics = requests.get(BASE_URL + "/metrics", timeout=15).json()
    expected_success = int(results.success.sum())
    latency = results.loc[results.success, "latency_ms_client"]
    summary = {
        "requests_sent": N_REQUESTS,
        "successful_requests": expected_success,
        "failed_requests": int((~results.success).sum()),
        "eta_requests": int((results.endpoint == "/eta").sum()),
        "cancellation_requests": int((results.endpoint == "/cancellation").sum()),
        "client_latency_p50_ms": float(latency.quantile(.50)),
        "client_latency_p95_ms": float(latency.quantile(.95)),
        "client_latency_p99_ms": float(latency.quantile(.99)),
        "api_metrics_after_load": metrics,
    }
    (ROOT / "reports/partE_monitoring_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    lines = [
        "# Part E — API load and monitoring smoke test", "",
        f"- Requests sent: {N_REQUESTS}",
        f"- Successful: {expected_success}; failed: {summary['failed_requests']}",
        f"- ETA requests: {summary['eta_requests']}; cancellation requests: {summary['cancellation_requests']}",
        f"- Client-observed P50/P95/P99 latency (ms): {summary['client_latency_p50_ms']:.3f} / {summary['client_latency_p95_ms']:.3f} / {summary['client_latency_p99_ms']:.3f}",
        "",
        "## API-side monitoring counters", "",
        json.dumps(metrics, indent=2), "",
        "Latency percentiles are measured over successful HTTP requests from this Colab client. API-side percentiles are measured inside the application. These are in-process counters for this demonstration, not a distributed production monitoring backend.",
    ]
    (ROOT / "reports/partE_monitoring.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
