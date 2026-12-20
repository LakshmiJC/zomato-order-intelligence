"""Run 200 API calls through TestClient and save monitoring evidence."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import app


def main():
    sample = pd.read_csv(ROOT / "data" / "test_imputed.csv").head(20)
    requests = []
    for _, row in sample.iterrows():
        requests.append({
            "restaurant_id": int(row.restaurant_id), "city": str(row.city),
            "items": int(row["items"]), "order_value_inr": float(row.order_value_inr),
            "distance_km": None if pd.isna(row.distance_km) else float(row.distance_km),
            "prep_time_min": None if pd.isna(row.prep_time_min) else float(row.prep_time_min),
            "rider_load": None if pd.isna(row.rider_load) else float(row.rider_load),
            "weather": str(row.weather), "payment_mode": str(row.payment_mode),
            "promo_used": int(row.promo_used),
            "order_value_outlier": bool(row.order_value_outlier),
            "order_ts": str(row.order_ts),
        })

    observations = []
    with TestClient(app) as client:
        for i in range(200):
            endpoint = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
            start = time.perf_counter()
            response = client.post(endpoint, json=requests[i % len(requests)])
            elapsed = (time.perf_counter() - start) * 1000
            observations.append({"endpoint": endpoint, "status": response.status_code,
                                 "latency_ms": elapsed})
            if response.status_code != 200:
                raise RuntimeError(f"Request {i + 1} failed: {response.status_code} {response.text}")
        metrics = client.get("/metrics").json()
        safe_lines = (ROOT / "logs" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()[-20:]

    latency = np.asarray([x["latency_ms"] for x in observations], dtype=float)
    summary = {
        "requests_sent": 200, "successful_requests": sum(x["status"] == 200 for x in observations),
        "failed_requests": sum(x["status"] != 200 for x in observations),
        "client_latency_p50_ms": float(np.percentile(latency, 50)),
        "client_latency_p95_ms": float(np.percentile(latency, 95)),
        "client_latency_p99_ms": float(np.percentile(latency, 99)),
        "api_metrics": metrics,
    }
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "partE_monitoring_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (reports / "partE_monitoring_sample_logs.jsonl").write_text("\n".join(safe_lines) + "\n", encoding="utf-8")
    report = [
        "# Part E — API monitoring verification", "",
        f"- Requests: {summary['requests_sent']}; successful: {summary['successful_requests']}; failed: {summary['failed_requests']}.",
        f"- Client P50/P95/P99 latency: {summary['client_latency_p50_ms']:.3f} / {summary['client_latency_p95_ms']:.3f} / {summary['client_latency_p99_ms']:.3f} ms.",
        f"- API metrics: `{json.dumps(metrics, sort_keys=True)}`", "",
        "P99 is the latency below which 99% of these requests completed; it is higher than the average/median because it captures the slow tail. These are local TestClient measurements, not production-network latency.", "",
        "The 20 sample JSONL records are in `partE_monitoring_sample_logs.jsonl`. Logs contain timestamps, endpoint, model version, prediction/confidence, latency and flags only; request bodies and identifiers are excluded.", "",
    ]
    (reports / "partE_monitoring.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Monitoring smoke test: 200/200 requests passed.")


if __name__ == "__main__":
    main()
