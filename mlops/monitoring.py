"""In-process monitoring helpers for API counters and JSONL prediction logs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def latency_summary(values):
    values = np.asarray(list(values), dtype=float)
    if not len(values):
        return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None}
    return {
        "count": int(len(values)),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
    }


def summarize_jsonl(path):
    path = Path(path)
    records = []
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    records.append(json.loads(line))
    latencies = [r["latency_ms"] for r in records if isinstance(r.get("latency_ms"), (int, float))]
    cancellation = [r["cancellation_flag"] for r in records
                    if r.get("endpoint") == "POST /predict/cancel-risk"
                    and isinstance(r.get("cancellation_flag"), bool)]
    return {
        "records": len(records),
        "errors": sum(bool(r.get("error")) for r in records),
        "cancel_risk_observations": len(cancellation),
        "cancel_risk_flagged_share": float(np.mean(cancellation)) if cancellation else None,
        "latency": latency_summary(latencies),
    }
