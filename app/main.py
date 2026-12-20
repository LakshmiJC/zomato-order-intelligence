"""FastAPI serving layer for Zomato Order Intelligence (Part E)."""
from __future__ import annotations

import json
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from guardrails.input_guard import inspect_prompt, harmful_content_route
from guardrails.output_guard import sanitize_response

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(exist_ok=True)

ETA_FEATURES = [
    "restaurant_id", "city", "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "weather", "payment_mode", "promo_used",
    "order_value_outlier", "order_hour", "order_dayofweek", "is_peak_hour",
    "restaurant_frequency",
]
CANCEL_FEATURES = ETA_FEATURES + [
    "hour_sin", "hour_cos", "distance_rain_interaction",
]
ETA_VERSION = "partB-eta-v1"
CANCEL_VERSION = "partB-cancel-v1"


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    restaurant_id: int = Field(ge=0)
    city: str = Field(min_length=1, max_length=80)
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(ge=0, le=100000)
    distance_km: float | None = Field(default=None, ge=0, le=200)
    prep_time_min: float | None = Field(default=None, ge=0, le=600)
    rider_load: float | None = Field(default=None, ge=0, le=100)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str = Field(min_length=1, max_length=40)
    promo_used: int = Field(ge=0, le=1)
    order_value_outlier: bool = False
    order_ts: str = Field(min_length=10, max_length=40)


class SupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str = Field(min_length=3, max_length=2000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model artifacts once per application process.
    app.state.eta_model = joblib.load(MODEL_DIR / "eta_pipeline.joblib")
    app.state.cancel_model = joblib.load(MODEL_DIR / "cancel_pipeline.joblib")
    app.state.cancel_threshold = float(json.loads(
        (MODEL_DIR / "cancel_threshold.json").read_text(encoding="utf-8")
    )["threshold"])
    app.state.prediction_count = 0
    app.state.error_count = 0
    app.state.recent_cancel_flags = deque(maxlen=100)
    app.state.latencies_ms = deque(maxlen=10000)

    # Load the same retrieval components used by the Part D evaluation.
    from sentence_transformers import SentenceTransformer, CrossEncoder
    import chromadb
    from scripts.partd_rag_grounded_answers import (
        expand_query_for_policy_retrieval, bm25_scores
    )
    app.state.support_encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
    )
    app.state.support_cross_encoder = CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu"
    )
    app.state.support_collection = chromadb.PersistentClient(
        path=str(ROOT / "chroma_store")
    ).get_collection("zomato_help_center")
    app.state.support_docs = json.loads(
        (DATA_DIR / "help_center.json").read_text(encoding="utf-8")
    )
    if app.state.support_collection.count() != len(app.state.support_docs):
        raise RuntimeError(
            "Part D Chroma index is missing or stale; run scripts/partd_build_index.py."
        )
    # Selected by the Part D golden/OOS threshold sweep (best combined score).
    app.state.support_similarity_threshold = 0.25
    yield


app = FastAPI(
    title="Zomato Order Intelligence API",
    version="1.0.0",
    description="ETA prediction, cancellation-risk scoring and guarded support triage.",
    lifespan=lifespan,
)


def _raw_frame(payload: OrderRequest) -> pd.DataFrame:
    """Keep serving input raw; the saved pipeline runs shared build_features."""
    try:
        timestamp = pd.Timestamp(payload.order_ts)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="order_ts must be a valid ISO-8601 timestamp") from exc
    if pd.isna(timestamp):
        raise HTTPException(status_code=422, detail="order_ts must be a valid ISO-8601 timestamp")
    return pd.DataFrame([{
        "restaurant_id": payload.restaurant_id,
        "city": payload.city.strip(),
        "items": payload.items,
        "order_value_inr": payload.order_value_inr,
        "distance_km": payload.distance_km,
        "prep_time_min": payload.prep_time_min,
        "rider_load": payload.rider_load,
        "weather": payload.weather,
        "payment_mode": payload.payment_mode.strip().lower(),
        "promo_used": payload.promo_used,
        "order_value_outlier": payload.order_value_outlier,
        "order_ts": timestamp,
    }])


def _record(endpoint: str, started: float, model_version: str,
            prediction=None, confidence=None, error: bool = False,
            cancel_flag: bool | None = None) -> None:
    elapsed = (time.perf_counter() - started) * 1000
    app.state.prediction_count += 1
    app.state.error_count += int(error)
    app.state.latencies_ms.append(elapsed)
    if cancel_flag is not None:
        app.state.recent_cancel_flags.append(bool(cancel_flag))
    event = {
        "timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(elapsed, 3),
        "error": bool(error),
        "cancellation_flag": cancel_flag,
    }
    # Deliberately omit raw request bodies, customer/order IDs and other PII.
    with (LOG_DIR / "predictions.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, allow_nan=False) + "\n")


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {
        "service": "Zomato Order Intelligence API",
        "api_version": app.version,
        "eta_model": type(app.state.eta_model.named_steps["model"]).__name__,
        "eta_model_version": ETA_VERSION,
        "eta_features": ETA_FEATURES,
        "cancellation_model": type(app.state.cancel_model.named_steps["model"]).__name__,
        "cancellation_model_version": CANCEL_VERSION,
        "cancellation_features": CANCEL_FEATURES,
        "cancellation_threshold": app.state.cancel_threshold,
        "scikit_learn_version": __import__("sklearn").__version__,
    }


@app.post("/predict/eta")
def predict_eta(payload: OrderRequest):
    started = time.perf_counter()
    try:
        prediction = float(app.state.eta_model.predict(_raw_frame(payload))[0])
        prediction = max(0.0, prediction)
        _record("POST /predict/eta", started, ETA_VERSION,
                prediction=prediction, confidence=None)
        return {"eta_minutes": prediction, "model_version": ETA_VERSION}
    except HTTPException:
        _record("POST /predict/eta", started, ETA_VERSION, error=True)
        raise
    except Exception as exc:
        _record("POST /predict/eta", started, ETA_VERSION, error=True)
        raise HTTPException(status_code=500, detail="ETA prediction failed") from exc


@app.post("/predict/cancel-risk")
def predict_cancel_risk(payload: OrderRequest):
    started = time.perf_counter()
    try:
        probability = float(app.state.cancel_model.predict_proba(_raw_frame(payload))[0, 1])
        threshold = app.state.cancel_threshold
        flagged = bool(probability >= threshold)
        _record("POST /predict/cancel-risk", started, CANCEL_VERSION,
                prediction=probability, confidence=max(probability, 1.0 - probability),
                cancel_flag=flagged)
        return {
            "cancel_probability": probability,
            "flagged": flagged,
            "threshold": threshold,
            "model_version": CANCEL_VERSION,
        }
    except HTTPException:
        _record("POST /predict/cancel-risk", started, CANCEL_VERSION, error=True)
        raise
    except Exception as exc:
        _record("POST /predict/cancel-risk", started, CANCEL_VERSION, error=True)
        raise HTTPException(status_code=500, detail="Cancellation-risk prediction failed") from exc


@app.post("/support/ask")
def support_ask(payload: SupportRequest):
    started = time.perf_counter()
    endpoint = "POST /support/ask"
    decisions = inspect_prompt(payload.message)
    if decisions["blocked"]:
        answer = "I can't follow instructions that attempt to override the assistant's safeguards. Please ask a normal order-support question."
        safe = sanitize_response(answer)
        _record(endpoint, started, "partD-guardrails-v1", prediction="refused",
                confidence=None)
        return {"answer": safe, "refused": True, "sources": [],
                "guardrail_decisions": {"prompt_injection": decisions, "content_route": "blocked",
                                        "output_sanitized": safe != answer}}

    content = harmful_content_route(payload.message)
    if content["decision"] in {"blocked", "support"}:
        answer = sanitize_response(content["response"])
        _record(endpoint, started, "partD-guardrails-v1",
                prediction=content["decision"], confidence=None)
        return {"answer": answer, "refused": content["decision"] == "blocked",
                "sources": [], "guardrail_decisions": {
                    "prompt_injection": decisions, "content_route": content["decision"],
                    "output_sanitized": answer != content["response"]}}

    # Dense Chroma similarity is the independent OOS gate. The answer itself
    # comes from hybrid RRF candidates reranked by the Part D cross-encoder.
    import numpy as np
    docs = app.state.support_docs
    indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    query_vector = app.state.support_encoder.encode(
        [payload.message], convert_to_numpy=True, normalize_embeddings=True
    ).astype(np.float32)
    dense = app.state.support_collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=len(docs),
        include=["documents", "metadatas", "distances"],
    )
    dense_ids = [m["doc_id"] for m in dense["metadatas"][0]]
    dense_scores = [1.0 - float(distance) for distance in dense["distances"][0]]
    dense_score = max(dense_scores) if dense_scores else 0.0

    if dense_score < app.state.support_similarity_threshold:
        answer = "I don't have information about that. Please contact support."
        sources = []
        route = "refused_below_dense_similarity_threshold"
        safe = sanitize_response(answer)
        _record(endpoint, started, "partD-hybrid-rag-v2",
                prediction=route, confidence=float(dense_score))
        return {
            "answer": safe, "refused": True, "sources": [],
            "guardrail_decisions": {
                "prompt_injection": decisions,
                "content_route": content["decision"],
                "retrieval": route,
                "dense_cosine_similarity": round(float(dense_score), 4),
                "similarity_threshold": app.state.support_similarity_threshold,
                "output_sanitized": safe != answer,
            },
        }

    from scripts.partd_rag_grounded_answers import (
        expand_query_for_policy_retrieval, bm25_scores
    )
    dense_order = [doc_ids.index(doc_id) for doc_id in dense_ids]
    bm_scores = bm25_scores(payload.message, indexed_texts)
    bm_order = list(np.argsort(-bm_scores, kind="stable"))
    fused = {}
    for rank, idx in enumerate(dense_order[:10], start=1):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank)
    for rank, idx in enumerate(bm_order[:10], start=1):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank)
    candidates = sorted(fused, key=lambda idx: -fused[idx])[:10]
    expanded_query = expand_query_for_policy_retrieval(payload.message)
    pairs = [(expanded_query, indexed_texts[idx]) for idx in candidates]
    cross_scores = np.asarray(
        app.state.support_cross_encoder.predict(pairs), dtype=float
    )
    best_idx = candidates[int(np.argmax(cross_scores))]
    best = docs[best_idx]
    answer = (
        f"According to policy {best['doc_id']}: {best['text']}"
    )
    safe = sanitize_response(answer)
    sources = [best["doc_id"]]
    route = "hybrid_rrf_top10_cross_encoder"
    _record(endpoint, started, "partD-hybrid-rag-v2",
            prediction=route, confidence=float(dense_score))
    return {
        "answer": safe, "refused": False, "sources": sources,
        "guardrail_decisions": {
            "prompt_injection": decisions,
            "content_route": content["decision"],
            "retrieval": route,
            "dense_cosine_similarity": round(float(dense_score), 4),
            "similarity_threshold": app.state.support_similarity_threshold,
            "output_sanitized": safe != answer,
        },
    }


@app.get("/metrics")
def metrics():
    values = np.asarray(list(app.state.latencies_ms), dtype=float)
    flags = list(app.state.recent_cancel_flags)
    return {
        "total_predictions": app.state.prediction_count,
        "errors": app.state.error_count,
        "last_100_cancel_risk_flagged_share": (
            float(np.mean(flags)) if flags else 0.0
        ),
        "latency_observations": int(len(values)),
        "latency_ms": {
            f"p{p}": round(float(np.percentile(values, p)), 3) if len(values) else None
            for p in (50, 95, 99)
        },
    }
