"""Leakage-aware shared feature engineering for Parts B1 and B2."""
from __future__ import annotations
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

FORBIDDEN_FEATURES = {"order_id", "customer_id", "delivery_time_min", "cancelled", "refund_issued", "order_ts"}

def add_order_features(frame: pd.DataFrame, restaurant_frequency: dict | None = None) -> pd.DataFrame:
    """Add order-time features; frequency map must be learned on training rows."""
    x = frame.copy()
    ts = pd.to_datetime(x["order_ts"], errors="coerce")
    x["order_hour"] = ts.dt.hour.fillna(0).astype(int)
    x["order_dayofweek"] = ts.dt.dayofweek.fillna(0).astype(int)
    x["is_peak_hour"] = x["order_hour"].between(19, 21).astype(int)
    x["restaurant_frequency"] = x["restaurant_id"].map(restaurant_frequency or {}).fillna(0).astype(float)
    # Availability assumptions: quoted prep time and live rider load are known at ETA display.
    return x

def build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=True)),
    ])
    return ColumnTransformer([("num", num_pipe, numeric), ("cat", cat_pipe, categorical)], remainder="drop")

def make_model_frame(train: pd.DataFrame, other: pd.DataFrame):
    freq = train["restaurant_id"].value_counts(normalize=True).to_dict()
    a, b = add_order_features(train, freq), add_order_features(other, freq)
    drop = [c for c in (FORBIDDEN_FEATURES | {"order_ts"}) if c in a.columns]
    return a.drop(columns=drop), b.drop(columns=drop), freq

def leakage_register(columns: list[str]) -> pd.DataFrame:
    reasons = {
        "order_id": "Unique identifier; no generalisable order-time signal.",
        "customer_id": "Identifier; customer behaviour is not used in this order-time model.",
        "delivery_time_min": "Target leakage: the ETA outcome itself.",
        "cancelled": "Outcome occurs after prediction time.",
        "refund_issued": "Direct post-outcome leakage; generator derives it from cancellation.",
        "order_ts": "Raw timestamp excluded after extracting hour, weekday and peak-hour features.",
        "prep_time_min": "Kept: assumed to be the restaurant's quoted preparation estimate.",
        "rider_load": "Kept: assumed to be the live dispatch load at ETA display.",
    }
    return pd.DataFrame([{"column": c,
        "decision": "EXCLUDE" if c in FORBIDDEN_FEATURES else ("TRANSFORM" if c == "order_ts" else "KEEP"),
        "reason": reasons.get(c, "Available order-time feature.")} for c in columns])
