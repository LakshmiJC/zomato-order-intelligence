"""Shared feature engineering for model training and API serving."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features import add_order_features

ETA_FEATURES = [
    "restaurant_id", "city", "items", "order_value_inr",
    "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used", "order_value_outlier",
    "order_hour", "order_dayofweek", "is_peak_hour",
    "restaurant_frequency",
]
CANCEL_FEATURES = ETA_FEATURES + [
    "hour_sin", "hour_cos", "distance_rain_interaction",
]


def build_features(frame, freq_counts, include_cancel_features=False):
    """Transform raw order columns into the exact Part B model feature order."""
    x = add_order_features(frame.copy(), freq_counts)
    if include_cancel_features:
        x["hour_sin"] = np.sin(2 * np.pi * x["order_hour"] / 24)
        x["hour_cos"] = np.cos(2 * np.pi * x["order_hour"] / 24)
        x["distance_rain_interaction"] = (
            x["distance_km"].fillna(0)
            * x["weather"].astype(str).str.lower()
            .isin(["rain", "heavy_rain"]).astype(int)
        )
    features = CANCEL_FEATURES if include_cancel_features else ETA_FEATURES
    return x[features].copy()
