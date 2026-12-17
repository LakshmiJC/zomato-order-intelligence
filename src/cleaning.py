"""Data cleaning and training-only preprocessing helpers for Part A."""
from __future__ import annotations
import pandas as pd

NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]


def _missing_count(df: pd.DataFrame) -> int:
    cols = NUMERIC_IMPUTE + ["weather"]
    return int(df[cols].isna().sum().sum())


def clean_orders(df: pd.DataFrame):
    """Apply the four cleaning steps in the exact order required by the brief.

    Returns (cleaned_frame, step_log). The source order-value and item extremes
    are deliberately retained for the anomaly-detection task in Part C.
    """
    work = df.copy()
    log = [{"stage": "raw", "rows": len(work), "missing_cells": _missing_count(work)}]

    # 1. Remove exact duplicate rows, keeping the first occurrence.
    work = work.drop_duplicates(keep="first").copy()
    log.append({"stage": "after cleaning step 1: exact duplicates", "rows": len(work), "missing_cells": _missing_count(work)})

    # 2. Standardise strings; explicitly convert the literal weather NA.
    work["city"] = work["city"].astype("string").str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    work["weather"] = work["weather"].replace("NA", pd.NA)
    work["weather"] = work["weather"].astype("string").str.strip().str.lower()
    log.append({"stage": "after cleaning step 2: strings and text NA", "rows": len(work), "missing_cells": _missing_count(work)})

    # 3. Parse each date format explicitly; remove INR prefix and thousands separators.
    date_text = work["order_ts"].astype("string").str.strip()
    year_first = pd.to_datetime(date_text, format="%Y-%m-%d %H:%M", errors="coerce")
    day_first = pd.to_datetime(date_text, format="%d/%m/%Y %H:%M", errors="coerce")
    work["order_ts"] = year_first.fillna(day_first)
    value_text = work["order_value_inr"].astype("string").str.replace(r"^INR\s*", "", regex=True).str.replace(",", "", regex=False)
    work["order_value_inr"] = pd.to_numeric(value_text, errors="coerce")
    log.append({"stage": "after cleaning step 3: data types", "rows": len(work), "missing_cells": _missing_count(work)})

    # 4. Remove impossible item counts and negative distances only.
    work = work.loc[(work["items"] >= 1) & (work["distance_km"].isna() | (work["distance_km"] >= 0))].copy()
    log.append({"stage": "after cleaning step 4: impossible values", "rows": len(work), "missing_cells": _missing_count(work)})
    return work.reset_index(drop=True), log


def flag_order_value_outliers(train: pd.DataFrame, test: pd.DataFrame):
    """Flag order-value outliers using fences learned only from training rows."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train_out, test_out = train.copy(), test.copy()
    train_out["order_value_outlier"] = ~train_out["order_value_inr"].between(lower, upper)
    test_out["order_value_outlier"] = ~test_out["order_value_inr"].between(lower, upper)
    return train_out, test_out, {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": float(lower), "upper": float(upper)}


def impute_from_training(train: pd.DataFrame, test: pd.DataFrame):
    """Impute numeric columns with train medians and weather with train mode."""
    train_out, test_out = train.copy(), test.copy()
    medians = {col: float(train_out[col].median()) for col in NUMERIC_IMPUTE}
    weather_mode = str(train_out["weather"].mode(dropna=True).iloc[0])
    for col, value in medians.items():
        train_out[col] = train_out[col].fillna(value)
        test_out[col] = test_out[col].fillna(value)
    train_out["weather"] = train_out["weather"].fillna(weather_mode)
    test_out["weather"] = test_out["weather"].fillna(weather_mode)
    assert train_out[NUMERIC_IMPUTE + ["weather"]].isna().sum().sum() == 0
    assert test_out[NUMERIC_IMPUTE + ["weather"]].isna().sum().sum() == 0
    return train_out, test_out, {"medians": medians, "weather_mode": weather_mode}
