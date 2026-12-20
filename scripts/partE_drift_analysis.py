"""Assignment-aligned Part E drift analysis.

Reference: data/train.csv; normal comparison: data/test.csv.
Stress test: add 4 km to distance and randomly assign exactly 25% of
shifted rows to heavy_rain (seed 42), with missing weather rows eligible.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
NUMERIC = [
    "items", "order_value_inr", "distance_km",
    "prep_time_min", "rider_load", "promo_used",
]
CATEGORICAL = ["weather"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _numeric_bins(reference: pd.Series, bins: int = 10) -> np.ndarray:
    values = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    if not len(values):
        return np.array([-np.inf, np.inf])
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    if len(edges) == 1:
        return np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def numeric_psi(reference: pd.Series, current: pd.Series, bins: int = 10):
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    edges = _numeric_bins(pd.Series(ref), bins=bins)
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    # Add the specified epsilon to empty/small bins, then normalise shares.
    ref_pct = (ref_counts + EPS) / (ref_counts.sum() + EPS * len(ref_counts))
    cur_pct = (cur_counts + EPS) / (cur_counts.sum() + EPS * len(cur_counts))
    psi = float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))
    return psi, int(len(edges) - 1)


def _weather_values(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.strip().str.lower()
    return values.fillna("missing").replace("", "missing")


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    ref = _weather_values(reference)
    cur = _weather_values(current)
    ref_pct = np.array([(ref == category).mean() for category in WEATHER_CATEGORIES], dtype=float)
    cur_pct = np.array([(cur == category).mean() for category in WEATHER_CATEGORIES], dtype=float)
    ref_pct = (ref_pct + EPS) / (ref_pct.sum() + EPS * len(ref_pct))
    cur_pct = (cur_pct + EPS) / (cur_pct.sum() + EPS * len(cur_pct))
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def drift_status(psi: float) -> str:
    if psi < 0.10:
        return "no drift"
    if psi <= 0.20:
        return "monitor"
    return "significant drift"


def compare(reference: pd.DataFrame, current: pd.DataFrame, label: str):
    rows = []
    for col in NUMERIC:
        ref = pd.to_numeric(reference[col], errors="coerce").dropna()
        cur = pd.to_numeric(current[col], errors="coerce").dropna()
        stat = ks_2samp(ref, cur) if len(ref) and len(cur) else None
        psi, bins_used = numeric_psi(reference[col], current[col])
        rows.append({
            "comparison": label,
            "feature": col,
            "feature_type": "numeric",
            "model_feature_status": "model feature",
            "reference_non_missing": int(ref.size),
            "current_non_missing": int(cur.size),
            "ks_statistic": float(stat.statistic) if stat else np.nan,
            "ks_p_value": float(stat.pvalue) if stat else np.nan,
            "bins_used": bins_used,
            "psi": psi,
            "drift_status": drift_status(psi),
        })
    for col in CATEGORICAL:
        ref = _weather_values(reference[col])
        cur = _weather_values(current[col])
        psi = categorical_psi(reference[col], current[col])
        rows.append({
            "comparison": label,
            "feature": col,
            "feature_type": "categorical",
            "model_feature_status": "model feature",
            "reference_non_missing": int(reference[col].notna().sum()),
            "current_non_missing": int(current[col].notna().sum()),
            "ks_statistic": np.nan,
            "ks_p_value": np.nan,
            "bins_used": len(WEATHER_CATEGORIES),
            "psi": psi,
            "drift_status": drift_status(psi),
        })
    return rows


def make_shifted_test(test: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    shifted = test.copy()
    shifted["distance_km"] = pd.to_numeric(
        shifted["distance_km"], errors="coerce"
    ) + 4.0

    # All rows, including rows with missing weather, are eligible. First remove
    # any pre-existing heavy_rain labels, then select exactly 25% at random.
    original_weather = _weather_values(shifted["weather"])
    weather = original_weather.astype(object).copy()
    weather.loc[weather == "heavy_rain"] = "rain"
    target_count = int(round(0.25 * len(shifted)))
    rng = np.random.default_rng(42)
    chosen = rng.choice(len(shifted), size=target_count, replace=False)
    weather.iloc[chosen] = "heavy_rain"
    shifted["weather"] = weather
    relabelled_count = int((original_weather.to_numpy() != weather.to_numpy()).sum())
    return shifted, int(target_count), relabelled_count


def main():
    REPORTS.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    shifted, target_heavy_rain, relabelled_count = make_shifted_test(test)

    rows = compare(train, test, "train_reference_vs_test")
    rows += compare(train, shifted, "train_reference_vs_shifted_test")
    result = pd.DataFrame(rows)
    result.to_csv(REPORTS / "partE_drift_metrics.csv", index=False)

    normal_significant = result.loc[
        (result.comparison == "train_reference_vs_test")
        & (result.psi > 0.20), "feature"
    ].tolist()
    shifted_significant = result.loc[
        (result.comparison == "train_reference_vs_shifted_test")
        & (result.psi > 0.20), "feature"
    ].tolist()
    summary = {
        "reference_file": "data/train.csv",
        "normal_comparison_file": "data/test.csv",
        "reference_rows": int(len(train)),
        "test_rows": int(len(test)),
        "shifted_rows": int(len(shifted)),
        "distance_shift_km": 4.0,
        "weather_target_share": 0.25,
        "weather_target_heavy_rain_rows": target_heavy_rain,
        "weather_rows_relabelled": relabelled_count,
        "weather_final_heavy_rain_rows": int((shifted["weather"].astype(str) == "heavy_rain").sum()),
        "weather_random_seed": 42,
        "numeric_features": NUMERIC,
        "weather_categories": WEATHER_CATEGORIES,
        "reference_quantile_bins": 10,
        "empty_bin_epsilon": EPS,
        "psi_bands": {
            "below_0.10": "no drift",
            "0.10_to_0.20_inclusive": "monitor",
            "above_0.20": "significant drift",
        },
        "normal_significant_features": normal_significant,
        "shifted_significant_features": shifted_significant,
        "retraining_rule": (
            "Investigate retraining when at least two monitored inputs have PSI above 0.20, "
            "or when any input has PSI above 0.20 and a model-performance release gate fails. "
            "Do not retrain automatically from drift statistics alone; validate data quality, "
            "investigate the cause, and evaluate a candidate against the approved holdout."
        ),
    }
    (REPORTS / "partE_drift_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    lines = [
        "# Part E — Drift detection",
        "",
        "## Data and controlled shift",
        f"- Reference: data/train.csv ({len(train):,} rows).",
        f"- Normal comparison: data/test.csv ({len(test):,} rows).",
        f"- Shifted test copy: {len(shifted):,} rows; distance_km increased by exactly 4 km.",
        f"- Weather relabelled with seed 42; {relabelled_count} labels changed and heavy_rain is exactly {target_heavy_rain} rows (25% rounded). Missing weather rows were eligible.",
        "",
        "## Method",
        "- Numeric inputs: two-sample Kolmogorov–Smirnov test and PSI using up to 10 reference-quantile bins; duplicate edges are dropped and actual bin counts are reported.",
        "- Missing numeric values are ignored. Empty PSI bins receive an additive 1e-4 count before shares are calculated.",
        "- Weather PSI uses the four fixed categories: clear, rain, heavy_rain and missing.",
        "- Model-feature status is reported separately from monitoring status.",
        "",
        "## Train reference vs test",
        result[result.comparison == "train_reference_vs_test"].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## Train reference vs shifted test",
        result[result.comparison == "train_reference_vs_shifted_test"].to_markdown(index=False, floatfmt=".6f"),
        "",
        "## PSI interpretation",
        "- PSI below 0.10: no drift.",
        "- PSI from 0.10 through 0.20: monitor.",
        "- PSI above 0.20: significant drift.",
        "",
        "## Retraining rule",
        summary["retraining_rule"],
        "",
        "The shifted dataset is a deliberate stress test, not evidence of production drift. KS p-values are sample-size-sensitive and should be interpreted alongside PSI and model-performance gates.",
        "",
    ]
    (REPORTS / "partE_drift_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(result.to_string(index=False))
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
