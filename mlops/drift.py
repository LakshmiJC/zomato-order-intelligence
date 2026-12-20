"""Part E drift detection: train reference vs test and controlled shifted test."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
N_BINS, EPS, RANDOM_SEED = 10, 1e-4, 42
MODEL_FEATURE_STATUS = {c: "model feature" for c in NUMERIC + ["weather"]}

def numeric_values(s):
    return pd.to_numeric(s, errors="coerce").dropna()

def reference_edges(reference):
    values = numeric_values(reference).to_numpy(dtype=float)
    if not values.size:
        raise ValueError("Reference column has no non-missing numeric values.")
    edges = np.unique(np.quantile(values, np.linspace(0, 1, N_BINS + 1)))
    if len(edges) <= 1:
        return np.array([-np.inf, np.inf])
    return np.r_[-np.inf, edges[1:-1], np.inf]

def shares(values, edges):
    counts = np.histogram(values, bins=edges)[0].astype(float)
    if counts.sum() == 0:
        raise ValueError("Cannot calculate PSI for an empty sample.")
    counts[counts == 0] += EPS
    return counts / counts.sum()

def numeric_psi(reference, current):
    ref, cur = numeric_values(reference).to_numpy(float), numeric_values(current).to_numpy(float)
    if not ref.size or not cur.size:
        raise ValueError("PSI requires non-missing values in both samples.")
    edges = reference_edges(pd.Series(ref))
    if len(edges) == 2:
        return 0.0, 1
    expected, actual = shares(ref, edges), shares(cur, edges)
    return float(np.sum((actual - expected) * np.log(actual / expected))), len(edges) - 1

def categorical_psi(reference, current):
    ref = reference.fillna("missing").astype(str).str.strip().str.lower()
    cur = current.fillna("missing").astype(str).str.strip().str.lower()
    rc = np.array([(ref == c).sum() for c in WEATHER_CATEGORIES], dtype=float)
    cc = np.array([(cur == c).sum() for c in WEATHER_CATEGORIES], dtype=float)
    rc[rc == 0] += EPS
    cc[cc == 0] += EPS
    expected, actual = rc / rc.sum(), cc / cc.sum()
    return float(np.sum((actual - expected) * np.log(actual / expected)))

def drift_band(psi):
    if psi < 0.10:
        return "no drift"
    if psi <= 0.20:
        return "monitor"
    return "significant drift"

def make_shifted_test(test):
    shifted = test.copy()
    shifted["distance_km"] = pd.to_numeric(shifted["distance_km"], errors="coerce") + 4.0
    weather = shifted["weather"].fillna("missing").astype(str).str.strip().str.lower()
    target = int(round(0.25 * len(shifted)))
    existing = int((weather == "heavy_rain").sum())
    relabel = target - existing
    if relabel < 0:
        raise ValueError(f"Already {existing} heavy_rain rows; target is {target}.")
    candidates = np.flatnonzero(weather.to_numpy() != "heavy_rain")
    selected = np.random.default_rng(RANDOM_SEED).choice(candidates, size=relabel, replace=False)
    shifted.loc[shifted.index[selected], "weather"] = "heavy_rain"
    final_count = int(shifted["weather"].fillna("missing").astype(str).str.lower().eq("heavy_rain").sum())
    if final_count != target:
        raise AssertionError(f"Expected {target} heavy_rain rows, got {final_count}.")
    return shifted, target, relabel

def compare(reference, current, label):
    rows = []
    for col in NUMERIC:
        ref, cur = numeric_values(reference[col]), numeric_values(current[col])
        ks = ks_2samp(ref, cur, alternative="two-sided", method="auto")
        psi, bins = numeric_psi(ref, cur)
        rows.append({
            "comparison": label, "feature": col, "feature_type": "numeric",
            "model_feature_status": MODEL_FEATURE_STATUS[col],
            "reference_non_missing": len(ref), "current_non_missing": len(cur),
            "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "bins_used": bins, "psi": psi, "drift_status": drift_band(psi)
        })
    psi = categorical_psi(reference["weather"], current["weather"])
    rows.append({
        "comparison": label, "feature": "weather", "feature_type": "categorical",
        "model_feature_status": MODEL_FEATURE_STATUS["weather"],
        "reference_non_missing": int(reference["weather"].notna().sum()),
        "current_non_missing": int(current["weather"].notna().sum()),
        "ks_statistic": np.nan, "ks_p_value": np.nan,
        "bins_used": 4, "psi": psi, "drift_status": drift_band(psi)
    })
    return pd.DataFrame(rows)

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    train, test = pd.read_csv(DATA / "train.csv"), pd.read_csv(DATA / "test.csv")
    required = set(NUMERIC + ["weather"])
    missing = required - set(train.columns) | (required - set(test.columns))
    if missing:
        raise ValueError(f"Missing required drift columns: {sorted(missing)}")
    shifted, target, relabelled = make_shifted_test(test)
    normal = compare(train, test, "train_reference_vs_test")
    stressed = compare(train, shifted, "train_reference_vs_shifted_test")
    result = pd.concat([normal, stressed], ignore_index=True)
    result.to_csv(REPORTS / "partE_drift_metrics.csv", index=False)
    normal_significant = normal.loc[normal.drift_status == "significant drift", "feature"].tolist()
    shifted_significant = stressed.loc[stressed.drift_status == "significant drift", "feature"].tolist()
    rule = ("Investigate retraining when at least two monitored inputs have PSI above 0.20, "
            "or when any input has PSI above 0.20 and a model-performance release gate fails. "
            "Do not retrain automatically from drift statistics alone; validate data quality, "
            "investigate the cause, and evaluate a candidate against the approved holdout.")
    summary = {
        "reference_file": "data/train.csv", "normal_comparison_file": "data/test.csv",
        "reference_rows": len(train), "test_rows": len(test), "shifted_rows": len(shifted),
        "distance_shift_km": 4.0, "weather_target_share": 0.25,
        "weather_target_heavy_rain_rows": target, "weather_rows_relabelled": relabelled,
        "weather_final_heavy_rain_rows": int(shifted.weather.fillna("missing").astype(str).str.lower().eq("heavy_rain").sum()),
        "weather_random_seed": RANDOM_SEED, "numeric_features": NUMERIC,
        "weather_categories": WEATHER_CATEGORIES, "reference_quantile_bins": N_BINS,
        "empty_bin_epsilon": EPS,
        "psi_bands": {"below_0.10": "no drift", "0.10_to_0.20_inclusive": "monitor", "above_0.20": "significant drift"},
        "normal_significant_features": normal_significant,
        "shifted_significant_features": shifted_significant, "retraining_rule": rule
    }
    (REPORTS / "partE_drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Part E — Drift detection", "",
        "## Data and controlled shift",
        f"- Reference: data/train.csv ({len(train):,} rows).",
        f"- Normal comparison: data/test.csv ({len(test):,} rows).",
        f"- Shifted test copy: {len(shifted):,} rows; distance_km increased by exactly 4 km.",
        f"- Weather relabelled with seed 42 until heavy_rain is exactly {target:,} rows (25% rounded); {relabelled:,} rows relabelled. Missing weather rows were eligible.",
        "", "## Method",
        "- Numeric inputs: two-sample Kolmogorov–Smirnov test and PSI using up to 10 reference-quantile bins; duplicate edges are dropped and actual bin counts are reported.",
        "- Missing numeric values are ignored. Empty PSI bins receive an additive 1e-4 count before shares are calculated.",
        "- Weather PSI uses the four fixed categories: clear, rain, heavy_rain and missing.",
        "- promo_used can collapse to one bin because quantile edges coincide; its PSI is zero by definition in that case.",
        "- Model-feature status is reported separately from monitoring status.",
        "", "## Train reference vs test", normal.to_markdown(index=False, floatfmt=".6f"),
        "", "## Train reference vs shifted test", stressed.to_markdown(index=False, floatfmt=".6f"),
        "", "## PSI interpretation", "- PSI below 0.10: no drift.", "- PSI from 0.10 through 0.20: monitor.",
        "- PSI above 0.20: significant drift.", "", "## Retraining rule", rule, "",
        "The shifted dataset is a deliberate stress test, not evidence of production drift. KS p-values are sample-size-sensitive and should be interpreted alongside PSI and model-performance gates."
    ]
    (REPORTS / "partE_drift_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Part E drift analysis completed.")
    print(f"Reference rows: {len(train)} | Test rows: {len(test)}")
    print(f"Shifted heavy_rain: {target}/{len(shifted)} ({target/len(shifted):.2%}); relabelled={relabelled}; seed=42")
    print("\nTrain reference vs test:\n", normal.to_string(index=False))
    print("\nTrain reference vs shifted test:\n", stressed.to_string(index=False))
    print("\nSignificant drift in shifted comparison:", shifted_significant)
    print("Saved reports/partE_drift_metrics.csv, partE_drift_summary.json and partE_drift_report.md")

if __name__ == "__main__":
    main()
