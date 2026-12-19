"""Compare training reference data with test and deliberately shifted samples.

Numeric drift: two-sample Kolmogorov-Smirnov test and PSI.
Categorical drift: PSI over category proportions.
The deliberately shifted sample is a controlled demonstration, not production data.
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
EPS = 1e-6


def numeric_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    quantiles = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(quantiles) < 3:
        return 0.0
    quantiles[0] = -np.inf
    quantiles[-1] = np.inf
    ref_pct = np.histogram(ref, bins=quantiles)[0] / max(1, len(ref))
    cur_pct = np.histogram(cur, bins=quantiles)[0] / max(1, len(cur))
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    ref = reference.fillna("__MISSING__").astype(str).str.lower()
    cur = current.fillna("__MISSING__").astype(str).str.lower()
    categories = sorted(set(ref) | set(cur))
    ref_pct = np.array([(ref == x).mean() for x in categories], dtype=float)
    cur_pct = np.array([(cur == x).mean() for x in categories], dtype=float)
    ref_pct = np.clip(ref_pct, EPS, None)
    cur_pct = np.clip(cur_pct, EPS, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compare(reference: pd.DataFrame, current: pd.DataFrame, label: str):
    rows = []
    for col in NUMERIC:
        ref = pd.to_numeric(reference[col], errors="coerce").dropna()
        cur = pd.to_numeric(current[col], errors="coerce").dropna()
        stat = ks_2samp(ref, cur)
        psi = numeric_psi(ref, cur)
        rows.append({
            "comparison": label, "feature": col, "feature_type": "numeric",
            "ks_statistic": float(stat.statistic), "ks_p_value": float(stat.pvalue),
            "psi": psi,
        })
    for col in CATEGORICAL:
        rows.append({
            "comparison": label, "feature": col, "feature_type": "categorical",
            "ks_statistic": np.nan, "ks_p_value": np.nan,
            "psi": categorical_psi(reference[col], current[col]),
        })
    return rows


def main():
    REPORTS.mkdir(exist_ok=True)
    train = pd.read_csv(DATA / "train_imputed.csv")
    test = pd.read_csv(DATA / "test_imputed.csv")
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] * 1.8 + 1.0
    rng = np.random.default_rng(2026)
    shifted["weather"] = rng.choice(
        ["heavy_rain", "rain", "clear"],
        size=len(shifted), p=[0.65, 0.25, 0.10],
    )

    rows = compare(train, test, "train_reference_vs_test")
    rows += compare(train, shifted, "train_reference_vs_simulated_shift")
    result = pd.DataFrame(rows)
    result.to_csv(REPORTS / "partE_drift_metrics.csv", index=False)

    # Monitoring policy: PSI >= 0.20 is material; PSI >= 0.10 is a warning.
    # Request retraining investigation when at least two inputs are material,
    # or any material drift coincides with a monitored model-quality regression.
    material = result[result.psi >= 0.20]
    shifted_material = material[
        material.comparison == "train_reference_vs_simulated_shift"
    ]
    summary = {
        "reference_rows": len(train),
        "test_rows": len(test),
        "simulated_shift_rows": len(shifted),
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "psi_bands": {"below_0.10": "low", "0.10_to_below_0.20": "warning", "0.20_or_more": "material"},
        "retraining_investigation_rule": "Investigate retraining when at least two monitored features have PSI >= 0.20, or when any material drift coincides with a model-quality gate failure. Do not retrain automatically on PSI alone.",
        "simulated_shift_material_features": shifted_material.feature.tolist(),
    }
    (REPORTS / "partE_drift_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    lines = [
        "# Part E — Data drift analysis", "",
        f"- Reference training rows: {len(train)}",
        f"- Held-out comparison rows: {len(test)}",
        f"- Simulated shifted rows: {len(shifted)}",
        "",
        "## Method",
        "- Numeric inputs: two-sample Kolmogorov–Smirnov statistic/p-value and decile-binned PSI; bin edges are learned from the training reference.",
        "- Weather: categorical PSI over the union of reference/current categories.",
        "- PSI uses a small epsilon to avoid log-zero values.",
        "",
        "## Results",
        result.to_markdown(index=False, floatfmt=".5f"),
        "",
        "## Monitoring and retraining rule",
        summary["retraining_investigation_rule"],
        "",
        "PSI bands: below 0.10 low; 0.10 to below 0.20 warning; 0.20 or above material. The shifted dataset is an intentional stress test, not evidence that production data has drifted. KS p-values are sensitive to sample size and should be interpreted with effect size/PSI and model performance.",
    ]
    (REPORTS / "partE_drift_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(result.to_string(index=False))
    print("\nSummary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
