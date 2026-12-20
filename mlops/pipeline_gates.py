"""Part E release gates: data quality, model performance and output validity."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Make project modules importable when this file is run as a script from mlops/.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error


def _gate(name, passed, reason, details=None):
    result = {"gate": name, "passed": bool(passed), "reason": reason, "details": details or {}}
    print(json.dumps(result, sort_keys=True))
    return bool(passed)


def run(data_path=None, force_fail=False):
    data_path = Path(data_path) if data_path else ROOT / "data" / "train.csv"
    train = pd.read_csv(data_path)
    if force_fail:
        # A controlled negative test: corrupt one genuine model input feature.
        train["items"] = 1

    eta = joblib.load(ROOT / "models" / "eta_pipeline.joblib")
    cancel = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    eta_features = eta.named_steps["build_features"].transform(train)
    eta_expected = len(eta_features.columns)
    raw_constant = [c for c in eta_features.columns if eta_features[c].nunique(dropna=True) <= 1]
    y = train["cancelled"].astype(int)
    counts = y.value_counts(normalize=True)
    minority_share = float(counts.min())
    transformed = eta.named_steps["preprocessor"].transform(eta_features)
    matrix = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    no_missing = bool(np.isfinite(matrix).all())
    data_ok = (
        eta_expected == 15 and no_missing and not raw_constant
        and set(y.unique()) == {0, 1} and minority_share >= 0.05
    )
    data_pass = _gate(
        "data_quality", data_ok,
        "expected 15 ETA inputs; imputed matrix finite; binary target; no constant raw feature; minority share >= 5%",
        {"eta_feature_count": eta_expected, "expected_feature_count": 15,
         "finite_after_pipeline_imputation": no_missing,
         "constant_features": raw_constant, "target_values": sorted(map(int, y.unique())),
         "minority_class_share": minority_share, "minimum_minority_share": 0.05},
    )

    eta_train_target = train["delivery_time_min"].astype(float)
    eta_test_target = test["delivery_time_min"].astype(float)
    eta_prediction = eta.predict(test)
    eta_rmse = float(np.sqrt(mean_squared_error(eta_test_target, eta_prediction)))
    baseline = float(np.sqrt(mean_squared_error(
        eta_test_target, np.repeat(float(eta_train_target.mean()), len(test))
    )))
    eta_reduction = 1.0 - eta_rmse / baseline if baseline else 0.0
    probability = cancel.predict_proba(test)[:, 1]
    pr_auc = float(average_precision_score(test["cancelled"].astype(int), probability))
    positive_rate = float(train["cancelled"].mean())
    model_ok = eta_reduction >= 0.30 and pr_auc >= 2.0 * positive_rate and bool(np.isfinite(probability).all())
    model_pass = _gate(
        "model_performance", model_ok,
        "ETA RMSE improvement >= 30%; cancellation PR-AUC >= 2x training positive rate; probabilities finite",
        {"eta_rmse": eta_rmse, "eta_baseline_rmse": baseline,
         "eta_rmse_reduction": eta_reduction, "cancellation_pr_auc": pr_auc,
         "training_positive_rate": positive_rate, "required_pr_auc": 2.0 * positive_rate,
         "probabilities_finite": bool(np.isfinite(probability).all())},
    )

    eta_out = np.asarray(eta_prediction, dtype=float)
    labels = (probability >= float(json.loads(
        (ROOT / "models" / "cancel_threshold.json").read_text()
    )["threshold"])).astype(int)
    output_ok = bool(np.isfinite(eta_out).all() and (eta_out > 0).all()
                     and set(np.unique(labels)).issubset({0, 1}))
    output_pass = _gate(
        "output_validity", output_ok,
        "ETA predictions positive and finite; cancellation labels restricted to 0/1",
        {"eta_min": float(eta_out.min()), "eta_all_positive": bool((eta_out > 0).all()),
         "cancellation_labels": sorted(map(int, np.unique(labels)))},
    )
    all_pass = data_pass and model_pass and output_pass
    print("RELEASE GATES:", "PASS" if all_pass else "FAIL")
    return all_pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--self-test-fail", action="store_true",
                        help="force one feature constant to demonstrate a failing data gate")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.data_path, args.self_test_fail) else 1)
