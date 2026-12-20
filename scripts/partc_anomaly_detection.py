"""Part C, Tasks 3-4: order-basket anomaly detection and sensitivity analysis.

Run from the repository root:
    python scripts/partc_anomaly_detection.py

Uses the Part A train/test split (imputed copies are used only to handle
missing predictor values) and evaluates predictions against anomaly_truth.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
RANDOM_STATE = 42


def evaluate(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "method": name,
        "flagged_count": int(np.sum(y_pred)),
        "true_positives": int(np.sum((y_true == 1) & (y_pred == 1))),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    train_path = DATA / "train_imputed.csv"
    test_path = DATA / "test_imputed.csv"
    truth_path = DATA / "anomaly_truth.csv"
    for path in (train_path, test_path, truth_path):
        if not path.exists():
            raise FileNotFoundError(f"Required Part A input is missing: {path}")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    orders = pd.concat([train, test], ignore_index=True)
    if orders["order_id"].duplicated().any():
        raise ValueError("Duplicate order_id values found after combining Part A splits.")

    missing = [c for c in ["order_id", "order_value_inr", *FEATURES] if c not in orders.columns]
    if missing:
        raise ValueError(f"Required order columns are missing: {missing}")

    truth_ids = set(pd.read_csv(truth_path)["order_id"].astype(int))
    y_true = orders["order_id"].astype(int).isin(truth_ids).astype(int).to_numpy()
    if int(y_true.sum()) == 0:
        raise ValueError("No anomaly_truth order IDs matched the combined Part A orders.")

    value = pd.to_numeric(orders["order_value_inr"], errors="coerce").astype(float)
    if value.isna().any():
        raise ValueError("order_value_inr contains missing values even after Part A imputation.")

    # Task 3a: absolute z-score threshold > 3.
    z = (value - value.mean()) / value.std(ddof=0)
    pred_z = (z.abs() > 3).to_numpy()

    # Task 3b: Tukey IQR fences (1.5 * IQR).
    q1, q3 = value.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    pred_iqr = ((value < lower) | (value > upper)).to_numpy()

    # Task 3c: Isolation Forest on the five assignment-specified features.
    X = orders[FEATURES].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError("Isolation Forest features contain missing values after Part A imputation.")
    forest = IsolationForest(contamination=0.01, random_state=RANDOM_STATE)
    pred_if = (forest.fit_predict(X) == -1)

    # Sensitivity analysis: compare the expected outlier fractions.
    if_sensitivity_rows = []
    for contamination in (0.005, 0.01, 0.02):
        sensitivity_forest = IsolationForest(
            contamination=contamination, random_state=RANDOM_STATE
        )
        sensitivity_pred = sensitivity_forest.fit_predict(X) == -1
        if_sensitivity_rows.append(
            evaluate(
                f"Isolation Forest (contamination={contamination:.3f})",
                y_true,
                sensitivity_pred,
            )
        )
    if_sensitivity = pd.DataFrame(if_sensitivity_rows)
    if_sensitivity.insert(0, "contamination", [0.005, 0.01, 0.02])
    if_sensitivity.to_csv(
        REPORTS / "partc_isolation_forest_sensitivity.csv", index=False
    )

    rows = [
        evaluate("Z-score (raw order value, |z| > 3)", y_true, pred_z),
        evaluate("IQR (1.5 x IQR fences)", y_true, pred_iqr),
        evaluate("Isolation Forest (contamination=0.01)", y_true, pred_if),
    ]
    comparison = pd.DataFrame(rows)
    comparison.to_csv(REPORTS / "partc_anomaly_comparison.csv", index=False)

    # Task 4: raw vs log-transformed order value using the same |z| > 3 rule.
    if (value < 0).any():
        raise ValueError("Cannot apply log1p sensitivity analysis to negative order values.")
    log_value = np.log1p(value)
    log_z = (log_value - log_value.mean()) / log_value.std(ddof=0)
    pred_log_z = (log_z.abs() > 3).to_numpy()
    sensitivity = pd.DataFrame([
        evaluate("Z-score on raw order value", y_true, pred_z),
        evaluate("Z-score on log1p(order value)", y_true, pred_log_z),
    ])
    sensitivity.to_csv(REPORTS / "partc_anomaly_sensitivity.csv", index=False)

    predictions = orders[["order_id"]].copy()
    predictions["anomaly_truth"] = y_true
    predictions["zscore_flag"] = pred_z.astype(int)
    predictions["iqr_flag"] = pred_iqr.astype(int)
    predictions["isolation_forest_flag"] = pred_if.astype(int)
    predictions["log_zscore_flag"] = pred_log_z.astype(int)
    predictions.to_csv(DATA / "anomaly_predictions.csv", index=False)

    best = comparison.sort_values(["f1", "precision"], ascending=False).iloc[0]
    lines = [
        "# Part C — Anomaly detection and sensitivity analysis",
        "",
        "## Data and protocol",
        "",
        f"- Orders evaluated: {len(orders)} (combined Part A imputed training and test splits).",
        f"- Ground-truth anomalies matched by order_id: {int(y_true.sum())}.",
        "- Ground truth: data/anomaly_truth.csv.",
        "- Missing predictor values are taken from the Part A training-derived imputed split; no new imputer is fitted here.",
        "",
        "## Method comparison",
        "",
        comparison.to_markdown(index=False, floatfmt=".4f"),
        "",
        "Z-score uses the absolute population z-score of order_value_inr and flags values above 3.",
        "IQR uses Tukey fences at Q1 - 1.5*IQR and Q3 + 1.5*IQR.",
        "Isolation Forest uses items, order_value_inr, distance_km, prep_time_min and rider_load, with contamination=0.01 and random_state=42.",
        "",
        "## Raw versus log-transformed sensitivity",
        "",
        sensitivity.to_markdown(index=False, floatfmt=".4f"),
        "",
        "The log1p transform compresses the right tail of positive order values. This can reduce the influence of extreme high-value baskets on the mean and standard deviation, changing which observations cross the absolute z-score threshold.",
        "",
        "## Isolation Forest contamination sensitivity",
        "",
        if_sensitivity.to_markdown(index=False, floatfmt=".4f"),
        "",
        "The three models use identical features and random_state=42; only the contamination parameter changes. Contamination controls the expected proportion of observations labelled as outliers, so compare flagged volume as well as precision, recall and F1 against the supplied anomaly labels.",
        "",
        "## Provisional selection",
        "",
        f"By F1 on the supplied labelled anomaly IDs, the best of the three evaluated methods is: {best['method']} (F1={best['f1']:.4f}).",
        "Review precision, recall, operational review capacity and the business cost of missed anomalies before deployment; the highest F1 is not automatically the only business consideration.",
        "",
        "## Reproducibility",
        "",
        "Run: python scripts/partc_anomaly_detection.py",
        "Outputs: reports/partc_anomaly_comparison.csv, reports/partc_anomaly_sensitivity.csv, reports/partc_isolation_forest_sensitivity.csv, data/anomaly_predictions.csv, and this report.",
        "",
    ]
    (REPORTS / "partc_anomaly_detection.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Orders evaluated: {len(orders)}")
    print(f"Ground-truth anomaly IDs matched: {int(y_true.sum())}")
    print("\nMethod comparison:")
    print(comparison.to_string(index=False))
    print("\nRaw vs log sensitivity:")
    print(sensitivity.to_string(index=False))
    print("\nIsolation Forest contamination sensitivity:")
    print(if_sensitivity.to_string(index=False))
    print("\nCreated anomaly detection outputs successfully.")


if __name__ == "__main__":
    main()
