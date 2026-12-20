"""Generate Part E fairness, privacy inventory and human-oversight evidence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    test = pd.read_csv(ROOT / "data" / "test.csv")
    model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")
    threshold = float(json.loads((ROOT / "models" / "cancel_threshold.json").read_text())["threshold"])
    y = test["cancelled"].astype(int).to_numpy()
    pred_prob = model.predict_proba(test)[:, 1]
    pred = (pred_prob >= threshold).astype(int)

    rows = []
    for city in sorted(test["city"].dropna().unique()):
        mask = test["city"].eq(city).to_numpy()
        yt, yp = y[mask], pred[mask]
        tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        rows.append({
            "city": city, "n": int(mask.sum()), "positives": int(yt.sum()),
            "selection_rate": float(yp.mean()),
            "tpr": float(tp / (tp + fn)) if tp + fn else np.nan,
            "fpr": float(fp / (fp + tn)) if fp + tn else np.nan,
            "precision": float(tp / (tp + fp)) if tp + fp else np.nan,
        })
    fair = pd.DataFrame(rows)
    rates = fair["selection_rate"]
    dpd = float(rates.max() - rates.min())
    ratio = float(rates.min() / rates.max()) if rates.max() else np.nan
    tprs = fair["tpr"].dropna()
    eod = float(tprs.max() - tprs.min()) if len(tprs) else np.nan
    fair["selection_ratio_lowest_highest"] = ratio
    fair["demographic_parity_difference"] = dpd
    fair["equal_opportunity_difference"] = eod
    fair["selection_ratio_below_0_80"] = bool(ratio < 0.80) if np.isfinite(ratio) else True

    privacy = []
    csv_files = ["orders.csv", "customers.csv", "restaurants.csv",
                 "interactions.csv", "tickets.csv", "anomaly_truth.csv"]
    for filename in csv_files:
        path = ROOT / "data" / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path, nrows=2)
        for col in frame.columns:
            low = col.lower()
            if low.endswith("_id") or low in {"order_id", "customer_id", "restaurant_id", "ticket_id", "user_id"}:
                classification, decision = "direct identifier", "exclude from serving logs; restrict access"
            elif low in {"city", "order_ts", "timestamp", "phone", "email"}:
                classification, decision = "quasi-identifier", "minimise; generalise or redact where not needed"
            elif low in {"message", "text", "ticket_text"}:
                classification, decision = "potentially identifying free text", "do not copy into prediction logs; redact before analytics"
            else:
                classification, decision = "non-identifying feature/attribute", "retain only for stated project purpose"
            privacy.append({"file": filename, "column_or_key": col,
                            "classification": classification, "decision": decision})
    for filename in ["help_center.json", "golden_set.json"]:
        path = ROOT / "data" / filename
        if not path.exists():
            continue
        obj = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(obj, list) and obj:
            keys = sorted({k for item in obj if isinstance(item, dict) for k in item})
        elif isinstance(obj, dict):
            keys = sorted(obj)
        else:
            keys = ["(scalar/array value)"]
        for key in keys:
            privacy.append({"file": filename, "column_or_key": key,
                            "classification": "non-identifying synthetic policy/evaluation content",
                            "decision": "retain; do not place user prompts or personal data in this corpus"})
    privacy_df = pd.DataFrame(privacy)

    # The Part B OOF cost sweep selects 0.10 as the minimum-cost threshold.
    # Low/medium/high risk bands use the adjacent evaluated thresholds 0.08 and 0.20.
    oversight = pd.DataFrame([
        {"risk_band": "low", "probability": "below 0.08", "action": "No action; continue normal fulfilment."},
        {"risk_band": "medium", "probability": "0.08 to below 0.20", "action": "Proactive confirmation; do not cancel automatically."},
        {"risk_band": "high", "probability": "0.20 or above", "action": "Route to human support/operations for review; no automatic adverse action."},
    ])

    reports = ROOT / "reports"
    docs = ROOT / "docs"
    reports.mkdir(exist_ok=True)
    docs.mkdir(exist_ok=True)
    fair.to_csv(reports / "partE_fairness_by_city.csv", index=False)
    privacy_df.to_csv(reports / "partE_privacy_inventory.csv", index=False)
    oversight.to_csv(reports / "partE_human_oversight.csv", index=False)

    def md_table(df):
        return df.to_markdown(index=False)
    report = [
        "# Part E — Responsible AI evidence", "",
        f"Chosen cancellation threshold: **{threshold:.2f}**, selected using Part B training out-of-fold cost sweep.",
        "", "## City-level fairness metrics", "", md_table(fair),
        "", f"- Demographic parity difference (max-min selection rate): **{dpd:.4f}**.",
        f"- Equal opportunity difference (max-min TPR): **{eod:.4f}**.",
        f"- Selection ratio (lowest/highest city selection rate): **{ratio:.4f}**; ratios below 0.80 are flagged for review.",
        "", "These are synthetic city groups, not protected demographic classes. City sample sizes and positive counts are limited; TPR and precision are unstable where cancellation positives are few. A disparity is a diagnostic, not proof of unlawful discrimination. Mitigation: inspect data quality and segment error causes, collect more representative validation data, calibrate where justified, and use human review rather than city-specific automatic thresholds. This can reduce operational efficiency and increase review workload.",
        "", "## Privacy inventory", "", md_table(privacy_df),
        "", "Direct identifiers identify a record/person; quasi-identifiers can identify someone when combined. Pseudonymisation replaces direct identifiers with controlled tokens but allows re-linkage using a separately protected key. Anonymisation irreversibly removes the ability to identify a person with reasonable means. Logs in this project contain no raw request body or customer/order identifier.",
        "", "## Human oversight bands", "", md_table(oversight),
        "", "The Part B threshold sweep reports a selected threshold of 0.10 and estimated cost per 1,000 orders; these are offline synthetic estimates, not guaranteed real-world costs. Risk bands are operational triage guidance, not automatic cancellation decisions.",
    ]
    (docs / "responsible_ai_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Fairness rows: {len(fair)} cities; DPD={dpd:.4f}; EOD={eod:.4f}; selection ratio={ratio:.4f}")
    print(f"Privacy inventory rows: {len(privacy_df)}")
    print("Responsible AI report created.")


if __name__ == "__main__":
    main()
