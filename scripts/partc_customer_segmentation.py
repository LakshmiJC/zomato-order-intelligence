"""Part C, Task 1: customer segmentation.

Run from the repository root:
    python scripts/partc_customer_segmentation.py

Uses only the four behavioural features specified in the capstone brief.
K-Means is fitted for K=2..7 with 10 initialisations and random_state=42.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

FEATURES = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
]
K_VALUES = range(2, 8)
RANDOM_STATE = 42


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    """Minimum inter-cluster distance divided by maximum cluster diameter."""
    groups = [X[labels == label] for label in np.unique(labels)]
    if len(groups) < 2:
        return float("nan")

    max_diameter = 0.0
    for group in groups:
        if len(group) > 1:
            max_diameter = max(max_diameter, float(np.max(pdist(group))))

    if max_diameter == 0:
        return float("inf")

    min_separation = float("inf")
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            separation = float(np.min(cdist(groups[i], groups[j])))
            min_separation = min(min_separation, separation)

    return min_separation / max_diameter


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    input_path = DATA / "customers.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Required input not found: {input_path}")

    customers = pd.read_csv(input_path)
    missing_columns = [column for column in FEATURES if column not in customers.columns]
    if missing_columns:
        raise ValueError(f"customers.csv is missing required columns: {missing_columns}")
    if customers[FEATURES].isna().any().any():
        raise ValueError("Behavioural features contain missing values; investigate before clustering.")

    X_original = customers[FEATURES].astype(float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_original)

    metric_rows = []
    fitted_models = {}
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X_scaled)
        metric_rows.append({
            "k": k,
            "wcss_inertia": float(model.inertia_),
            "dunn_index": dunn_index(X_scaled, labels),
            "iterations": int(model.n_iter_),
        })
        fitted_models[k] = (model, labels)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(REPORTS / "partc_kmeans_metrics.csv", index=False)

    # The highest Dunn index is the initial selection; review the WCSS elbow too.
    selected_k = int(metrics.loc[metrics["dunn_index"].idxmax(), "k"])
    selected_model, selected_labels = fitted_models[selected_k]

    labelled = customers.copy()
    labelled["segment_id"] = selected_labels
    labelled.to_csv(DATA / "customer_segments.csv", index=False)

    profile_rows = []
    for segment_id, group in labelled.groupby("segment_id"):
        row = {"segment_id": int(segment_id), "customer_count": int(len(group))}
        row.update({f"{feature}_mean": float(group[feature].mean()) for feature in FEATURES})
        profile_rows.append(row)
    profile_df = pd.DataFrame(profile_rows).sort_values("segment_id")
    profile_df.to_csv(REPORTS / "partc_segment_profiles.csv", index=False)

    pca = PCA(n_components=4)
    pca.fit(X_scaled)
    pca_df = pd.DataFrame({
        "component": [f"PC{i}" for i in range(1, 5)],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_explained_variance": np.cumsum(pca.explained_variance_ratio_),
    })
    pca_df.to_csv(REPORTS / "partc_pca_variance.csv", index=False)

    joblib.dump(
        {"scaler": scaler, "kmeans": selected_model, "features": FEATURES, "selected_k": selected_k},
        MODELS / "customer_segmentation_pipeline.joblib",
    )

    lines = [
        "# Part C — Customer segmentation",
        "",
        "## Method",
        "",
        f"- Input: data/customers.csv ({len(customers)} customers).",
        f"- Features: {', '.join(FEATURES)}.",
        "- Preprocessing: StandardScaler fitted to the four behavioural features.",
        "- Algorithm: K-Means, K=2 through K=7, n_init=10, random_state=42.",
        "- WCSS is reported as the fitted K-Means inertia.",
        "- Dunn index is minimum inter-cluster Euclidean distance divided by maximum within-cluster diameter, calculated in standardised feature space.",
        "",
        "## K selection metrics",
        "",
        metrics.to_markdown(index=False, floatfmt=".6f"),
        "",
        f"## Selected solution: K={selected_k}",
        "",
        "The script initially selects the K with the highest Dunn index. Review the WCSS decrease across K as the complementary elbow diagnostic; justify the final business choice using both metrics.",
        "",
        "## Segment profiles",
        "",
        profile_df.to_markdown(index=False, floatfmt=".4f"),
        "",
        "All profile means are reported in original feature units, not standardised units.",
        "",
        "## PCA explained variance",
        "",
        pca_df.to_markdown(index=False, floatfmt=".6f"),
        "",
        f"Total explained variance: {pca.explained_variance_ratio_.sum():.6f}.",
        "",
        "## Reproducibility",
        "",
        "Run from the repository root: python scripts/partc_customer_segmentation.py",
        "Outputs: reports/partc_kmeans_metrics.csv, reports/partc_segment_profiles.csv, reports/partc_pca_variance.csv, data/customer_segments.csv, and models/customer_segmentation_pipeline.joblib.",
        "",
        "## Interpretation",
        "",
        "Add business-facing segment names and actions after reviewing the computed original-scale profiles. Do not assign names based on segment IDs alone; K-Means cluster IDs are arbitrary.",
        "",
    ]
    (REPORTS / "partc_customer_segmentation.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Customers: {len(customers)}")
    print("\nK-Means metrics:")
    print(metrics.to_string(index=False))
    print(f"\nSelected K by highest Dunn index: {selected_k}")
    print("\nSegment profiles (original feature scale):")
    print(profile_df.to_string(index=False))
    print("\nPCA explained variance:")
    print(pca_df.to_string(index=False))
    print("\nCreated Part C segmentation outputs successfully.")


if __name__ == "__main__":
    main()
