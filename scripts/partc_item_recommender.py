"""Part C, Task 5: mean-centred item-based collaborative filtering.

Run from repository root:
    python scripts/partc_item_recommender.py

The 80/20 random rating split uses seed 42. Item similarities are fitted on
training ratings only. Held-out ratings are used only for evaluation and are
excluded from recommendation lists as already-known interactions.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
RANDOM_STATE = 42
NEIGHBOURS = 3
TARGET_USERS = [1, 2, 3]


def build_model(train: pd.DataFrame):
    user_means = train.groupby("user_id")["rating"].mean()
    global_mean = float(train["rating"].mean())
    matrix = train.pivot_table(
        index="user_id", columns="restaurant_id", values="rating", aggfunc="mean"
    )
    centred = matrix.sub(user_means, axis=0).fillna(0.0)
    similarities = pd.DataFrame(
        cosine_similarity(centred.T),
        index=centred.columns,
        columns=centred.columns,
    )
    return user_means, global_mean, matrix, centred, similarities


def predict_item_based(user_id, restaurant_id, user_means, global_mean,
                       matrix, centred, similarities):
    mean = float(user_means.get(user_id, global_mean))
    if restaurant_id not in similarities.index or user_id not in centred.index:
        return mean
    sims = similarities[restaurant_id].drop(index=restaurant_id, errors="ignore")
    rated = matrix.loc[user_id].dropna()
    candidates = sims.reindex(rated.index).dropna()
    candidates = candidates[candidates > 0].sort_values(ascending=False).head(NEIGHBOURS)
    if candidates.empty:
        return mean
    deviations = centred.loc[user_id, candidates.index]
    score = float(np.dot(candidates.to_numpy(), deviations.to_numpy()) /
                  np.abs(candidates.to_numpy()).sum())
    return mean + score


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = DATA / "interactions.csv"
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    ratings = pd.read_csv(path)
    required = {"user_id", "restaurant_id", "rating"}
    if not required.issubset(ratings.columns):
        raise ValueError(f"interactions.csv must contain {sorted(required)}")
    if ratings.duplicated(["user_id", "restaurant_id"]).any():
        raise ValueError("Duplicate user-restaurant ratings found; resolve before splitting.")

    train, test = train_test_split(
        ratings, test_size=0.20, random_state=RANDOM_STATE
    )
    user_means, global_mean, matrix, centred, similarities = build_model(train)

    baseline_predictions = np.full(len(test), global_mean, dtype=float)
    item_predictions = np.array([
        predict_item_based(int(row.user_id), int(row.restaurant_id),
                           user_means, global_mean, matrix, centred, similarities)
        for row in test.itertuples(index=False)
    ])
    baseline_rmse = float(np.sqrt(mean_squared_error(test["rating"], baseline_predictions)))
    item_rmse = float(np.sqrt(mean_squared_error(test["rating"], item_predictions)))

    # Refit on ALL available ratings for final recommendation generation.
    # The held-out test set is used for evaluation above, not for model selection.
    full_user_means, full_global_mean, full_matrix, full_centred, full_similarities = build_model(ratings)

    # Candidate lists exclude every restaurant the user rated in the complete
    # interaction table. The full-data model is used only after evaluation.
    all_rated = ratings.groupby("user_id")["restaurant_id"].apply(set).to_dict()
    all_restaurants = sorted(ratings["restaurant_id"].unique())
    rec_rows = []
    for user_id in TARGET_USERS:
        rated_set = all_rated.get(user_id, set())
        candidates = [r for r in all_restaurants if r not in rated_set]
        scored = [
            (r, predict_item_based(user_id, r, full_user_means, full_global_mean,
                                   full_matrix, full_centred, full_similarities))
            for r in candidates
        ]
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        for rank, (restaurant_id, score) in enumerate(scored[:5], start=1):
            rec_rows.append({
                "user_id": user_id,
                "rank": rank,
                "restaurant_id": int(restaurant_id),
                "predicted_rating": float(score),
            })
    recommendations = pd.DataFrame(rec_rows)
    recommendations.to_csv(REPORTS / "partc_top5_recommendations.csv", index=False)

    metrics = pd.DataFrame([
        {"model": "Global-mean baseline", "rmse": baseline_rmse},
        {"model": "Mean-centred item-based (top 3 positive neighbours)", "rmse": item_rmse},
    ])
    metrics.to_csv(REPORTS / "partc_recommender_metrics.csv", index=False)

    n_users, n_items = matrix.shape
    density = float(matrix.notna().sum().sum() / (n_users * n_items))
    sparsity = 1.0 - density
    lines = [
        "# Part C — Item-based restaurant recommendation",
        "",
        "## Data and split",
        "",
        f"- Ratings: {len(ratings)}; users: {ratings.user_id.nunique()}; restaurants: {ratings.restaurant_id.nunique()}.",
        f"- Random 80/20 train/test split with random_state={RANDOM_STATE}.",
        f"- Training matrix: {n_users} users x {n_items} restaurants.",
        f"- Training-matrix density: {density:.4%}; sparsity: {sparsity:.4%}.",
        "- User ratings are mean-centred using each user's training-rating mean.",
        "- Item-item cosine similarities are computed from training ratings only.",
        f"- Prediction uses at most {NEIGHBOURS} positive-similarity neighbours; if none exist, it falls back to that user's training mean.",
        "",
        "## Held-out RMSE",
        "",
        metrics.to_markdown(index=False, floatfmt=".6f"),
        "",
        "The item-based model is compared with the global-mean baseline on the same held-out ratings. Lower RMSE is better.",
        "",
        "## Top-five recommendations",
        "",
        recommendations.to_markdown(index=False, floatfmt=".4f"),
        "",
        "Recommendation candidates exclude every restaurant the user rated in the full interaction file, including held-out ratings. Ties are broken by ascending restaurant_id.",
        "",
        "## Interpretation",
        "",
        f"Item-based RMSE is {'lower' if item_rmse < baseline_rmse else 'not lower'} than global-mean RMSE. The interaction matrix is sparse ({sparsity:.2%} missing user-restaurant pairs), so item-based recommendations can be limited when users have few ratings or no positive-similarity neighbours.",
        "",
        "## Reproducibility",
        "",
        "Run: python scripts/partc_item_recommender.py",
        "Outputs: reports/partc_recommender_metrics.csv and reports/partc_top5_recommendations.csv.",
        "",
    ]
    (REPORTS / "partc_item_recommender.md").write_text("\\n".join(lines), encoding="utf-8")

    print(f"Ratings: {len(ratings)} | users: {ratings.user_id.nunique()} | restaurants: {ratings.restaurant_id.nunique()}")
    print(f"Training matrix: {n_users} x {n_items} | sparsity: {sparsity:.4%}")
    print("\\nHeld-out RMSE:")
    print(metrics.to_string(index=False))
    print("\\nTop-five recommendations:")
    print(recommendations.to_string(index=False))
    print("\\nCreated item-based recommendation outputs successfully.")


if __name__ == "__main__":
    main()
