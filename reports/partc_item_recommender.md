# Part C — Item-based restaurant recommendation

## Data and split

- Ratings: 19685; users: 2995; restaurants: 80.
- Random 80/20 train/test split with random_state=42.
- Training matrix: 2977 users x 80 restaurants.
- Training-matrix density: 6.6124%; sparsity: 93.3876%.
- User ratings are mean-centred using each user's training-rating mean.
- Item-item cosine similarities are computed from training ratings only.
- Prediction uses at most 10 positive-similarity neighbours; if none exist, it falls back to that user's training mean.

## Held-out RMSE

| model                                                |     rmse |
|:-----------------------------------------------------|---------:|
| Global-mean baseline                                 | 1.170634 |
| Mean-centred item-based (top 10 positive neighbours) | 0.994519 |

The item-based model is compared with the global-mean baseline on the same held-out ratings. Lower RMSE is better.

## Top-five recommendations

|   user_id |   rank |   restaurant_id |   predicted_rating |
|----------:|-------:|----------------:|-------------------:|
|    1.0000 | 1.0000 |         35.0000 |             4.7148 |
|    1.0000 | 2.0000 |         44.0000 |             4.7057 |
|    1.0000 | 3.0000 |         77.0000 |             4.6627 |
|    1.0000 | 4.0000 |         36.0000 |             4.6468 |
|    1.0000 | 5.0000 |         68.0000 |             4.6444 |
|    2.0000 | 1.0000 |         66.0000 |             4.1176 |
|    2.0000 | 2.0000 |         64.0000 |             4.1037 |
|    2.0000 | 3.0000 |         13.0000 |             4.1005 |
|    2.0000 | 4.0000 |         32.0000 |             4.1003 |
|    2.0000 | 5.0000 |         11.0000 |             4.0576 |
|    3.0000 | 1.0000 |         79.0000 |             2.8261 |
|    3.0000 | 2.0000 |         62.0000 |             2.6909 |
|    3.0000 | 3.0000 |         45.0000 |             2.6737 |
|    3.0000 | 4.0000 |         38.0000 |             2.6534 |
|    3.0000 | 5.0000 |         21.0000 |             2.6056 |

Recommendation candidates exclude every restaurant the user rated in the full interaction file, including held-out ratings. Ties are broken by ascending restaurant_id.

## Interpretation

Item-based RMSE is lower than global-mean RMSE. The interaction matrix is sparse (93.39% missing user-restaurant pairs), so item-based recommendations can be limited when users have few ratings or no positive-similarity neighbours.

## Reproducibility

Run: python scripts/partc_item_recommender.py
Outputs: reports/partc_recommender_metrics.csv and reports/partc_top5_recommendations.csv.
