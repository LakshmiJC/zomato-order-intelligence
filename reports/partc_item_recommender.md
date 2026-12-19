# Part C — Item-based restaurant recommendation\n\n## Data and split\n\n- Ratings: 19685; users: 2995; restaurants: 80.\n- Random 80/20 train/test split with random_state=42.\n- Training matrix: 2977 users x 80 restaurants.\n- Training-matrix density: 6.6124%; sparsity: 93.3876%.\n- User ratings are mean-centred using each user's training-rating mean.\n- Item-item cosine similarities are computed from training ratings only.\n- Prediction uses at most 3 positive-similarity neighbours; if none exist, it falls back to that user's training mean.\n\n## Held-out RMSE\n\n| model                                               |     rmse |
|:----------------------------------------------------|---------:|
| Global-mean baseline                                | 1.170634 |
| Mean-centred item-based (top 3 positive neighbours) | 0.995844 |\n\nThe item-based model is compared with the global-mean baseline on the same held-out ratings. Lower RMSE is better.\n\n## Top-five recommendations\n\n|   user_id |   rank |   restaurant_id |   predicted_rating |
|----------:|-------:|----------------:|-------------------:|
|    1.0000 | 1.0000 |         77.0000 |             4.7928 |
|    1.0000 | 2.0000 |         35.0000 |             4.7841 |
|    1.0000 | 3.0000 |         44.0000 |             4.7783 |
|    1.0000 | 4.0000 |         74.0000 |             4.7760 |
|    1.0000 | 5.0000 |         36.0000 |             4.7463 |
|    2.0000 | 1.0000 |         66.0000 |             4.1176 |
|    2.0000 | 2.0000 |         64.0000 |             4.1037 |
|    2.0000 | 3.0000 |         13.0000 |             4.1005 |
|    2.0000 | 4.0000 |         32.0000 |             4.1003 |
|    2.0000 | 5.0000 |         11.0000 |             4.0576 |
|    3.0000 | 1.0000 |         79.0000 |             2.8261 |
|    3.0000 | 2.0000 |         62.0000 |             2.6909 |
|    3.0000 | 3.0000 |         45.0000 |             2.6737 |
|    3.0000 | 4.0000 |         38.0000 |             2.6534 |
|    3.0000 | 5.0000 |         21.0000 |             2.6056 |\n\nRecommendation candidates exclude every restaurant the user rated in the full interaction file, including held-out ratings. Ties are broken by ascending restaurant_id.\n\n## Interpretation\n\nItem-based RMSE is lower than global-mean RMSE. The interaction matrix is sparse (93.39% missing user-restaurant pairs), so item-based recommendations can be limited when users have few ratings or no positive-similarity neighbours.\n\n## Reproducibility\n\nRun: python scripts/partc_item_recommender.py\nOutputs: reports/partc_recommender_metrics.csv and reports/partc_top5_recommendations.csv.\n