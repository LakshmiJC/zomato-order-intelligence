# Part B — Stage 2: cancellation-risk classification

Positive class: cancelled=1. False negative cost is INR 120; false positive cost is INR 15.
Class counts train: {"0": 8941, "1": 627}; test: {"0": 2235, "1": 157}. Never-cancelled dummy test accuracy: 0.9344. No-skill PR-AUC baseline (training positive prevalence): 0.0655.
Accuracy is misleading for a rare positive class because a majority predictor can score well while detecting no cancellations. ROC-AUC may look optimistic under imbalance; PR-AUC focuses on precision and recall for cancellations.
Leakage demonstration OOF ROC-AUC with refund_issued and delivery_time_min: 0.99783. This inflated diagnostic is intentionally excluded from the operational model.
## Leakage demonstration
The leakage demonstration is a separate diagnostic only: train a logistic regression with refund_issued and delivery_time_min to show the artificially inflated ROC-AUC, then exclude both from the operational model. They are unavailable at order time; refund_issued is derived from cancellation.
## Five-fold stratified CV comparison (seed 42)

| approach               |   PR_AUC_mean |   PR_AUC_std |   OOF_PR_AUC |
|:-----------------------|--------------:|-------------:|-------------:|
| logistic_default       |        0.3602 |       0.0214 |       0.3538 |
| logistic_balanced      |        0.356  |       0.0189 |       0.3501 |
| logistic_smote         |        0.3512 |       0.0176 |       0.346  |
| logistic_adasyn        |        0.3487 |       0.018  |       0.3432 |
| random_forest_balanced |        0.3117 |       0.0212 |       0.3076 |
| xgboost_weighted       |        0.2874 |       0.0207 |       0.2811 |
| decision_tree_depth5   |        0.2087 |       0.019  |       0.2155 |
| decision_tree_depth3   |        0.1828 |       0.0093 |       0.1973 |
| decision_tree_depth2   |        0.1658 |       0.0103 |       0.1805 |
| decision_tree_pruned_3 |        0.1433 |       0.0228 |       0.1369 |
| decision_tree_pruned_2 |        0.1046 |       0.0196 |       0.0993 |
| decision_tree_pruned_4 |        0.097  |       0.026  |       0.1105 |
| decision_tree_pruned_0 |        0.0881 |       0.0119 |       0.0867 |
| decision_tree_pruned_1 |        0.0881 |       0.0119 |       0.0867 |

SMOTE and ADASYN are placed inside the imbalanced-learn pipeline, so they operate only on training folds. Validation and test folds are never oversampled.
## Cost threshold sweep from out-of-fold training probabilities

|   threshold |   cost_INR_per_1000 |   precision |     recall |         F1 |
|------------:|--------------------:|------------:|-----------:|-----------:|
|        0.05 |             5802.15 |    0.156986 | 0.797448   | 0.262329   |
|        0.06 |             5413.36 |    0.174102 | 0.76555    | 0.283688   |
|        0.07 |             5153.11 |    0.191392 | 0.730463   | 0.303311   |
|        0.08 |             4950.88 |    0.208491 | 0.704944   | 0.321806   |
|        0.09 |             4963.42 |    0.22121  | 0.658692   | 0.331195   |
|        0.1  |             4899.14 |    0.238066 | 0.628389   | 0.345311   |
|        0.11 |             4947.74 |    0.251701 | 0.590112   | 0.352885   |
|        0.12 |             4985.37 |    0.263236 | 0.562998   | 0.35874    |
|        0.13 |             5076.3  |    0.275604 | 0.527911   | 0.362144   |
|        0.14 |             5085.7  |    0.290264 | 0.508772   | 0.369641   |
|        0.15 |             5143.71 |    0.300294 | 0.488038   | 0.37181    |
|        0.16 |             5209.55 |    0.310381 | 0.467305   | 0.373011   |
|        0.17 |             5181.33 |    0.326901 | 0.45933    | 0.381963   |
|        0.18 |             5217.39 |    0.341523 | 0.443381   | 0.385843   |
|        0.19 |             5262.86 |    0.35591  | 0.427432   | 0.388406   |
|        0.2  |             5372.6  |    0.367733 | 0.403509   | 0.384791   |
|        0.21 |             5386.71 |    0.384137 | 0.393939   | 0.388976   |
|        0.22 |             5429.03 |    0.395387 | 0.382775   | 0.388979   |
|        0.23 |             5461.96 |    0.412389 | 0.371611   | 0.39094    |
|        0.24 |             5496.45 |    0.425891 | 0.362041   | 0.391379   |
|        0.25 |             5672.03 |    0.432712 | 0.333333   | 0.376577   |
|        0.26 |             5753.55 |    0.440529 | 0.318979   | 0.370028   |
|        0.27 |             5816.26 |    0.447796 | 0.307815   | 0.364839   |
|        0.28 |             5883.67 |    0.452555 | 0.296651   | 0.358382   |
|        0.29 |             5982.44 |    0.458333 | 0.280702   | 0.34817    |
|        0.3  |             6059.26 |    0.465374 | 0.267943   | 0.340081   |
|        0.31 |             6096.89 |    0.479412 | 0.259968   | 0.337125   |
|        0.32 |             6129.81 |    0.489231 | 0.253589   | 0.334034   |
|        0.33 |             6148.62 |    0.503226 | 0.248804   | 0.332978   |
|        0.34 |             6205.06 |    0.501661 | 0.240829   | 0.325431   |
|        0.35 |             6274.04 |    0.498282 | 0.23126    | 0.315904   |
|        0.36 |             6310.1  |    0.507194 | 0.22488    | 0.311602   |
|        0.37 |             6344.59 |    0.518939 | 0.218501   | 0.30752    |
|        0.38 |             6408.86 |    0.521912 | 0.208931   | 0.298405   |
|        0.39 |             6463.73 |    0.522822 | 0.200957   | 0.290323   |
|        0.4  |             6485.68 |    0.539474 | 0.196172   | 0.287719   |
|        0.41 |             6501.36 |    0.55     | 0.192982   | 0.285714   |
|        0.42 |             6604.83 |    0.546341 | 0.178628   | 0.269231   |
|        0.43 |             6625.21 |    0.55     | 0.175439   | 0.266022   |
|        0.44 |             6667.54 |    0.554974 | 0.169059   | 0.259169   |
|        0.45 |             6747.49 |    0.553073 | 0.157895   | 0.245658   |
|        0.46 |             6810.2  |    0.563636 | 0.148325   | 0.234848   |
|        0.47 |             6799.23 |    0.588608 | 0.148325   | 0.236943   |
|        0.48 |             6827.45 |    0.604027 | 0.143541   | 0.231959   |
|        0.49 |             6818.04 |    0.629371 | 0.143541   | 0.233766   |
|        0.5  |             6847.83 |    0.644444 | 0.138756   | 0.228346   |
|        0.51 |             6888.59 |    0.664    | 0.132376   | 0.220745   |
|        0.52 |             6905.83 |    0.686441 | 0.129187   | 0.21745    |
|        0.53 |             6963.84 |    0.690909 | 0.121212   | 0.206242   |
|        0.54 |             7050.06 |    0.676471 | 0.110048   | 0.1893     |
|        0.55 |             7081.42 |    0.694737 | 0.105263   | 0.182825   |
|        0.56 |             7104.93 |    0.695652 | 0.102073   | 0.178025   |
|        0.57 |             7140.99 |    0.693182 | 0.0972887  | 0.170629   |
|        0.58 |             7150.4  |    0.705882 | 0.0956938  | 0.168539   |
|        0.59 |             7200.56 |    0.691358 | 0.0893142  | 0.158192   |
|        0.6  |             7238.19 |    0.679487 | 0.0845295  | 0.150355   |
|        0.61 |             7257    |    0.708333 | 0.0813397  | 0.145923   |
|        0.62 |             7278.95 |    0.720588 | 0.0781499  | 0.141007   |
|        0.63 |             7340.09 |    0.709677 | 0.0701754  | 0.127721   |
|        0.64 |             7362.04 |    0.724138 | 0.0669856  | 0.122628   |
|        0.65 |             7385.56 |    0.727273 | 0.0637959  | 0.117302   |
|        0.66 |             7421.61 |    0.72549  | 0.0590112  | 0.109145   |
|        0.67 |             7431.02 |    0.75     | 0.0574163  | 0.106667   |
|        0.68 |             7456.1  |    0.73913  | 0.0542265  | 0.10104    |
|        0.69 |             7456.1  |    0.73913  | 0.0542265  | 0.10104    |
|        0.7  |             7468.65 |    0.733333 | 0.0526316  | 0.0982143  |
|        0.71 |             7506.27 |    0.714286 | 0.0478469  | 0.0896861  |
|        0.72 |             7515.68 |    0.74359  | 0.046252   | 0.0870871  |
|        0.73 |             7576.82 |    0.727273 | 0.0382775  | 0.0727273  |
|        0.74 |             7597.2  |    0.785714 | 0.0350877  | 0.0671756  |
|        0.75 |             7608.17 |    0.807692 | 0.0334928  | 0.0643185  |
|        0.76 |             7619.15 |    0.833333 | 0.0318979  | 0.0614439  |
|        0.77 |             7642.66 |    0.857143 | 0.0287081  | 0.0555556  |
|        0.78 |             7642.66 |    0.857143 | 0.0287081  | 0.0555556  |
|        0.79 |             7667.75 |    0.842105 | 0.0255183  | 0.0495356  |
|        0.8  |             7667.75 |    0.842105 | 0.0255183  | 0.0495356  |
|        0.81 |             7678.72 |    0.882353 | 0.0239234  | 0.0465839  |
|        0.82 |             7702.24 |    0.928571 | 0.0207337  | 0.0405616  |
|        0.83 |             7727.32 |    0.916667 | 0.0175439  | 0.0344288  |
|        0.84 |             7739.86 |    0.909091 | 0.015949   | 0.031348   |
|        0.85 |             7764.95 |    0.888889 | 0.0127592  | 0.0251572  |
|        0.86 |             7790.03 |    0.857143 | 0.00956938 | 0.0189274  |
|        0.87 |             7801    |    1        | 0.00797448 | 0.0158228  |
|        0.88 |             7801    |    1        | 0.00797448 | 0.0158228  |
|        0.89 |             7826.09 |    1        | 0.00478469 | 0.00952381 |
|        0.9  |             7826.09 |    1        | 0.00478469 | 0.00952381 |
|        0.91 |             7826.09 |    1        | 0.00478469 | 0.00952381 |
|        0.92 |             7838.63 |    1        | 0.00318979 | 0.0063593  |
|        0.93 |             7851.17 |    1        | 0.0015949  | 0.00318471 |
|        0.94 |             7851.17 |    1        | 0.0015949  | 0.00318471 |
|        0.95 |             7851.17 |    1        | 0.0015949  | 0.00318471 |

Chosen threshold: 0.10; selected using training OOF probabilities only.
## Locked test results
At selected threshold: {
  "precision": 0.25061425061425063,
  "recall": 0.6496815286624203,
  "F1": 0.3617021276595745,
  "PR_AUC": 0.3630390300843187,
  "ROC_AUC": 0.8345231479502415,
  "accuracy": 0.8494983277591973,
  "cost_INR_per_1000": 4671.822742474917
}
At default 0.50: {
  "precision": 0.696969696969697,
  "recall": 0.1464968152866242,
  "F1": 0.24210526315789474,
  "PR_AUC": 0.3630390300843187,
  "ROC_AUC": 0.8345231479502415,
  "accuracy": 0.939799331103679,
  "cost_INR_per_1000": 6785.117056856187
}
Confusion matrix TN=1930, FP=305, FN=55, TP=102. Hand metrics: precision=0.250614, recall=0.649682, F1=0.361702; equality assertions passed.
## Decision-tree pruning and hand-calculated Gini evidence
The comparison includes maximum-depth 2, 3 and 5 trees plus five cost-complexity-pruned candidates. Pruning alphas are derived from the training partition only.

Gini impurity = 1 - sum(p_class^2). Weighted child impurity = (n_left/N)*Gini(left) + (n_right/N)*Gini(right); gain = parent impurity - weighted child impurity.

```json
{
  "parent_class_counts": [
    8941,
    627
  ],
  "parent_gini": 0.12247326564440009,
  "left_class_counts": [
    7709,
    334
  ],
  "left_gini": 0.07960463781574134,
  "right_class_counts": [
    1232,
    293
  ],
  "right_gini": 0.3104335393711368,
  "weighted_child_gini": 0.1163954065105551,
  "gini_gain": 0.006077859133844982
}
```
## SHAP explanation and additivity check

```json
{
  "status": "passed",
  "rows_explained": 100,
  "max_abs_additivity_error": 1.9369922332757028e-14,
  "mean_abs_shap_top15": {
    "num__distance_km": 0.10251348188880359,
    "num__rider_load": 0.05877914186555278,
    "cat__payment_mode_cod": 0.04102300072258602,
    "num__distance_rain_interaction": 0.034426862951011654,
    "num__prep_time_min": 0.0343760283049773,
    "num__order_value_inr": 0.0341472348495939,
    "num__restaurant_id": 0.03093090331129893,
    "num__promo_used": 0.029893578226963348,
    "num__restaurant_frequency": 0.025008286329367104,
    "cat__weather_heavy_rain": 0.019748752892815528,
    "num__order_dayofweek": 0.01883309981283353,
    "num__order_hour": 0.01531794421289133,
    "cat__payment_mode_upi": 0.015063025416476744,
    "num__hour_sin": 0.014892508984644875,
    "num__items": 0.014528696360783654
  }
}
```
SHAP explains a random-forest diagnostic model after fitting; it does not affect model selection or threshold tuning. Additivity is checked against positive-class probabilities with tolerance 1e-5.
## Model-agnostic feature explanation (permutation importance)
Computed on the locked test set after model/threshold selection. It is explanatory only and does not feed back into training or tuning.

| feature         |   mean_average_precision_drop |      std |
|:----------------|------------------------------:|---------:|
| distance_km     |                      0.179997 | 0.015814 |
| rider_load      |                      0.111054 | 0.013643 |
| payment_mode    |                      0.101608 | 0.015897 |
| weather         |                      0.090827 | 0.013603 |
| order_hour      |                      0.056242 | 0.009480 |
| promo_used      |                      0.045246 | 0.009339 |
| hour_cos        |                      0.035517 | 0.012382 |
| city            |                      0.004981 | 0.001383 |
| order_value_inr |                      0.003785 | 0.002955 |
| items           |                      0.002343 | 0.005734 |

Saved models/cancel_pipeline.joblib (2749 bytes; under 25 MB: True) and models/cancel_threshold.json.
Only load model files from a trusted repository source.