# Part C — Anomaly detection and sensitivity analysis

## Data and protocol

- Orders evaluated: 11960 (combined Part A imputed training and test splits).
- Ground-truth anomalies matched by order_id: 120.
- Ground truth: data/anomaly_truth.csv.
- Missing predictor values are taken from the Part A training-derived imputed split; no new imputer is fitted here.

## Method comparison

| method                                |   flagged_count |   true_positives |   precision |   recall |     f1 |
|:--------------------------------------|----------------:|-----------------:|------------:|---------:|-------:|
| Z-score (raw order value, |z| > 3)    |             120 |              120 |      1.0000 |   1.0000 | 1.0000 |
| IQR (1.5 x IQR fences)                |             155 |              120 |      0.7742 |   1.0000 | 0.8727 |
| Isolation Forest (contamination=0.01) |             120 |              119 |      0.9917 |   0.9917 | 0.9917 |

Z-score uses the absolute population z-score of order_value_inr and flags values above 3.
IQR uses Tukey fences at Q1 - 1.5*IQR and Q3 + 1.5*IQR.
Isolation Forest uses items, order_value_inr, distance_km, prep_time_min and rider_load, with contamination=0.01 and random_state=42.

## Raw versus log-transformed sensitivity

| method                        |   flagged_count |   true_positives |   precision |   recall |     f1 |
|:------------------------------|----------------:|-----------------:|------------:|---------:|-------:|
| Z-score on raw order value    |             120 |              120 |      1.0000 |   1.0000 | 1.0000 |
| Z-score on log1p(order value) |             122 |              120 |      0.9836 |   1.0000 | 0.9917 |

The log1p transform compresses the right tail of positive order values. This can reduce the influence of extreme high-value baskets on the mean and standard deviation, changing which observations cross the absolute z-score threshold.

## Isolation Forest contamination sensitivity

|   contamination | method                                 |   flagged_count |   true_positives |   precision |   recall |     f1 |
|----------------:|:---------------------------------------|----------------:|-----------------:|------------:|---------:|-------:|
|          0.0050 | Isolation Forest (contamination=0.005) |              60 |               60 |      1.0000 |   0.5000 | 0.6667 |
|          0.0100 | Isolation Forest (contamination=0.010) |             120 |              119 |      0.9917 |   0.9917 | 0.9917 |
|          0.0200 | Isolation Forest (contamination=0.020) |             240 |              120 |      0.5000 |   1.0000 | 0.6667 |

The three models use identical features and random_state=42; only the contamination parameter changes. Contamination controls the expected proportion of observations labelled as outliers, so compare flagged volume as well as precision, recall and F1 against the supplied anomaly labels.

## Provisional selection

By F1 on the supplied labelled anomaly IDs, the best of the three evaluated methods is: Z-score (raw order value, |z| > 3) (F1=1.0000).
Review precision, recall, operational review capacity and the business cost of missed anomalies before deployment; the highest F1 is not automatically the only business consideration.

## Reproducibility

Run: python scripts/partc_anomaly_detection.py
Outputs: reports/partc_anomaly_comparison.csv, reports/partc_anomaly_sensitivity.csv, reports/partc_isolation_forest_sensitivity.csv, data/anomaly_predictions.csv, and this report.
