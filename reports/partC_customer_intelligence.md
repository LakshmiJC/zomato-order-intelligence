# Part C — Customer Intelligence

## 1. Scope

Part C implements three customer-intelligence capabilities for the Zomato Order Intelligence platform: behavioural customer segmentation, order-value anomaly detection, and restaurant recommendation using item-based collaborative filtering.

This report consolidates the recorded methodology and results. The detailed reports and machine-readable outputs remain the source artifacts.

## 2. Customer segmentation

### Method

- Input population: 1,800 customers.
- Four behavioural features: monthly order count, average order value (INR), promotion share, and late-night order share.
- Features are standardised with StandardScaler.
- KMeans is evaluated for K=2 through K=7, using n_init=10 and random_state=42.
- Model-selection evidence includes within-cluster sum of squares (inertia) and the Dunn index.

### Model selection

| K | Inertia | Dunn index |
|---:|---:|---:|
| 2 | 3587.042519 | 0.174048 |
| 3 | 900.642647 | 0.334182 |
| 4 | 811.790502 | 0.010842 |
| 5 | 741.751326 | 0.013770 |
| 6 | 702.148664 | 0.028165 |
| 7 | 667.213076 | 0.028165 |

K=3 was selected because it achieved the highest Dunn index among the tested values. Inertia decreases as K increases, so it is considered alongside separation evidence rather than used alone.

### Segment profiles

| Segment | Customers | Monthly orders (mean) | Average order value INR (mean) | Promo share (mean) | Late-night share (mean) |
|---:|---:|---:|---:|---:|---:|
| 0 | 338 | 5.0760 | 647.2679 | 0.1501 | 0.4016 |
| 1 | 842 | 3.0630 | 280.6185 | 0.1008 | 0.0545 |
| 2 | 620 | 9.0079 | 421.3138 | 0.4508 | 0.0974 |

The existing analysis interprets these profiles as:

- **Segment 0 — Premium Late-Night Customers:** higher average order value and late-night share; potentially relevant to premium restaurant discovery and late-night offers.
- **Segment 1 — Occasional Value Seekers:** lower order frequency and average order value; potentially relevant to affordable meal combinations and re-engagement.
- **Segment 2 — Frequent Deal-Driven Customers:** highest order frequency and promotion share; potentially relevant to loyalty and personalised promotions.

These are descriptive interpretations of observed clusters, not verified causal customer attributes.

### PCA evidence

The recorded explained-variance ratios are PC1=0.534105, PC2=0.404573, PC3=0.033699, and PC4=0.027622. The first two components explain approximately 93.87% of the variance.

## 3. Order-value anomaly detection

### Method and evaluation population

The evaluation covers 11,960 cleaned orders. The available synthetic ground-truth labels identify 120 anomaly orders. Three approaches were compared:

- Z-score on raw order value, using the absolute threshold |z| > 3.
- IQR rule using 1.5 times the interquartile range.
- Isolation Forest with contamination set to 0.01.

Precision, recall, and F1 are measured against the available ground-truth labels.

### Comparison

| Method | Orders flagged | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Raw-value Z-score (|z| > 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR (1.5 × IQR) | 155 | 120 | 0.7742 | 1.0000 | 0.8727 |
| Isolation Forest (contamination 0.01) | 120 | 119 | 0.9917 | 0.9917 | 0.9917 |

The raw-value Z-score had the highest measured F1 on this labelled dataset. This does not prove it will outperform other methods on future or real-world orders.

### Sensitivity checks

The Z-score sensitivity analysis compared raw order value with log1p-transformed order value:

| Variant | Flagged | True positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Raw-value Z-score | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| log1p Z-score | 122 | 120 | 0.9836 | 1.0000 | 0.9917 |

Isolation Forest contamination sensitivity:

| Contamination | Flagged | True positives | Precision | Recall | F1 |
|---:|---:|---:|---:|---:|---:|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 119 | 0.9917 | 0.9917 | 0.9917 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

The sensitivity results illustrate the precision-recall trade-off as the Isolation Forest contamination setting changes.

### Important limitation

The ground-truth anomalies are synthetic labels in the project dataset. The perfect Z-score result is a result on this constructed evaluation set; it is not evidence of perfect anomaly detection in production. Production use would require review of real flagged orders, monitoring, and recalibration.

## 4. Restaurant recommendation

### Method

- Ratings dataset: 19,685 interactions, 2,995 users, and 80 restaurants.
- A random 80/20 train/test split uses random_state=42.
- The training user–restaurant matrix has 2,977 users by 80 restaurants, with 93.3876% sparsity.
- The implemented method is user-mean-centred item-based cosine similarity, using the top three positive neighbours.
- The evaluation metric is held-out RMSE.

### Baseline comparison

| Model | Held-out RMSE |
|---|---:|
| Global-mean baseline | 1.170634 |
| Mean-centred item-based, top 3 positive neighbours | 0.995844 |

The item-based model achieved lower held-out RMSE than the global-mean baseline on this split.

### Example top-five recommendations

The following examples are the recorded recommendations and predicted scores:

| User | Rank | Restaurant ID | Predicted score |
|---:|---:|---:|---:|
| 1 | 1 | 77 | 4.7928 |
| 1 | 2 | 35 | 4.7841 |
| 1 | 3 | 44 | 4.7783 |
| 1 | 4 | 74 | 4.7760 |
| 1 | 5 | 36 | 4.7463 |
| 2 | 1 | 66 | 4.1176 |
| 2 | 2 | 64 | 4.1037 |
| 2 | 3 | 13 | 4.1005 |
| 2 | 4 | 32 | 4.1003 |
| 2 | 5 | 11 | 4.0576 |
| 3 | 1 | 79 | 2.8261 |
| 3 | 2 | 62 | 2.6909 |
| 3 | 3 | 45 | 2.6737 |
| 3 | 4 | 38 | 2.6534 |
| 3 | 5 | 21 | 2.6056 |

The implementation produces top-five recommendation lists and uses three positive item neighbours. It should not be described as a top-ten-neighbour implementation.

### Limitations

The interaction matrix is sparse, so many user–restaurant pairs have no observed rating. Recommendations and RMSE depend on the recorded random split and synthetic interaction data. Restaurant IDs are dataset identifiers; a production interface would need to join them to current restaurant metadata and apply availability or business rules.

## 5. Reproduction

Run these commands from the repository root after installing the project dependencies:

~~~bash
python scripts/partc_customer_segmentation.py
python scripts/partc_anomaly_detection.py
python scripts/partc_item_recommender.py
~~~

The scripts generate Part C model outputs and detailed reports in the repository's data/, models/, and reports/ directories. See the corresponding detailed reports:

- reports/partc_customer_segmentation.md
- reports/partc_anomaly_detection.md
- reports/partc_item_recommender.md

## 6. Overall conclusion

Part C provides a reproducible baseline for customer grouping, order-value anomaly screening, and restaurant recommendation. The recorded results support the selected three-cluster segmentation, show that raw-value Z-score performed best against the available synthetic anomaly labels, and show a lower held-out RMSE for item-based recommendation than for the global-mean baseline. These are offline experiments and should be validated with real operational data and human review before production use.
