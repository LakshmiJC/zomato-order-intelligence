# Part A — Data foundation and statistical audit

## Reproduction

Command: `python scripts/parta_clean_and_audit.py`

Cleaned rows: **11,960**. Outer split: **9,568 training** and **2,392 test** rows (80/20, stratified by cancelled, random_state=42).

## Cleaning-step log

| stage                                      |   rows |   missing_cells |
|:-------------------------------------------|-------:|----------------:|
| raw                                        |  12400 |            1244 |
| after cleaning step 1: exact duplicates    |  12000 |            1199 |
| after cleaning step 2: strings and text NA |  12000 |            1439 |
| after cleaning step 3: data types          |  12000 |            1439 |
| after cleaning step 4: impossible values   |  11960 |            1432 |

## Training-only outlier flags and imputation

Order-value fences learned from training only: Q1=406.00, Q3=1063.00, IQR=657.00, lower=-579.50, upper=2048.50.
Outlier flags: train=131, test=25. Rows were flagged, not removed.
Training medians: `{"distance_km": 3.55, "prep_time_min": 18.1, "rider_load": 2.0}`; weather mode: `clear`. Missing cells after imputation: train=0, test=0.

## Pandas aggregation and NumPy verification

### Mean delivery time, count and cancellation rate by city and weather

| city      | weather    |   mean_delivery_time_min |   order_count |   cancellation_rate |
|:----------|:-----------|-------------------------:|--------------:|--------------------:|
| Bengaluru | clear      |                  44.4179 |          1356 |              0.0575 |
| Bengaluru | heavy_rain |                  57.9154 |           149 |              0.1879 |
| Bengaluru | rain       |                  50.5469 |           418 |              0.0622 |
| Delhi     | clear      |                  43.7889 |          1298 |              0.0516 |
| Delhi     | heavy_rain |                  57.6758 |           149 |              0.1678 |
| Delhi     | rain       |                  49.9775 |           409 |              0.0587 |
| Hyderabad | clear      |                  43.9002 |          1241 |              0.0492 |
| Hyderabad | heavy_rain |                  58.1378 |           119 |              0.1513 |
| Hyderabad | rain       |                  49.5812 |           361 |              0.0582 |
| Mumbai    | clear      |                  44.472  |          1505 |              0.0611 |
| Mumbai    | heavy_rain |                  58.5874 |           183 |              0.1803 |
| Mumbai    | rain       |                  50.0499 |           417 |              0.0647 |
| Pune      | clear      |                  44.1317 |          1376 |              0.0458 |
| Pune      | heavy_rain |                  60.2862 |           159 |              0.1761 |
| Pune      | rain       |                  50.1082 |           428 |              0.0841 |

### Percentage of orders over 60 minutes by city

| city      |   pct_over_60 |
|:----------|--------------:|
| Bengaluru |       15.8086 |
| Delhi     |       15.194  |
| Hyderabad |       14.4683 |
| Mumbai    |       16.4846 |
| Pune      |       15.8431 |

NumPy/Pandas maximum absolute differences: city percentage=0.000e+00; 5×3 city-weather mean matrix=7.105e-15. Both assertions passed (<1e-6).

## Exploratory analysis (training split only)

### Skewness before and after log1p

| feature           |   skew_before |   skew_after_log1p |
|:------------------|--------------:|-------------------:|
| delivery_time_min |        0.8908 |             0.0228 |
| order_value_inr   |       10.4346 |             0.7186 |

### Three strongest absolute numeric correlations with delivery time

| feature       |   correlation |
|:--------------|--------------:|
| distance_km   |        0.8251 |
| cancelled     |        0.284  |
| refund_issued |        0.261  |

### Data-quality dimensions

| dimension    | defect                                                                                   |   affected_rows | fix                                                                          |
|:-------------|:-----------------------------------------------------------------------------------------|----------------:|:-----------------------------------------------------------------------------|
| Accuracy     | Impossible items=0 and negative distance                                                 |              40 | Removed rows with items < 1 or negative distance                             |
| Completeness | Missing distance/prep/rider values and weather text NA                                   |            1381 | Weather NA converted to missing; remaining fields imputed from training only |
| Consistency  | Mixed date formats, city case/spacing/Bangalore, INR text values                         |            2690 | Explicit date parsing, city normalization, numeric INR parsing               |
| Timeliness   | Parsed timestamp range 2026-01-01 11:03:00 to 2026-04-30 23:04:00; expected Jan-Apr 2026 |               0 | Validated timestamps against stated window; none outside                     |

## Hypothesis tests (alpha = 0.05)

### 1. Clear vs rain delivery time

H0: the clear and rain groups have the same delivery-time distribution/central tendency. H1: they differ. Shapiro-Wilk clear: W=0.9437, p=7.643e-13; rain: W=0.9519, p=1.111e-11. Selected test: Mann–Whitney U test; statistic=5042145.0000, p=3.141e-75. Decision: reject H0; weather category is associated with a statistically detectable difference in delivery times in this sample.

### 2. Delivery time across five cities

H0: all five cities have the same delivery-time distribution. H1: at least one differs. Test: Kruskal–Wallis; statistic=6.3613, p=0.1737. Decision: fail to reject H0; this indicates insufficient evidence of city-level differences.

### 3. Payment mode and cancellation

H0: payment_mode and cancelled are independent. H1: they are associated. Chi-square statistic=133.2175, df=3, p=1.096e-28. Decision: reject H0. A significant association does not prove causation because other order and customer factors may influence both variables.

Observed frequencies:

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1805 | 106 |
| cod            | 1606 | 230 |
| upi            | 4651 | 247 |
| wallet         |  879 |  44 |

Expected frequencies:

| payment_mode   |        0 |       1 |
|:---------------|---------:|--------:|
| card           | 1785.77  | 125.23  |
| cod            | 1715.68  | 120.315 |
| upi            | 4577.03  | 320.971 |
| wallet         |  862.515 |  60.485 |

### 4. 95% confidence interval for mean delivery time

n=9,568, mean=46.5550 minutes, sample SD=13.9091; 95% normal-approximation CI=[46.2763, 46.8337] minutes using x-bar ± 1.96·s/√n. In repeated sampling, 95% of intervals constructed this way would contain the population mean; this is not a 95% probability statement about this already-computed interval.

For test 1, a Type I error means concluding clear and rain delivery times differ when they do not; a Type II error means failing to detect a real difference.

## Output files

`data/train.csv`, `data/test.csv`, `data/train_imputed.csv`, and `data/test_imputed.csv` were generated. The held-out test split was not used to calculate imputation values, outlier fences, EDA statistics, or hypothesis-test statistics.