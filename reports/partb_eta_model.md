# Part B — Stage 1: ETA regression

Problem: predict delivery_time_min in minutes at order placement. Primary metric is RMSE; baseline predicts the training-partition mean.
Baseline test RMSE: 13.7952 min. Selected model: Lasso. Final test RMSE: 4.7009 min. MAE: 3.4675 min. R²: 0.8838. Relative RMSE reduction: 65.92%. Thirty-percent target met: True.
## Leakage register

| column              | decision   | reason                                                                        |
|:--------------------|:-----------|:------------------------------------------------------------------------------|
| order_id            | EXCLUDE    | Unique identifier; no generalisable order-time signal.                        |
| customer_id         | EXCLUDE    | Identifier; customer behaviour is not used in this order-time model.          |
| restaurant_id       | KEEP       | Available order-time feature.                                                 |
| order_ts            | EXCLUDE    | Raw timestamp excluded after extracting hour, weekday and peak-hour features. |
| city                | KEEP       | Available order-time feature.                                                 |
| items               | KEEP       | Available order-time feature.                                                 |
| order_value_inr     | KEEP       | Available order-time feature.                                                 |
| distance_km         | KEEP       | Available order-time feature.                                                 |
| prep_time_min       | KEEP       | Kept: assumed to be the restaurant's quoted preparation estimate.             |
| rider_load          | KEEP       | Kept: assumed to be the live dispatch load at ETA display.                    |
| weather             | KEEP       | Available order-time feature.                                                 |
| payment_mode        | KEEP       | Available order-time feature.                                                 |
| promo_used          | KEEP       | Available order-time feature.                                                 |
| delivery_time_min   | EXCLUDE    | Target leakage: the ETA outcome itself.                                       |
| cancelled           | EXCLUDE    | Outcome occurs after prediction time.                                         |
| refund_issued       | EXCLUDE    | Direct post-outcome leakage; generator derives it from cancellation.          |
| order_value_outlier | KEEP       | Available order-time feature.                                                 |

order_ts is transformed to hour, weekday and peak-hour features. prep_time_min is treated as the restaurant's quoted preparation estimate; rider_load is treated as a live dispatch signal. refund_issued, cancelled, delivery_time_min and identifiers are excluded. Restaurant frequency is learned from training rows only.
## Validation model comparison

| model            |   RMSE |    MAE |     R2 |
|:-----------------|-------:|-------:|-------:|
| Lasso            | 4.846  | 3.5399 | 0.877  |
| ElasticNet       | 4.8463 | 3.5417 | 0.877  |
| Ridge            | 4.8469 | 3.5438 | 0.877  |
| LinearRegression | 4.847  | 3.5439 | 0.8769 |
| XGBoost          | 4.9837 | 3.6789 | 0.8699 |
| RandomForest     | 5.262  | 3.8768 | 0.855  |
| KNN_k11          | 7.5329 | 5.7645 | 0.7028 |

## KNN cross-validation, k=3..31

|   k |   cv_rmse_mean |   cv_rmse_std |
|----:|---------------:|--------------:|
|   3 |         8.1982 |        0.2322 |
|   5 |         7.8106 |        0.1723 |
|   7 |         7.7222 |        0.1803 |
|   9 |         7.7045 |        0.1942 |
|  11 |         7.6944 |        0.1985 |
|  13 |         7.7038 |        0.1979 |
|  15 |         7.7044 |        0.1978 |
|  17 |         7.7214 |        0.1981 |
|  19 |         7.7454 |        0.2    |
|  21 |         7.7663 |        0.2054 |
|  23 |         7.7874 |        0.2065 |
|  25 |         7.8004 |        0.2111 |
|  27 |         7.8287 |        0.212  |
|  29 |         7.8406 |        0.2128 |
|  31 |         7.8729 |        0.2129 |

## Regularisation results

| model      | best_params                                      |   cv_rmse | zero_coefficients   |
|:-----------|:-------------------------------------------------|----------:|:--------------------|
| Ridge      | {"alpha": 0.46415888336127775}                   |   4.79855 | n/a                 |
| Lasso      | {"alpha": 0.01291549665014884}                   |   4.79603 | 4                   |
| ElasticNet | {"alpha": 0.003593813663804626, "l1_ratio": 0.8} |   4.79804 | n/a                 |

Random-forest OOB R²: 0.8637. XGBoost best iteration: 282.
## Final test results

| model                  |    RMSE |     MAE |      R2 |
|:-----------------------|--------:|--------:|--------:|
| Training-mean baseline | 13.7952 | 10.7926 | -0.0003 |
| Lasso                  |  4.7009 |  3.4675 |  0.8838 |

## Random-forest feature importance

| feature                   |   importance |
|:--------------------------|-------------:|
| num__distance_km          |      0.71394 |
| num__prep_time_min        |      0.0651  |
| cat__weather_heavy_rain   |      0.06124 |
| num__rider_load           |      0.03316 |
| cat__weather_rain         |      0.02785 |
| num__is_peak_hour         |      0.02601 |
| num__order_value_inr      |      0.01438 |
| num__restaurant_id        |      0.01412 |
| num__restaurant_frequency |      0.0106  |
| num__order_hour           |      0.00937 |
| num__order_dayofweek      |      0.00725 |
| num__items                |      0.00483 |
| cat__payment_mode_upi     |      0.00205 |
| num__promo_used           |      0.00186 |
| cat__city_Mumbai          |      0.00182 |

## Linear model: three largest coefficients by absolute value

| feature                 |   coefficient |
|:------------------------|--------------:|
| cat__weather_heavy_rain |      14.2869  |
| num__distance_km        |      11.4024  |
| cat__weather_rain       |       6.11359 |

## Error by distance band

| distance_band   |    n |    mae |   error_sd |
|:----------------|-----:|-------:|-----------:|
| 0-2 km          |  541 | 2.5928 |     2.1037 |
| 2-5 km          | 1047 | 3.0899 |     2.4033 |
| 5-10 km         |  624 | 3.8211 |     2.9423 |
| >10 km          |   92 | 4.6917 |     3.531  |
| nan             |   88 | 9.5484 |     7.6615 |

## Distance-missing comparison

| group             |    n |    mae |
|:------------------|-----:|-------:|
| distance missing  |   88 | 9.5484 |
| distance observed | 2304 | 3.2352 |

Saved models/eta_pipeline.joblib: 2456 bytes (under 25 MB: True). SHA-256 data/train.csv: 83e8a8214dfef4b10664dd2c40b250c91d5795d2bd99dcf767db41d364d0db8b. Never load joblib files from untrusted sources.
RMSE is the square-root mean squared error and penalises large misses; MAE is average absolute error. ETA is a decision-support estimate, not a delivery guarantee.