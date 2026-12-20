# Part E — Drift detection

## Data and controlled shift
- Reference: data/train.csv (9,568 rows).
- Normal comparison: data/test.csv (2,392 rows).
- Shifted test copy: 2,392 rows; distance_km increased by exactly 4 km.
- Weather relabelled with seed 42 until heavy_rain is exactly 598 rows (25% rounded); 419 rows relabelled. Missing weather rows were eligible.

## Method
- Numeric inputs: two-sample Kolmogorov–Smirnov test and PSI using up to 10 reference-quantile bins; duplicate edges are dropped and actual bin counts are reported.
- Missing numeric values are ignored. Empty PSI bins receive an additive 1e-4 count before shares are calculated.
- Weather PSI uses the four fixed categories: clear, rain, heavy_rain and missing.
- promo_used can collapse to one bin because quantile edges coincide; its PSI is zero by definition in that case.
- Model-feature status is reported separately from monitoring status.

## Train reference vs test
| comparison              | feature         | feature_type   | model_feature_status   |   reference_non_missing |   current_non_missing |   ks_statistic |   ks_p_value |   bins_used |      psi | drift_status   |
|:------------------------|:----------------|:---------------|:-----------------------|------------------------:|----------------------:|---------------:|-------------:|------------:|---------:|:---------------|
| train_reference_vs_test | items           | numeric        | model feature          |                    9568 |                  2392 |       0.014737 |     0.796815 |           6 | 0.003419 | no drift       |
| train_reference_vs_test | order_value_inr | numeric        | model feature          |                    9568 |                  2392 |       0.015468 |     0.746021 |          10 | 0.002695 | no drift       |
| train_reference_vs_test | distance_km     | numeric        | model feature          |                    9180 |                  2304 |       0.017223 |     0.637791 |          10 | 0.005573 | no drift       |
| train_reference_vs_test | prep_time_min   | numeric        | model feature          |                    9288 |                  2314 |       0.031031 |     0.055068 |          10 | 0.007839 | no drift       |
| train_reference_vs_test | rider_load      | numeric        | model feature          |                    9275 |                  2325 |       0.007857 |     0.999793 |           5 | 0.000376 | no drift       |
| train_reference_vs_test | promo_used      | numeric        | model feature          |                    9568 |                  2392 |       0.002404 |     1.000000 |           1 | 0.000000 | no drift       |
| train_reference_vs_test | weather         | categorical    | model feature          |                    9369 |                  2353 |     nan        |   nan        |           4 | 0.001457 | no drift       |

## Train reference vs shifted test
| comparison                      | feature         | feature_type   | model_feature_status   |   reference_non_missing |   current_non_missing |   ks_statistic |   ks_p_value |   bins_used |      psi | drift_status      |
|:--------------------------------|:----------------|:---------------|:-----------------------|------------------------:|----------------------:|---------------:|-------------:|------------:|---------:|:------------------|
| train_reference_vs_shifted_test | items           | numeric        | model feature          |                    9568 |                  2392 |       0.014737 |     0.796815 |           6 | 0.003419 | no drift          |
| train_reference_vs_shifted_test | order_value_inr | numeric        | model feature          |                    9568 |                  2392 |       0.015468 |     0.746021 |          10 | 0.002695 | no drift          |
| train_reference_vs_shifted_test | distance_km     | numeric        | model feature          |                    9180 |                  2304 |       0.626237 |     0.000000 |          10 | 9.557331 | significant drift |
| train_reference_vs_shifted_test | prep_time_min   | numeric        | model feature          |                    9288 |                  2314 |       0.031031 |     0.055068 |          10 | 0.007839 | no drift          |
| train_reference_vs_shifted_test | rider_load      | numeric        | model feature          |                    9275 |                  2325 |       0.007857 |     0.999793 |           5 | 0.000376 | no drift          |
| train_reference_vs_shifted_test | promo_used      | numeric        | model feature          |                    9568 |                  2392 |       0.002404 |     1.000000 |           1 | 0.000000 | no drift          |
| train_reference_vs_shifted_test | weather         | categorical    | model feature          |                    9369 |                  2357 |     nan        |   nan        |           4 | 0.231483 | significant drift |

## PSI interpretation
- PSI below 0.10: no drift.
- PSI from 0.10 through 0.20: monitor.
- PSI above 0.20: significant drift.

## Retraining rule
Investigate retraining when at least two monitored inputs have PSI above 0.20, or when any input has PSI above 0.20 and a model-performance release gate fails. Do not retrain automatically from drift statistics alone; validate data quality, investigate the cause, and evaluate a candidate against the approved holdout.

The shifted dataset is a deliberate stress test, not evidence of production drift. KS p-values are sample-size-sensitive and should be interpreted alongside PSI and model-performance gates.
