# Part E — Data drift analysis

- Reference training rows: 9568
- Held-out comparison rows: 2392
- Simulated shifted rows: 2392

## Method
- Numeric inputs: two-sample Kolmogorov–Smirnov statistic/p-value and decile-binned PSI; bin edges are learned from the training reference.
- Weather: categorical PSI over the union of reference/current categories.
- PSI uses a small epsilon to avoid log-zero values.

## Results
| comparison                         | feature         | feature_type   |   ks_statistic |   ks_p_value |     psi |
|:-----------------------------------|:----------------|:---------------|---------------:|-------------:|--------:|
| train_reference_vs_test            | items           | numeric        |        0.01474 |      0.79682 | 0.00342 |
| train_reference_vs_test            | order_value_inr | numeric        |        0.01547 |      0.74602 | 0.00269 |
| train_reference_vs_test            | distance_km     | numeric        |        0.01704 |      0.63141 | 0.00500 |
| train_reference_vs_test            | prep_time_min   | numeric        |        0.02853 |      0.08767 | 0.00646 |
| train_reference_vs_test            | rider_load      | numeric        |        0.00679 |      0.99999 | 0.00033 |
| train_reference_vs_test            | promo_used      | numeric        |        0.00240 |      1.00000 | 0.00000 |
| train_reference_vs_test            | weather         | categorical    |      nan       |    nan       | 0.00028 |
| train_reference_vs_simulated_shift | items           | numeric        |        0.01474 |      0.79682 | 0.00342 |
| train_reference_vs_simulated_shift | order_value_inr | numeric        |        0.01547 |      0.74602 | 0.00269 |
| train_reference_vs_simulated_shift | distance_km     | numeric        |        0.44241 |      0.00000 | 2.09935 |
| train_reference_vs_simulated_shift | prep_time_min   | numeric        |        0.02853 |      0.08767 | 0.00646 |
| train_reference_vs_simulated_shift | rider_load      | numeric        |        0.00679 |      0.99999 | 0.00033 |
| train_reference_vs_simulated_shift | promo_used      | numeric        |        0.00240 |      1.00000 | 0.00000 |
| train_reference_vs_simulated_shift | weather         | categorical    |      nan       |    nan       | 2.29533 |

## Monitoring and retraining rule
Investigate retraining when at least two monitored features have PSI >= 0.20, or when any material drift coincides with a model-quality gate failure. Do not retrain automatically on PSI alone.

PSI bands: below 0.10 low; 0.10 to below 0.20 warning; 0.20 or above material. The shifted dataset is an intentional stress test, not evidence that production data has drifted. KS p-values are sensitive to sample size and should be interpreted with effect size/PSI and model performance.
