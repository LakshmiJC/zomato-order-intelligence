# Model card — Delivery-time (ETA) regression

## Intended use
Estimate delivery duration in minutes from order-time operational fields for internal planning and customer-facing decision support. The estimate is not a delivery guarantee and must not be used as the sole basis for penalties or adverse action.

## Training data
Synthetic Zomato-style orders from the project data generator. The model uses the leakage-safe training partition and a held-out test partition. Raw identifiers and post-outcome fields are excluded. Restaurant frequency is learned from training rows only.

## Model and features
The selected Part B estimator is Lasso regression inside a preprocessing pipeline. The serving artifact begins with the shared `src.serving_features.build_features` transformer and then applies the saved preprocessor and estimator. Inputs include restaurant, city, items, order value, distance, quoted preparation time, rider load, weather, payment mode, promotion, order-value outlier flag and order-time-derived fields.

## Evaluation
Held-out test RMSE: 4.7009 minutes; MAE: 3.4675 minutes; R²: 0.8838. Training-mean baseline RMSE: 13.7952 minutes, corresponding to a 65.92% RMSE reduction. Error rises for longer delivery distances and missing-distance rows; see `reports/partb_eta_model.md`.

## Limitations and risks
Metrics are from synthetic data and may not transfer to real operations. Distance and preparation-time availability materially affect accuracy. Weather, rider load and restaurant frequency may shift over time. Predictions should be monitored by distance band and city, and missing or out-of-range inputs should be surfaced rather than silently interpreted as certainty.

## Ethical considerations and oversight
Do not use ETA as a proxy for worker quality or as the sole basis for customer compensation or partner penalties. Provide human review for disputed or unusually delayed orders. Avoid logging raw personal information.
