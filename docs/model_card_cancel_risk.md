# Model card — Cancellation-risk classification

## Intended use
Estimate the probability that an order is cancelled, to support operational prioritisation such as proactive confirmation and human review. The score must not automatically cancel an order, penalise a customer, or restrict service.

## Training data
Synthetic orders from the project generator, with a stratified train/test split. The operational model excludes post-outcome leakage fields such as `refund_issued` and `delivery_time_min`. Threshold selection uses training out-of-fold probabilities; the held-out test set is reserved for evaluation.

## Model and decision threshold
The selected Part B model is logistic regression. The saved operating threshold is 0.10, chosen from the training OOF cost sweep using assumed false-negative cost INR 120 and false-positive cost INR 15. The API returns probability, threshold, binary flag and model version.

## Evaluation
Held-out PR-AUC: 0.3630; ROC-AUC: 0.8345. At threshold 0.10, precision 0.2506, recall 0.6497, F1 0.3617 and estimated cost INR 4,671.82 per 1,000 test orders. The training positive rate is about 6.55%; PR-AUC should be interpreted against this imbalance baseline. See `reports/partb_cancel_risk.md`.

## Limitations and risks
Synthetic outcomes and assumed cost values may not represent real customers or operational costs. Precision is limited, so many flagged orders will not cancel. City-level fairness estimates have small positive counts and are uncertain. Probability calibration and drift require ongoing validation.

## Human oversight
Low-risk orders proceed normally; medium-risk orders may receive a neutral confirmation; high-risk orders are routed to human support/operations. No risk band authorises automatic cancellation or adverse customer treatment.
