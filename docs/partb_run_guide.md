# Part B — Predictive modelling

This stage has three scripts. Run them from the repository root after Part A outputs exist.

## Stage 1 — ETA regression

```bash
python scripts/partb_eta.py
```

Creates `models/eta_pipeline.joblib`, `reports/partb_eta_model.md`, and `experiments/experiment_log.csv`. It compares a training-mean baseline, linear regression, KNN (k=3..31 with five-fold CV), Ridge/Lasso/ElasticNet, random forest with OOB score, and XGBoost when installed. Model choice is made on a fixed validation split; the Part A test split is reserved for final metrics.

Feature assumptions are recorded in the report. The target, post-outcome cancellation/refund fields, and identifiers are excluded. Restaurant frequency is computed from training rows only.

## Stage 2 — Cancellation risk

```bash
python scripts/partb_cancel.py
```

Creates `models/cancel_pipeline.joblib`, `models/cancel_threshold.json`, and `reports/partb_cancel_risk.md`. It compares logistic regression, class-weighted logistic regression, random forest, and optional SMOTE/ADASYN and XGBoost candidates using stratified five-fold cross-validation. It uses out-of-fold training probabilities to choose a threshold under the stated cost assumptions (false negative INR 120; false positive INR 15). The test set is evaluated only after the threshold is locked.

## Stage 3 — Neural challenger

```bash
python scripts/partb_neural.py
```

Trains a compact PyTorch MLP on the same Part A training and test split. Early stopping and threshold selection use a stratified validation subset drawn from training only. The held-out Part A test split is reserved for final comparison.

## Run order

```bash
python scripts/partb_eta.py
python scripts/partb_cancel.py
python scripts/partb_neural.py
```

Optional libraries: `xgboost`, `imbalanced-learn`, `shap`, and `torch`. Scripts report when optional packages are unavailable. Install them in the Colab runtime before running the relevant comparisons. Keep the final dependency versions pinned in `requirements.txt`.

**Important:** generated metric values are only valid after running the scripts in the repository environment. Review the generated Markdown reports and understand the assumptions before submission.
