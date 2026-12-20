# Part B — Stage 3: neural-network challenger

A compact PyTorch multilayer perceptron (64 and 32 hidden units, ReLU, batch normalisation, dropout) is trained on the same Part A training split. The 20% stratified validation subset is used for early stopping and cost-threshold selection; the Part A test split is used only for final evaluation.
Runtime device: cpu. Best validation PR-AUC: 0.40957. Epochs run: 21. Positive-class weight: 14.2470.
Validation-selected threshold: 0.60; costs are FN=INR 120, FP=INR 15.
## Test metrics

{
  "PR_AUC": 0.3220472631144557,
  "ROC_AUC": 0.8072984796021601,
  "precision": 0.20833333333333334,
  "recall": 0.5732484076433121,
  "F1": 0.30560271646859083,
  "cost_INR_per_1000": 5505.852842809364
}

Confusion matrix TN=1893, FP=342, FN=67, TP=90.
## Comparison protocol

Compare these metrics with the Part B Stage 2 classical classifier. Both use the same Part A test orders and the same business cost assumptions. The threshold is selected on validation data only; no test-based threshold tuning.
## Limitations

The synthetic dataset is modest in size. Neural networks are not automatically superior to tree ensembles on tabular data. Model selection should be based on held-out PR-AUC and expected business cost, not architecture complexity.
Saved artefacts: models/cancel_mlp.pt and models/cancel_mlp_preprocessor.joblib. Do not load model files from untrusted sources.