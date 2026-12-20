"""Wrap Part B estimators with shared raw-input feature engineering."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer
from sklearn.pipeline import Pipeline

from src.serving_features import build_features

MODELS = ROOT / "models"
DATA = ROOT / "data"


def main():
    eta_path = MODELS / "eta_pipeline.joblib"
    cancel_path = MODELS / "cancel_pipeline.joblib"
    eta_old = joblib.load(eta_path)
    cancel_old = joblib.load(cancel_path)

    eta_train = pd.read_csv(DATA / "train_imputed.csv")
    cancel_train = pd.read_csv(DATA / "train.csv")
    eta_freq = eta_train["restaurant_id"].value_counts(normalize=True).to_dict()
    cancel_freq = cancel_train["restaurant_id"].value_counts(normalize=True).to_dict()

    eta_wrapped = Pipeline([
        ("build_features", FunctionTransformer(
            build_features, kw_args={"freq_counts": eta_freq}, validate=False
        )),
        ("preprocessor", eta_old.named_steps["preprocessor"]),
        ("model", eta_old.named_steps["model"]),
    ])
    cancel_wrapped = Pipeline([
        ("build_features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": cancel_freq, "include_cancel_features": True},
            validate=False,
        )),
        ("pre", cancel_old.named_steps["pre"]),
        ("model", cancel_old.named_steps["model"]),
    ])

    # Verify wrapped predictions match the original Part B pipelines.
    eta_check = eta_train.head(20).copy()
    eta_features = build_features(eta_check, eta_freq)
    eta_expected = eta_old.predict(eta_features)
    eta_actual = eta_wrapped.predict(eta_check)
    eta_diff = float(np.max(np.abs(eta_expected - eta_actual)))

    cancel_check = cancel_train.head(20).copy()
    cancel_features = build_features(cancel_check, cancel_freq, True)
    cancel_expected = cancel_old.predict_proba(cancel_features)[:, 1]
    cancel_actual = cancel_wrapped.predict_proba(cancel_check)[:, 1]
    cancel_diff = float(np.max(np.abs(cancel_expected - cancel_actual)))

    print(f"ETA maximum prediction difference: {eta_diff}")
    print(f"Cancellation maximum probability difference: {cancel_diff}")
    if eta_diff > 1e-9 or cancel_diff > 1e-9:
        raise AssertionError("Wrapped pipeline parity check failed.")

    joblib.dump(eta_wrapped, eta_path)
    joblib.dump(cancel_wrapped, cancel_path)
    print("ETA pipeline steps:", list(eta_wrapped.named_steps))
    print("Cancellation pipeline steps:", list(cancel_wrapped.named_steps))
    print("Both models wrapped and saved successfully.")


if __name__ == "__main__":
    main()
