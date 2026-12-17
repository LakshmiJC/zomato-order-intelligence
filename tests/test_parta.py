"""Small Part A regression checks; run with: python -m pytest -q"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def test_part_a_outputs_exist_and_are_aligned():
    for name in ["train.csv", "test.csv", "train_imputed.csv", "test_imputed.csv"]:
        assert (ROOT / "data" / name).exists()
    train = pd.read_csv(ROOT / "data" / "train_imputed.csv")
    test = pd.read_csv(ROOT / "data" / "test_imputed.csv")
    assert len(train) == 9568
    assert len(test) == 2392
    assert train.order_id.is_unique and test.order_id.is_unique
    assert set(train.order_id).isdisjoint(set(test.order_id))
    cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
    assert train[cols].isna().sum().sum() == 0
    assert test[cols].isna().sum().sum() == 0
