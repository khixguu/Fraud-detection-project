import sys
sys.path.insert(0, "src")

import numpy as np
from data import time_split
from make_synthetic import make_synthetic
from train import pick_threshold


def test_synthetic_has_fraud_and_expected_columns():
    df = make_synthetic(n=5000)
    assert {"Time", "Amount", "Class", "V1", "V28"} <= set(df.columns)
    assert 0 < df.Class.sum() < len(df) * 0.05


def test_split_is_chronological_and_complete():
    df = make_synthetic(n=5000)
    tr, va, te = time_split(df)
    assert tr.Time.max() <= va.Time.min() and va.Time.max() <= te.Time.min()
    assert len(tr) + len(va) + len(te) == len(df)


def test_threshold_prefers_catching_fraud_when_misses_are_costly():
    y = np.array([0] * 95 + [1] * 5)
    probs = np.concatenate([np.linspace(0.0, 0.5, 95), np.linspace(0.3, 0.9, 5)])
    low = pick_threshold(y, probs, cost_fn=100, cost_fp=1)
    high = pick_threshold(y, probs, cost_fn=1, cost_fp=100)
    assert low < high
