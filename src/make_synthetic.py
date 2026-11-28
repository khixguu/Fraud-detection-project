"""Generate a creditcard.csv-style dataset (Time, V1..V28, Amount, Class).

Used as a fallback so the project runs end to end without downloading anything.
For real results, drop the Kaggle "Credit Card Fraud Detection" file at data/creditcard.csv.
"""
import numpy as np
import pandas as pd


def make_synthetic(n=60_000, fraud_rate=0.005, seed=42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    time = np.sort(rng.uniform(0, 172_800, n))  # two days, in seconds
    y = (rng.random(n) < fraud_rate).astype(int)

    X = rng.normal(0, 1, size=(n, 28))
    # Fraud shifts a handful of features, with enough noise that classes overlap.
    shifts = {2: -1.8, 3: 1.6, 9: -1.5, 11: -2.0, 13: -2.2, 16: -1.2}
    for col, shift in shifts.items():
        X[y == 1, col] += shift + rng.normal(0, 0.8, (y == 1).sum())

    amount = rng.lognormal(3.2, 1.2, n)
    amount[y == 1] = rng.lognormal(3.8, 1.5, (y == 1).sum())

    df = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 29)])
    df.insert(0, "Time", time)
    df["Amount"] = amount.round(2)
    df["Class"] = y
    return df


if __name__ == "__main__":
    df = make_synthetic()
    df.to_csv("data/creditcard.csv", index=False)
    print(f"Wrote data/creditcard.csv: {len(df)} rows, {df.Class.sum()} fraud")
