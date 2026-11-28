from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/creditcard.csv")
TARGET = "Class"


def load_data(path=DATA_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        from make_synthetic import make_synthetic

        print(f"{path} not found, generating synthetic data (swap in the Kaggle file for real results).")
        path.parent.mkdir(parents=True, exist_ok=True)
        make_synthetic().to_csv(path, index=False)
    return pd.read_csv(path)


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != TARGET]


def time_split(df: pd.DataFrame, train_frac=0.7, val_frac=0.15):
    """Chronological split: train on the past, validate and test on the future."""
    df = df.sort_values("Time").reset_index(drop=True)
    n = len(df)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def load_split(path=DATA_PATH):
    return time_split(load_data(path))
