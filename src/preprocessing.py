"""
preprocessing.py
Stratified train/test split and a federated standardizer.
Clients share only (count, mean, variance), never raw rows.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_sample(path="data/sample.csv"):
    df = pd.read_csv(path)
    y = df["label"].to_numpy()                       # -1 = Benign, +1 = Attack
    features = df.drop(columns=["label"])
    X = features.to_numpy(dtype=np.float64)
    return X, y, list(features.columns)


def split_train_test(X, y, test_size=0.2, seed=42):
    """Stratified split: both sets keep the same Benign/Attack ratio.
    The test set stays on the server and is never given to clients."""
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=seed)


class FederatedScaler:
    """Standardization (x - mean) / std computed without sharing data."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    @staticmethod
    def local_stats(X):
        """Runs on each client: returns (n, mean, variance)."""
        return len(X), X.mean(axis=0), X.var(axis=0)

    def fit(self, client_stats):
        """Runs on the server: combines the clients' statistics."""
        N = sum(n for n, _, _ in client_stats)
        mean = sum(n * m for n, m, _ in client_stats) / N
        # total variance = average within-client variance
        #                  + spread of client means around the global mean
        var = sum(n * (v + (m - mean) ** 2) for n, m, v in client_stats) / N
        self.mean_ = mean
        self.std_ = np.sqrt(var)
        self.std_[self.std_ == 0] = 1.0              # constant columns
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


if __name__ == "__main__":
    from sklearn.preprocessing import StandardScaler

    X, y, names = load_sample()
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    print("train:", X_train.shape, " test:", X_test.shape)
    print("train classes (-1, +1):", np.unique(y_train, return_counts=True)[1])
    print("test  classes (-1, +1):", np.unique(y_test, return_counts=True)[1])

    # DEMO ONLY: cut the training data into 5 pieces.
    # The real Partitioner (IID / Non-IID) comes in the next step.
    pieces = np.array_split(np.arange(len(X_train)), 5)
    stats = [FederatedScaler.local_stats(X_train[idx]) for idx in pieces]
    scaler = FederatedScaler().fit(stats)

    # Self-check: must match a normal scaler fitted on all training data
    ref = StandardScaler().fit(X_train)
    print("\nmean matches normal scaler:", np.allclose(scaler.mean_, ref.mean_))
    print("std  matches normal scaler:", np.allclose(scaler.std_, ref.scale_))

    Z = scaler.transform(X_train)
    print("scaled train mean (should be ~0):", round(float(np.abs(Z.mean(axis=0)).max()), 6))