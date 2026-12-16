"""
partitioner.py
Decides which training rows belong to which client.
"""
import numpy as np


def iid_partition(n_samples, n_clients, seed=0):
    """Random equal split: every client sees the same kind of data."""
    rng = np.random.default_rng(seed)
    return np.array_split(rng.permutation(n_samples), n_clients)


def non_iid_partition(y, n_clients, alpha=0.5, seed=0):
    """Label-skewed split using a Dirichlet distribution.
    Small alpha = very uneven (some clients mostly Benign, others mostly Attack).
    Large alpha = close to IID."""
    rng = np.random.default_rng(seed)
    client_idx = [[] for _ in range(n_clients)]
    for cls in np.unique(y):
        idx = rng.permutation(np.where(y == cls)[0])
        shares = rng.dirichlet(alpha * np.ones(n_clients))
        cuts = (np.cumsum(shares) * len(idx)).astype(int)[:-1]
        for c, part in enumerate(np.split(idx, cuts)):
            client_idx[c].extend(part.tolist())
    return [np.array(ci, dtype=int) for ci in client_idx]