"""
mlp.py
A multi-layer perceptron (MLP) written from scratch in NumPy.

Architecture:  39 inputs -> hidden layer(s) with ReLU -> 1 sigmoid output.
Loss:          binary cross-entropy, trained with mini-batch gradient descent
               (backpropagation).
Labels:        -1 (Benign) / +1 (Attack), the same convention as before.

All weights and biases can be flattened into ONE vector, so the federated
server can average them exactly like before (FedAvg).
"""
import numpy as np


class MLP:
    def __init__(self, n_features, hidden=(32, 16), lr=0.05, batch_size=64, seed=0):
        self.sizes = [n_features, *hidden, 1]      # e.g. [39, 32, 16, 1]
        self.lr = lr
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:]):
            # He initialization (suits ReLU); small random numbers break symmetry
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out)))
            self.b.append(np.zeros(n_out))

    @property
    def n_params(self):
        return sum(w.size for w in self.W) + sum(b.size for b in self.b)

    # ---------------------------------------------------------- forward pass
    def _forward(self, X):
        acts = [X]
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = acts[-1] @ W + b
            if i < last:
                acts.append(np.maximum(z, 0.0))                       # ReLU
            else:
                acts.append(1.0 / (1.0 + np.exp(-np.clip(z, -30, 30))))  # sigmoid
        return acts

    def predict_proba(self, X):
        """Probability of Attack."""
        return self._forward(X)[-1].ravel()

    def predict(self, X):
        """+1 (Attack) or -1 (Benign)."""
        return np.where(self.predict_proba(X) > 0.5, 1, -1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))

    # ------------------------------------------------------------- training
    def fit_epochs(self, X, y, epochs=1):
        """Mini-batch gradient descent for a number of epochs (shuffled each epoch)."""
        t = ((y + 1) / 2).reshape(-1, 1)           # labels -1/+1 -> 0/1
        n = len(X)
        for _ in range(epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                self._step(X[idx], t[idx])
        return self

    def _step(self, Xb, tb):
        """One backpropagation step on a mini-batch."""
        acts = self._forward(Xb)
        delta = (acts[-1] - tb) / len(Xb)          # dLoss/dz at the output (BCE + sigmoid)
        for i in reversed(range(len(self.W))):
            grad_W = acts[i].T @ delta
            grad_b = delta.sum(axis=0)
            if i > 0:                              # pass the error to the previous layer
                delta = (delta @ self.W[i].T) * (acts[i] > 0)
            self.W[i] -= self.lr * grad_W
            self.b[i] -= self.lr * grad_b

    # -------- weights are exchanged as ONE flat vector (what FedAvg averages)
    def get_weights(self):
        flat = np.concatenate([w.ravel() for w in self.W] + [b.ravel() for b in self.b])
        return flat, 0.0                           # 2nd value kept for interface compatibility

    def set_weights(self, w, b=0.0):
        pos = 0
        for i, W in enumerate(self.W):
            self.W[i] = w[pos:pos + W.size].reshape(W.shape).copy()
            pos += W.size
        for i, bias in enumerate(self.b):
            self.b[i] = w[pos:pos + bias.size].copy()
            pos += bias.size