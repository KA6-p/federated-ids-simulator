"""
perceptron.py
A Perceptron written from scratch in NumPy.
Labels must be -1 (Benign) or +1 (Attack).
"""
import numpy as np


class Perceptron:
    def __init__(self, n_features, lr=0.1, batch_size=32, seed=0):
        self.w = np.zeros(n_features)     # weights
        self.b = 0.0                      # bias
        self.lr = lr                      # learning rate
        self.batch_size = batch_size      # 1 = classic one-sample-at-a-time rule
        self.rng = np.random.default_rng(seed)

    def predict(self, X):
        """Return +1 (Attack) or -1 (Benign) for every row."""
        return np.where(X @ self.w + self.b > 0, 1, -1)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))

    def fit_epochs(self, X, y, epochs=1):
        """Train for a number of epochs (full passes over the data).
        Update rule: for every misclassified sample,
            w = w + lr * y * x
            b = b + lr * y
        """
        n = len(X)
        for _ in range(epochs):
            order = self.rng.permutation(n)          # shuffle every epoch
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                Xb, yb = X[idx], y[idx]
                wrong = yb * (Xb @ self.w + self.b) <= 0   # misclassified rows
                if wrong.any():
                    self.w += self.lr * (yb[wrong, None] * Xb[wrong]).sum(axis=0)
                    self.b += self.lr * yb[wrong].sum()
        return self

    # The server and clients exchange these (not the data):
    def get_weights(self):
        return self.w.copy(), self.b

    def set_weights(self, w, b):
        self.w = w.copy()
        self.b = float(b)


if __name__ == "__main__":
    import time
    from sklearn.linear_model import Perceptron as SkPerceptron
    from preprocessing import load_sample, split_train_test, FederatedScaler

    X, y, _ = load_sample()
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    scaler = FederatedScaler().fit([FederatedScaler.local_stats(X_train)])
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)

    model = Perceptron(n_features=X_train.shape[1])
    print("before training, test accuracy:", round(model.accuracy(X_test, y_test), 4))

    for epoch in range(1, 6):
        t = time.time()
        model.fit_epochs(X_train, y_train, epochs=1)
        print(f"epoch {epoch}: train {model.accuracy(X_train, y_train):.4f} | "
              f"test {model.accuracy(X_test, y_test):.4f} | {time.time() - t:.2f}s")

    sk = SkPerceptron(max_iter=5, tol=None, random_state=0).fit(X_train, y_train)
    print("sklearn Perceptron test accuracy (sanity check):",
          round(sk.score(X_test, y_test), 4))