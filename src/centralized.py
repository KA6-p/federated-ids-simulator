"""
centralized.py
Baseline: one MLP trained on ALL training data pooled together.
"""
from mlp import MLP
from preprocessing import FederatedScaler
from federated import HIDDEN, LR, BATCH


class CentralizedTrainer:
    def __init__(self, X_train, y_train, X_test, y_test,
                 hidden=HIDDEN, lr=LR, batch_size=BATCH, seed=0):
        scaler = FederatedScaler().fit([FederatedScaler.local_stats(X_train)])
        self.X, self.y = scaler.transform(X_train), y_train
        self.X_test, self.y_test = scaler.transform(X_test), y_test
        # same seed as the federated server -> same starting weights (fair comparison)
        self.model = MLP(X_train.shape[1], hidden, lr, batch_size, seed)

    def run(self, epochs):
        """Returns test accuracy after each epoch."""
        history = []
        for _ in range(epochs):
            self.model.fit_epochs(self.X, self.y, epochs=1)
            history.append(self.model.accuracy(self.X_test, self.y_test))
        return history