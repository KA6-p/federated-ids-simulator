"""
federated.py
Federated learning with FedAvg:
  Client = holds private data and trains locally.
  Server = averages the clients' weights.
  FederatedSimulator = runs the rounds and records accuracy.
"""
import numpy as np
from perceptron import Perceptron
from preprocessing import FederatedScaler
from partitioner import iid_partition, non_iid_partition


class Client:
    def __init__(self, cid, X, y, seed=0):
        self.cid = cid
        self.X, self.y = X, y             # private data, never leaves the client
        self.n = len(X)
        self.rng = np.random.default_rng(seed)

    def stats(self):
        """Only (count, mean, variance) are shared, for the federated scaler."""
        return FederatedScaler.local_stats(self.X)

    def apply_scaler(self, scaler):
        self.X = scaler.transform(self.X)

    def train(self, w, b, epochs, batch_size):
        """Start from the global weights, train locally, return new weights."""
        model = Perceptron(len(w), batch_size=batch_size,
                           seed=int(self.rng.integers(1_000_000_000)))
        model.set_weights(w, b)
        model.fit_epochs(self.X, self.y, epochs)
        w_new, b_new = model.get_weights()
        return w_new, b_new, self.n


class Server:
    def __init__(self, n_features):
        self.w = np.zeros(n_features)
        self.b = 0.0

    def get_weights(self):
        return self.w.copy(), self.b

    def aggregate(self, updates):
        """FedAvg: weighted average, each client weighted by its data size."""
        N = sum(n for _, _, n in updates)
        self.w = sum(n * w for w, _, n in updates) / N
        self.b = sum(n * b for _, b, n in updates) / N


class FederatedSimulator:
    def __init__(self, X_train, y_train, X_test, y_test, n_clients=5,
                 partition="iid", alpha=0.5, local_epochs=1,
                 batch_size=32, seed=0):
        if partition == "iid":
            parts = iid_partition(len(X_train), n_clients, seed)
        else:
            parts = non_iid_partition(y_train, n_clients, alpha, seed)

        self.clients = [Client(i, X_train[p], y_train[p], seed + i)
                        for i, p in enumerate(parts) if len(p) > 0]

        # Federated scaling: the server only sees (n, mean, var) from each client
        scaler = FederatedScaler().fit([c.stats() for c in self.clients])
        self.scaler = scaler        # kept so the app can scale new flows
        for c in self.clients:
            c.apply_scaler(scaler)

        self.X_test = scaler.transform(X_test)   # test set stays on the server
        self.y_test = y_test
        self.server = Server(X_train.shape[1])
        self.local_epochs = local_epochs
        self.batch_size = batch_size

    def evaluate(self):
        model = Perceptron(len(self.server.w))
        model.set_weights(*self.server.get_weights())
        return model.accuracy(self.X_test, self.y_test)

    def run(self, rounds):
        """Returns the global model's test accuracy after each round."""
        history = []
        for _ in range(rounds):
            w, b = self.server.get_weights()
            updates = [c.train(w, b, self.local_epochs, self.batch_size)
                       for c in self.clients]
            self.server.aggregate(updates)
            history.append(self.evaluate())
        return history


if __name__ == "__main__":
    from preprocessing import load_sample, split_train_test
    from centralized import CentralizedTrainer

    X, y, _ = load_sample()
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    rounds = 10

    fed_iid = FederatedSimulator(X_train, y_train, X_test, y_test,
                                 n_clients=5, partition="iid").run(rounds)
    fed_non = FederatedSimulator(X_train, y_train, X_test, y_test,
                                 n_clients=5, partition="noniid").run(rounds)
    cen = CentralizedTrainer(X_train, y_train, X_test, y_test).run(rounds)

    print("round | FedAvg IID | FedAvg Non-IID | Centralized")
    for r in range(rounds):
        print(f"{r + 1:5d} | {fed_iid[r]:10.4f} | {fed_non[r]:14.4f} | {cen[r]:.4f}")