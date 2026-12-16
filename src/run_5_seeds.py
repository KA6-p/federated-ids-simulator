"""
run_5_seeds.py
Runs FedAvg (IID), FedAvg (Non-IID) and Centralized for 5 seeds.
Each seed changes the train/test split, the client partition and the shuffling.
Run from the project root:  python experiments/run_5_seeds.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")                      # save figures without opening windows
import numpy as np
import pandas as pd

from preprocessing import load_sample, split_train_test
from federated import FederatedSimulator
from centralized import CentralizedTrainer
from perceptron import Perceptron
from evaluation import compute_metrics
from plots import accuracy_curves

SEEDS = [0, 1, 2, 3, 4]
ROUNDS = 10
N_CLIENTS = 5
METRICS = ["Accuracy", "Precision", "Recall", "F1"]


def fed_predictions(sim):
    model = Perceptron(len(sim.server.w))
    model.set_weights(*sim.server.get_weights())
    return model.predict(sim.X_test)


def main():
    out = Path("results")
    out.mkdir(exist_ok=True)

    X, y, _ = load_sample()
    rows = []
    hist = {"FedAvg (IID)": [], "FedAvg (Non-IID)": [], "Centralized": []}

    for seed in SEEDS:
        print(f"seed {seed} ...")
        X_train, X_test, y_train, y_test = split_train_test(X, y, seed=seed)

        for name, part in [("FedAvg (IID)", "iid"), ("FedAvg (Non-IID)", "noniid")]:
            sim = FederatedSimulator(X_train, y_train, X_test, y_test,
                                     n_clients=N_CLIENTS, partition=part, seed=seed)
            hist[name].append(sim.run(ROUNDS))
            rows.append({"Method": name, "Seed": seed,
                         **compute_metrics(y_test, fed_predictions(sim))})

        cen = CentralizedTrainer(X_train, y_train, X_test, y_test, seed=seed)
        hist["Centralized"].append(cen.run(ROUNDS))
        rows.append({"Method": "Centralized", "Seed": seed,
                     **compute_metrics(y_test, cen.model.predict(cen.X_test))})

    df = pd.DataFrame(rows)
    df.to_csv(out / "metrics_per_seed.csv", index=False)

    grouped = df.groupby("Method")[METRICS]
    summary = grouped.mean().round(4).astype(str) + " ± " + grouped.std().round(4).astype(str)
    summary.to_csv(out / "metrics_summary.csv")

    np.savez(out / "histories.npz", **{k: np.array(v) for k, v in hist.items()})
    fig = accuracy_curves(hist, f"Test accuracy per round (mean ± std, {len(SEEDS)} seeds)")
    fig.savefig(out / "accuracy_curves.png", dpi=150)

    print("\nFinal-round metrics, mean ± std over", len(SEEDS), "seeds:\n")
    print(summary.to_string())
    print("\nSaved to the results/ folder.")


if __name__ == "__main__":
    main()