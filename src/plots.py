"""
plots.py
Matplotlib figures.
"""
import numpy as np
import matplotlib.pyplot as plt


def accuracy_curves(histories, title="Test accuracy per round"):
    """histories: dict name -> list of accuracies (one run)
                  or 2D array (n_runs x rounds) to draw a mean +/- std band."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, h in histories.items():
        h = np.atleast_2d(np.asarray(h, dtype=float))
        mean = h.mean(axis=0)
        x = np.arange(1, h.shape[1] + 1)
        ax.plot(x, mean, marker="o", label=name)
        if h.shape[0] > 1:
            std = h.std(axis=0)
            ax.fill_between(x, mean - std, mean + std, alpha=0.2)
    ax.set_xlabel("Round (epoch for the centralized model)")
    ax.set_ylabel("Test accuracy")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig



def confusion_fig(cm, title="Confusion matrix"):
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    labels = ["Benign", "Attack"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


def client_sizes_fig(sizes):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar([f"C{i + 1}" for i in range(len(sizes))], sizes)
    ax.set_ylabel("Training rows")
    ax.set_title("Data per client")
    fig.tight_layout()
    return fig