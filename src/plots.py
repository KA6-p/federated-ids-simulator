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