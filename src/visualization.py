"""Plotting helpers for model comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_roc(curves: dict[str, tuple], output_path: str | Path) -> None:
    """Save a ROC curve comparison."""
    plt.figure(figsize=(7, 5))
    for label, (fpr, tpr) in curves.items():
        plt.plot(fpr, tpr, label=label)
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_precision_recall(curves: dict[str, tuple], output_path: str | Path) -> None:
    """Save a precision-recall curve comparison."""
    plt.figure(figsize=(7, 5))
    for label, (precision, recall) in curves.items():
        plt.plot(recall, precision, label=label)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
