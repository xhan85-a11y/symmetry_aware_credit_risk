"""Evaluation utilities for binary credit-risk models."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def evaluate_binary_classifier(model, x_test, y_test, model_name: str) -> dict[str, float | str]:
    """Compute classification metrics using predicted probabilities."""
    probabilities = model.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "model": model_name,
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(y_test, probabilities),
        "accuracy": accuracy_score(y_test, predictions),
        "f1": f1_score(y_test, predictions),
        "brier": brier_score_loss(y_test, probabilities),
    }


def metrics_to_frame(metrics: list[dict[str, float | str]]) -> pd.DataFrame:
    """Convert metric dictionaries to a rounded DataFrame."""
    frame = pd.DataFrame(metrics)
    numeric_cols = [c for c in frame.columns if c != "model"]
    frame[numeric_cols] = frame[numeric_cols].round(4)
    return frame


def curve_data(model, x_test, y_test) -> dict[str, tuple]:
    """Return ROC and precision-recall curve arrays."""
    probabilities = model.predict_proba(x_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, probabilities)
    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    return {"roc": (fpr, tpr), "pr": (precision, recall)}
