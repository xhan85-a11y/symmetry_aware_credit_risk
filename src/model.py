"""Improved symmetry-aware model.

The estimator is intentionally lightweight: it uses logistic regression over a
research-motivated feature representation rather than a heavy neural network.
"""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_symmetry_aware_model(random_state: int = 42) -> Pipeline:
    """Create the improved model used with symmetry-aware features."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=random_state,
                ),
            ),
        ]
    )
