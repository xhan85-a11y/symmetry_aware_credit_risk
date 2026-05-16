"""Run the full reproducible experiment.

Execute from the repository root:

    python experiments/run_experiment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running as a script without installing the package.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.baseline import make_baseline_model
from src.data_generator import make_train_test
from src.evaluation import curve_data, evaluate_binary_classifier, metrics_to_frame
from src.model import make_symmetry_aware_model
from src.preprocessing import (
    build_baseline_features,
    build_symmetry_aware_features,
    split_xy,
)
from src.visualization import plot_precision_recall, plot_roc


def main() -> None:
    """Train, evaluate, and save results for both models."""
    output_dir = REPO_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)

    train_df, test_df = make_train_test(n_train=5000, n_test=2500, random_state=42)

    x_train_base, y_train = split_xy(train_df, build_baseline_features)
    x_test_base, y_test = split_xy(test_df, build_baseline_features)

    x_train_sym, _ = split_xy(train_df, build_symmetry_aware_features)
    x_test_sym, _ = split_xy(test_df, build_symmetry_aware_features)

    baseline = make_baseline_model(random_state=42)
    symmetry_model = make_symmetry_aware_model(random_state=42)

    baseline.fit(x_train_base, y_train)
    symmetry_model.fit(x_train_sym, y_train)

    metrics = [
        evaluate_binary_classifier(
            baseline, x_test_base, y_test, "Baseline raw logistic"
        ),
        evaluate_binary_classifier(
            symmetry_model, x_test_sym, y_test, "Symmetry-aware logistic"
        ),
    ]

    metrics_frame = metrics_to_frame(metrics)
    print(metrics_frame.to_string(index=False))
    metrics_frame.to_csv(output_dir / "metrics.csv", index=False)

    roc_curves = {
        "Baseline raw logistic": curve_data(baseline, x_test_base, y_test)["roc"],
        "Symmetry-aware logistic": curve_data(symmetry_model, x_test_sym, y_test)["roc"],
    }
    pr_curves = {
        "Baseline raw logistic": curve_data(baseline, x_test_base, y_test)["pr"],
        "Symmetry-aware logistic": curve_data(symmetry_model, x_test_sym, y_test)["pr"],
    }

    plot_roc(roc_curves, output_dir / "roc_curve.png")
    plot_precision_recall(pr_curves, output_dir / "precision_recall_curve.png")

    print(f"\nSaved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
