"""Basic tests for the research prototype."""

from src.data_generator import make_train_test
from src.preprocessing import build_baseline_features, build_symmetry_aware_features


def test_data_generator_shapes():
    """Generated train/test data should have expected rows and target column."""
    train, test = make_train_test(n_train=100, n_test=50, random_state=7)
    assert len(train) == 100
    assert len(test) == 50
    assert "default" in train.columns
    assert set(train["default"].unique()).issubset({0, 1})


def test_feature_builders_no_missing_values():
    """Feature builders should produce numeric matrices without missing values."""
    train, _ = make_train_test(n_train=100, n_test=50, random_state=9)
    baseline = build_baseline_features(train)
    symmetry = build_symmetry_aware_features(train)

    assert baseline.isna().sum().sum() == 0
    assert symmetry.isna().sum().sum() == 0
    assert symmetry.shape[1] > baseline.shape[1]
