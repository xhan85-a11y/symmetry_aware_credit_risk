"""Feature construction for baseline and symmetry-aware models."""

from __future__ import annotations

import numpy as np
import pandas as pd

RAW_FEATURES = [
    "annual_income",
    "age",
    "employment_years",
    "credit_limit",
    "utilization",
    "revolving_debt",
    "requested_loan",
    "collateral_value",
    "existing_debt",
    "interest_rate",
    "term_months",
    "monthly_payment",
]


def build_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return raw numeric features for the baseline model."""
    return df[RAW_FEATURES].copy()


def build_symmetry_aware_features(df: pd.DataFrame) -> pd.DataFrame:
    """Construct a compact symmetry-aware tabular representation.

    The features emphasize scale-invariant financial ratios and paired
    burden/buffer quantities. These transforms encode the idea that two
    applicants with proportionally similar balance sheets should be treated
    similarly even when absolute magnitudes differ.
    """
    eps = 1e-8
    monthly_income = df["annual_income"] / 12.0

    features = pd.DataFrame(index=df.index)

    # Keep a small number of raw contextual features.
    features["age"] = df["age"]
    features["employment_years"] = df["employment_years"]
    features["interest_rate"] = df["interest_rate"]
    features["term_months"] = df["term_months"]
    features["utilization"] = df["utilization"]

    # Scale-invariant financial ratios.
    features["debt_to_income"] = df["existing_debt"] / (df["annual_income"] + eps)
    features["payment_to_income"] = df["monthly_payment"] / (monthly_income + eps)
    features["loan_to_income"] = df["requested_loan"] / (df["annual_income"] + eps)
    features["loan_to_collateral"] = df["requested_loan"] / (df["collateral_value"] + eps)
    features["revolving_to_limit"] = df["revolving_debt"] / (df["credit_limit"] + eps)

    # Balance-centered variables.
    features["monthly_cash_buffer_ratio"] = (
        monthly_income - df["monthly_payment"] - 0.025 * df["existing_debt"]
    ) / (monthly_income + eps)
    features["collateral_surplus_ratio"] = (
        df["collateral_value"] - df["requested_loan"]
    ) / (df["requested_loan"] + eps)

    # Mirrored stress features. Positive and negative sides are separated so a
    # linear model can react differently to stress and surplus.
    burden = features["payment_to_income"] + 0.35 * features["debt_to_income"]
    buffer = features["monthly_cash_buffer_ratio"]
    features["stress_positive"] = np.maximum(burden - buffer, 0)
    features["buffer_positive"] = np.maximum(buffer - burden, 0)

    # Log-scale variables retain magnitude information while reducing sensitivity.
    features["log_income"] = np.log1p(df["annual_income"])
    features["log_requested_loan"] = np.log1p(df["requested_loan"])

    return features.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def split_xy(df: pd.DataFrame, feature_builder) -> tuple[pd.DataFrame, pd.Series]:
    """Create feature matrix and target vector."""
    x = feature_builder(df)
    y = df["default"].astype(int)
    return x, y
