"""Synthetic credit-risk data generator.

The generator creates a tabular applicant dataset with financially meaningful
relationships while remaining small enough to run quickly on a laptop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def generate_credit_data(
    n_samples: int = 5000,
    random_state: int = 42,
    shift: bool = False,
) -> pd.DataFrame:
    """Generate synthetic credit-risk applicants.

    Parameters
    ----------
    n_samples:
        Number of rows to generate.
    random_state:
        Seed for reproducibility.
    shift:
        If True, generate a distribution-shifted sample with larger income and
        loan scales and slightly altered risk noise.

    Returns
    -------
    pandas.DataFrame
        Applicant features and binary default label.
    """
    rng = np.random.default_rng(random_state)

    income_scale = 1.22 if shift else 1.0
    loan_scale = 1.35 if shift else 1.0
    noise_scale = 0.42 if shift else 0.35

    annual_income = rng.lognormal(mean=np.log(62000 * income_scale), sigma=0.45, size=n_samples)
    annual_income = np.clip(annual_income, 18000, 260000)

    age = rng.integers(21, 70, size=n_samples)
    employment_years = np.clip((age - 21) * rng.beta(2.2, 5.0, size=n_samples), 0, 40)

    credit_limit = annual_income * rng.uniform(0.20, 0.85, size=n_samples)
    utilization = rng.beta(2.1, 3.4, size=n_samples)
    revolving_debt = credit_limit * utilization

    requested_loan = annual_income * rng.lognormal(mean=np.log(0.42 * loan_scale), sigma=0.42, size=n_samples)
    requested_loan = np.clip(requested_loan, 3000, 180000)

    collateral_value = requested_loan * rng.lognormal(mean=np.log(1.2), sigma=0.35, size=n_samples)
    existing_debt = revolving_debt + annual_income * rng.beta(1.4, 8.5, size=n_samples)

    interest_rate = 0.045 + 0.18 * utilization + rng.normal(0, 0.015, size=n_samples)
    interest_rate = np.clip(interest_rate, 0.03, 0.32)

    term_months = rng.choice([24, 36, 48, 60, 72], size=n_samples, p=[0.12, 0.26, 0.26, 0.28, 0.08])
    monthly_rate = interest_rate / 12.0
    monthly_payment = requested_loan * (
        monthly_rate * (1 + monthly_rate) ** term_months
    ) / ((1 + monthly_rate) ** term_months - 1)

    monthly_income = annual_income / 12.0
    debt_to_income = existing_debt / annual_income
    payment_to_income = monthly_payment / monthly_income
    loan_to_collateral = requested_loan / np.maximum(collateral_value, 1.0)
    income_buffer = monthly_income - monthly_payment - (existing_debt * 0.025)

    # Latent default probability uses ratios more strongly than raw magnitudes.
    # This makes the symmetry-aware representation plausible but not guaranteed.
    logit = (
        -2.10
        + 2.55 * debt_to_income
        + 3.00 * payment_to_income
        + 1.25 * utilization
        + 0.90 * loan_to_collateral
        - 0.018 * employment_years
        - 0.000006 * income_buffer
        + rng.normal(0, noise_scale, size=n_samples)
    )

    default_probability = sigmoid(logit)
    default = rng.binomial(1, default_probability)

    return pd.DataFrame(
        {
            "annual_income": annual_income,
            "age": age,
            "employment_years": employment_years,
            "credit_limit": credit_limit,
            "utilization": utilization,
            "revolving_debt": revolving_debt,
            "requested_loan": requested_loan,
            "collateral_value": collateral_value,
            "existing_debt": existing_debt,
            "interest_rate": interest_rate,
            "term_months": term_months,
            "monthly_payment": monthly_payment,
            "default": default,
        }
    )


def make_train_test(
    n_train: int = 5000,
    n_test: int = 2500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create training data and a shifted test set."""
    train = generate_credit_data(n_train, random_state=random_state, shift=False)
    test = generate_credit_data(n_test, random_state=random_state + 1, shift=True)
    return train, test
