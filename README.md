# Symmetry-Aware Credit Risk Modeling Prototype

A lightweight research prototype for testing whether simple feature-symmetry transformations can improve credit-risk classification under distribution shift.

## Project overview

This repository implements a reproducible experiment for a narrow financial machine learning question:

> Can a simple symmetry-aware representation improve credit default prediction when applicant profiles are shifted by scale changes in income, loan amount, and financial ratios?

The prototype uses synthetic tabular credit-risk data. It compares:

1. **Baseline method:** logistic regression trained on standard engineered credit-risk features.
2. **Improved method:** logistic regression trained on a symmetry-aware feature representation that combines scale-invariant ratios, centered balance features, and mirrored stress features.

The goal is not to build a production credit model. The goal is to show how a research idea about invariance and financial data balance can be translated into clean, reproducible Python code.

## Research problem

Credit-risk models can overfit to raw financial magnitudes such as income or loan amount. In many practical settings, what matters is not only the absolute amount, but the relationship between income, debt, utilization, collateral, and repayment burden. This prototype studies whether encoding these relationships through symmetry-aware transformations improves robustness on a shifted test set.

## Why the topic matters

Financial credit-risk prediction often involves tabular variables with natural balance relationships:

- debt relative to income
- installment relative to income
- loan amount relative to collateral
- credit utilization relative to available credit
- cash buffer relative to monthly obligation

A model that uses only raw magnitudes may perform well on data drawn from the same distribution but degrade when applicant scale changes. A small, reproducible experiment helps test this idea before introducing heavier model families.

## Repository structure

```text
symmetry_aware_credit_risk/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── preprocessing.py
│   ├── baseline.py
│   ├── model.py
│   ├── evaluation.py
│   └── visualization.py
├── experiments/
│   └── run_experiment.py
├── docs/
│   ├── methodology.md
│   ├── limitations.md
│   └── research_positioning.md
├── tests/
│   └── test_basic.py
└── outputs/
    └── .gitkeep
```

## Installation

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
# On Windows:
# .venv\Scripts\activate

pip install -r requirements.txt
```

## Quick start

Run the reproducible experiment:

```bash
python experiments/run_experiment.py
```

Run tests:

```bash
python -m pytest tests
```

## Methodology summary

The experiment generates synthetic credit applicants with income, debt, collateral, utilization, interest rate, and repayment burden variables. A shifted test set is generated with larger applicant scales and slightly changed risk patterns.

The baseline model uses standardized raw and lightly engineered features. The improved model adds a symmetry-aware representation:

- scale-invariant ratios, such as debt-to-income and payment-to-income
- balance-centered transforms, such as surplus after expected payment
- mirrored stress features that represent both raw burden and financial buffer

Both methods use logistic regression to keep the comparison transparent and fast. Performance is evaluated with ROC-AUC, average precision, accuracy, F1 score, and Brier score.

## Example output

A typical run prints a table like:

```text
Model                         ROC-AUC  Avg Precision  Accuracy  F1     Brier
Baseline raw logistic         0.83     0.69           0.78      0.63   0.15
Symmetry-aware logistic       0.87     0.75           0.81      0.68   0.13
```

Exact values may vary slightly by environment, but the experiment uses a fixed random seed.

The script also writes:

```text
outputs/metrics.csv
outputs/roc_curve.png
outputs/precision_recall_curve.png
```

## Limitations

This is a research prototype using synthetic data. It is not a credit scoring product, is not calibrated for lending decisions, and should not be used for real credit approval. See `docs/limitations.md` for details.

## Future work

Possible extensions include:

- testing on public benchmark credit-risk datasets
- adding fairness and subgroup robustness analysis
- replacing logistic regression with lightweight tree models
- introducing temporal repayment histories
- validating whether the symmetry-aware representation remains useful under real distribution shifts

## Disclaimer

This repository is a research prototype. It is intended for reproducible experimentation and methodology demonstration only.
