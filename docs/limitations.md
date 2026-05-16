# Limitations

This repository is a research prototype and should not be interpreted as a deployed credit-risk system.

## Synthetic data

The dataset is generated synthetically. Although the variables and relationships are financially motivated, they do not represent real borrowers, real institutions, or real loan outcomes.

## Simplified default process

The default label is generated from a simple latent formula. Real default risk depends on many factors not represented here, including macroeconomic conditions, repayment histories, underwriting policy, fraud, and borrower behavior over time.

## Limited model family

The prototype uses logistic regression to keep the comparison interpretable and fast. The result does not prove that symmetry-aware features would outperform all nonlinear models.

## No fairness claims

The project does not include protected attributes and does not evaluate fairness, disparate impact, or subgroup calibration. Any real credit-risk modeling workflow would require careful fairness, compliance, and governance review.

## No production readiness

The code is designed for reproducible experimentation. It does not include production monitoring, model governance, secure data handling, or audit workflows.

## Evaluation scope

The distribution shift is controlled by the data generator. It is useful for testing a research idea, but it is not a substitute for evaluation on external datasets.
