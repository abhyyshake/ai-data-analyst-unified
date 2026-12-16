---
name: domain-credit-default
category: domain
description: Credit risk and loan default modeling: MNAR income/employment missingness signals, DTI/utilization ratios, KS & Gini metrics, monotonic/explainable pipelines, and asymmetric default-loss Bayesian thresholds.
---
# Domain Playbook: Credit Risk & Loan Default Modeling

## 1. Informative Missingness Is Gold in Credit Risk
- Missing `salary`, `annual_income`, `employment_length`, or `credit_history` is frequently **MNAR** (applicants omit fields when values are weak/unstable).
- ALWAYS run `mlt.diagnose_missingness(df, target)` and check default-rate lift for missing vs present groups! Report any strong lift to the user and keep explicit missingness indicators (`add_indicator=True`) inside the Pipeline.

## 2. Domain Features & Leakage Checks
- **Key Financial Ratios:** Debt-to-Income (`debt / income`), Loan-to-Income (`loan_amount / income`), Credit Utilization (`balance / credit_limit`), Payment-to-Income, delinquency counts, inquiry velocity, credit history length.
- **Leakage Traps:** Drop post-origination columns (`recovery_amount`, `total_pymnt`, `last_pymnt_date`, `collection_fee`, `loan_status_detail`) — anything unknown at application time!
- **Fairness Awareness:** Flag protected attributes (`gender`, `race`, `religion`, `age` in regulated lending) and ask the user whether to exclude them from features while auditing subgroup disparity.

## 3. Credit-Standard Evaluation & Bayesian Cost Thresholds
- Report **ROC-AUC**, **Gini (`2 * AUC - 1`)**, **KS statistic** (`max |TPR - FPR|`), **PR-AUC**, and **Brier score** (calibration is legally/financially critical for Expected Credit Loss: `EL = PD * LGD * EAD`!).
- Default loss (`LGD * Principal`, FN) is far larger than lost interest margin on a declined good borrower (FP). Load `bayesian-cost-thresholds`, calibrate PD (`CalibratedClassifierCV`), and optimize the approval cutoff using the Bayes decision threshold $t^* = C_{\text{FP}} / (C_{\text{FP}} + C_{\text{FN}})$.
