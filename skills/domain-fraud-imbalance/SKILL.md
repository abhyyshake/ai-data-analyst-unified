---
name: domain-fraud-imbalance
category: domain
description: Fraud detection and extreme class imbalance (<5% positives): PR-AUC & Recall@FPR metrics, velocity/burst features, chargeback delay gap, cost-weights over blind SMOTE, and Bayesian thresholds.
---
# Domain Playbook: Fraud Detection & Extreme Class Imbalance

## 1. Metrics & Anti-Patterns Under Severe Imbalance (0.1%–5% positives)
- **NEVER optimize or report raw Accuracy** (a model predicting all zeros gets 99.5% accuracy!).
- Primary metrics: **PR-AUC (Average Precision)**, **Recall @ Fixed FPR** (e.g., Recall at 1% or 2% false-positive rate), and **Expected Monetary Cost** (fraud loss vs customer friction/manual review cost).
- **Avoid blind SMOTE on high-dimensional tabular data:** SMOTE often creates unrealistic synthetic points and blurs boundaries (and leaks badly if run before splitting!). Prefer **cost-sensitive class weights** (`class_weight='balanced'`), **calibrated probabilities**, and **Bayesian cost thresholding** (`bayesian-cost-thresholds`).

## 2. Leakage & Temporal Verification Delay
- Fraud labels arrive with **chargeback/investigation delay** (days to weeks). ALWAYS split **chronologically** (train on past, validate/test on future) — never random-shuffle transactional fraud!
- Never include post-fraud features (`chargeback_flag`, `investigation_status`, `refund_issued`, `blocked_at`).
- If multiple transactions share a `user_id`/`card_id`/`device_id`, verify whether entity leakage crosses the split.

## 3. High-Signal Fraud Features (Strictly Causal!)
- **Velocity & Bursting:** Transaction count & spend sum per user/card/device in rolling past windows (1h, 24h, 7d), time since previous transaction.
- **Behavioral Deviation:** Ratio/z-score of current amount vs the user's historical expanding mean/median; new country/device/IP/merchant-category indicator; odd-hour transaction flag.
- **Missingness & Mismatch Indicators:** Missing billing/AVS/CVV/device fields often strongly indicate fraud — preserve `add_indicator=True`!

## 4. Threshold & Operational Decision
- Fraud FN (missed fraud amount) is typically 10x–100x more costly than FP (step-up auth or review). Load `bayesian-cost-thresholds` and ask the user for FN:FP cost ratio or max review capacity.
