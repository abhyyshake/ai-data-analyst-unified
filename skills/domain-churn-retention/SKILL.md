---
name: domain-churn-retention
category: domain
description: Customer churn and retention modeling: prediction horizon vs observation window, next-month cutoff framing, right-censoring, RFM/decay velocity features, and lift@top-k% targeting.
---
# Domain Playbook: Churn & Customer Retention Modeling

## 1. Framing & Temporal Horizon (Clarify First if Unspecified!)
- **What defines churn and over what horizon?** (e.g., no activity for 30/60/90 days, explicit cancellation next month).
- If predicting **next-month churn** from transactional/event logs:
  - Pick an explicit **observation cutoff date $T_0$**; compute ALL features strictly from $[T_0 - W, T_0]$ and define the binary label strictly from $(T_0, T_0 + 30\text{d}]$.
  - Beware **right-censoring** (new customers acquired near the end of the dataset haven't had a full horizon to churn!) and **target leakage** (drop `cancel_date`, `churn_reason`, `final_invoice`, or post-cutoff support tickets!).
- Validate using **out-of-time** (chronological) split if timestamps exist, or `GroupKFold` by `customer_id` if multiple snapshots per customer exist.

## 2. High-Signal Churn Features
- **RFM & Behavioral Velocity:** Recency (days since last purchase/login), Frequency trend (`activity_last_30d / (activity_prev_60d + 1)` — **usage decay** beats raw totals!), Monetary trend, tenure.
- **Friction & Engagement Signals:** Support ticket spikes, payment failures, unresolved issues, plan downgrades, missingness indicators on optional profile/engagement fields.
- **Contract / Lifecycle:** Days until contract renewal, billing cycle (monthly vs annual), price-per-usage ratio.

## 3. Evaluation & Actionability
- Primary metrics: **ROC-AUC**, **PR-AUC**, and **Lift / Capture @ Top 10–20%** (retention teams only have budget to contact the top deciles!).
- Ask if retention outreach cost vs saved customer LTV is known -> if so, load `bayesian-cost-thresholds` to calibrate probabilities and pick the profit-maximizing contact threshold.
