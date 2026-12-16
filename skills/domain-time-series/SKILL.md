---
name: domain-time-series
category: domain
description: Time-series forecasting and temporal modeling: strict chronological TimeSeriesSplit, causal shift(1) lags/rolling windows, Seasonal Naive baseline, MASE/WAPE/pinball metrics, and calendar/trend features.
---
# Domain Playbook: Time-Series Forecasting & Temporal Analysis

## 1. Strict Temporal Integrity (Zero Random Shuffling!)
- **NEVER use random `train_test_split(..., shuffle=True)` or random `KFold` on time-series!** That leaks future information into the past and yields wildly optimistic fake metrics.
- Sort chronologically; use **expanding-window or rolling-origin `TimeSeriesSplit`** and hold out the **most recent horizon** as the locked test set.
- Confirm sampling frequency (hourly/daily/weekly/monthly), check for missing timestamps/gaps, and clarify the required **forecast horizon $H$** (e.g., 7 days vs 30 days ahead) if unspecified.
- Run `mlt.analyze_temporal_issues(df, datetime_col)` first to audit irregular gaps (`>5x` median), timezone consistency, seasonality CV, recommended chronological 80/20 split, and Q1-vs-Q4 KS-test covariate drift.

## 2. Strictly Causal Feature Engineering
- Every lag & rolling feature MUST be shifted by at least the forecast horizon (`shift(1)` for 1-step, `shift(H)` for direct $H$-step):
  - Lags (`y.shift(1)`, `y.shift(7)`, `y.shift(28)`), causal rolling mean/std/min/max (`y.shift(1).rolling(7).mean()`), EWMA.
  - Calendar/cyclical encodings: `dayofweek`, `month`, `is_weekend`, `sin/cos` harmonics, trend index.
- For panel/multi-SKU data, compute lags/rolling/ffill **strictly within `.groupby(series_id)`**!
- Never backfill (`bfill`) or globally median-impute missing time-series values; use causal `ffill` + missingness indicator.

## 3. Baselines, Models & Scale-Aware Metrics
- **Mandatory Baselines:** Compare against **Naive (`y_{t-1}`)** and **Seasonal Naive (`y_{t-s}`)** — a complex ML model that doesn't beat Seasonal Naive is useless!
- Benchmark `Ridge`/linear trend+seasonality, `HistGradientBoostingRegressor` (with lag/calendar features), and `statsmodels` (`ExponentialSmoothing` / `SARIMAX`) when appropriate.
- Report **MAE**, **RMSE**, **WAPE** (`sum|y-yhat|/sum|y|` — handles zeros safely unlike MAPE!), and **MASE** (error relative to Seasonal Naive). Offer prediction intervals (quantile loss `loss='quantile'` at 0.1 / 0.5 / 0.9) when uncertainty matters.
