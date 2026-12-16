---
name: eda-and-data-cleaning
category: core
description: Universal data profiling, entity granularity checks, mixed alphanumeric/currency/unit/date parsing, sentinel detection, outlier triage, and safe non-destructive cleaning.
---
# EDA & Principled Data Cleaning

## 1. Universal Discovery & Anomaly Probe First (`mlt.deep_data_audit`)
- For messy CSVs with unknown encodings/delimiters or `>50k` rows, use `mlt.smart_read_csv(path)` (handles `utf-8`/`latin-1`/`cp1252`, delimiter sniffing, and memory downcasting).
- Run `mlt.deep_data_audit(df)` to uncover **unknown-unknown** syntactic patterns across the ENTIRE column (not just `head()`!): distinct format signatures (`$d,ddd.dd` vs `d.ddd,dd €` vs `dd/dd/dddd`), sentinel value spikes (`-999`, `?`, `0`), whitespace/case duplicates (`'Active'` vs `'ACTIVE'`), zeros/negatives, and exact duplicate counts.
- When relevant, also run composable forensic probes: `mlt.detect_encoding_issues(df)` (mojibake, null bytes, BOM/zero-width chars), `mlt.check_cross_column_consistency(df)` (`end < start`, `revenue - cost != profit`, `age` vs `dob`), `mlt.detect_fuzzy_duplicates(df, col)` (category typos), `mlt.check_multicollinearity(df)` (VIF), and `mlt.analyze_sparsity(df)`.
- Verify **what 1 row represents** (customer, order, transaction, time-step) and primary-key uniqueness.
- For multi-file inputs, measure exact **key overlap %** and **cardinality (1:1, 1:N, M:N)** before merging. Warn or ask before M:N joins that multiply rows; report unmatched keys before choosing `inner` vs `left` vs `outer`.

## 2. Mixed Alphanumeric, Currencies, Units & Dates
- **Never apply naive regex stripping blindly!** Inspect distinct formatting patterns first:
  - European decimals (`"1.234,56 €"`): strip currency/spaces, remove `.` thousands separator, replace `,` with `.` before float cast.
  - Accounting negatives (`"($1,200.50)"`): detect parentheses and preserve the `-` sign!
  - Multi-currency columns (e.g., USD + JPY/INR indicated by another `country`/`currency` column): NEVER sum raw numbers across currencies without flagging/asking the user.
  - Composite strings (`"120/80 mmHg"`, `"$50k-$70k"`, `"5ft 10in"`): split into meaningful numeric sub-features (`systolic`, `diastolic`; `min_val`, `max_val`) instead of coercing to `NaN`.
  - Percentages (`"12.5%"`): strip `%` and document scale (`0.125` vs `12.5`).
- **Dates**: Inspect all date formats across the full column. If slash dates contain any first-field > 12 (e.g., `16/01/2026`, `31/01/2026`) and no second-field > 12, use `dayfirst=True` empirically! If *every* slash date has both fields <= 12, ask the user before parsing. Always verify `min`, `max`, and month distribution after parsing!
- **Never misclassify real features as IDs** by substring (`humidity`, `paid_amount`, `width` are NOT IDs). Identify IDs by uniqueness ratio (~100%) + semantic inspection.

## 3. Sentinels, Impossible Values & Outliers
- Scan for domain sentinels (`?`, `N/A`, `-999`, `9999`, `1900-01-01`, `bmi == 0`, `age < 0`, `ship_date < order_date`). Distinguish **corrupted errors** from **valid business semantics** (e.g., negative `quantity` = returns vs errors -> ask the user if impact is high!).
- **NEVER blindly `dropna()`** when it removes a large share of rows (>5-10%)! Preserve rows, flag missingness (see `missingness-diagnostics`), and report exact before/after row & null counts.
- **Outliers**: Separate impossible entry bugs from genuine heavy tails (income, revenue). Prefer log/Yeo-Johnson transforms, robust losses, or post-split winsorization over deleting genuine tail records.

## 4. Glass-Box State-Diff Verification (`mlt.audit_cleaning_diff`)
- Always run `mlt.audit_cleaning_diff(raw_df, clean_df)` after cleaning to verify and display to the user:
  - Exact before/after row delta, per-column dtype shifts, and null deltas (immediately catching silent coercion NaN explosions!).
  - Side-by-side sample mutated cells (`raw -> clean`), zero stringified nulls (`'nan'`, `'none'`, `'<na>'`), and valid parsed numeric/date ranges.
- Quarantine unresolvable/corrupted records into `data/exceptions.csv` instead of silently deleting them, and save clean output to `data/<name>.parquet`.
