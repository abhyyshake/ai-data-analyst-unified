---
name: data-visualization-storytelling
category: core
description: Publication-grade matplotlib/seaborn charts & multi-panel visual reports: chart-type selection, readable labels, annotations, skewness handling, and clean PNG export to plots/.
---
# Data Visualization & Visual Reporting Best Practices

## 1. Pick the Right Chart for the Question
- **Distribution (numeric):** Histogram + KDE (or log-scale if heavy-tailed); Box/Violin plot when comparing across categories.
- **Category comparison:** Horizontal bar chart sorted by value (top 15 + "Other" if high cardinality), with exact value/percentage annotations.
- **Relationship (2 numerics):** Scatter plot (with alpha transparency or hexbin if N > 5,000) + trendline / Pearson & Spearman `r` in subtitle.
- **Time trend:** Line plot sorted chronologically with rolling average overlay and clear date tick rotation.
- **Multi-variable / Correlation:** Annotated lower-triangle correlation heatmap (`coolwarm`, `vmin=-1, vmax=1`).
- **Missingness visual:** Horizontal bar chart of missing % per column or missingness matrix heatmap.
- **Visual Report ("build a graph report"):** Create a clean 2x2 multi-panel `fig, axes = plt.subplots(2, 2, figsize=(13, 9))` dashboard covering the key angles in one cohesive figure!

## 2. Publication-Grade Polish & Saving
- Always set clear `title`, `xlabel`, `ylabel`, legend (if multi-series), light grid (`alpha=0.3`), and `plt.tight_layout()`.
- Save to `plots/<descriptive_name>.png` at `dpi=140` (`bbox_inches='tight'`) and call `plt.close('all')`.
- In your text reply, explain the **exact takeaway** shown by the graph (peaks, outliers, group gaps, trends) grounded in computed numbers — never just say "here is the chart."
