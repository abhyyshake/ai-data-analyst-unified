# core/eda_report.py
"""Fast, self-contained, session-scoped HTML EDA report generator.

Replaces heavy/fragile ydata-profiling with a <1s deterministic HTML report that automatically
invalidates whenever the underlying session dataset changes.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def load_tabular_file(path: Path) -> pd.DataFrame:
    """Load common tabular formats safely without assuming CSV-only."""
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".pkl":
        return pd.read_pickle(path)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix == ".json":
        return pd.read_json(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t")
    # CSV fallback with delimiter sniffing
    return pd.read_csv(path, sep=None, engine="python")


def pick_primary_dataset(workspace_dir: Path) -> Optional[Path]:
    """Select the newest cleaned dataset in data/, falling back to the newest tabular file in raw/."""
    tabular_exts = {".parquet", ".csv", ".tsv", ".xlsx", ".xls", ".json", ".jsonl", ".pkl"}

    for sub in ("data", "raw"):
        d = workspace_dir / sub
        if not d.exists():
            continue
        candidates = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in tabular_exts]
        if candidates:
            return max(candidates, key=lambda p: p.stat().st_mtime)
    return None


def _fmt(val) -> str:
    if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
        return "—"
    if isinstance(val, (float, np.floating)):
        return f"{float(val):,.3f}"
    return html.escape(str(val))


def generate_html_eda_report(dataset_path: Path, report_path: Path) -> Path:
    """Generate (or return up-to-date cached) HTML EDA report invalidated by source mtime."""
    if report_path.exists() and report_path.stat().st_mtime >= dataset_path.stat().st_mtime:
        return report_path

    df = load_tabular_file(dataset_path)
    n_rows, n_cols = df.shape
    total_cells = max(1, n_rows * n_cols)
    missing_cells = int(df.isna().sum().sum())
    dup_rows = int(df.duplicated().sum())
    mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

    # Column summary cards
    col_rows = []
    for col in df.columns:
        s = df[col]
        nulls = int(s.isna().sum())
        null_pct = (nulls / n_rows * 100.0) if n_rows else 0.0
        uniq = int(s.nunique(dropna=True))

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean = s.dropna()
            stats_html = (
                f"mean={_fmt(clean.mean())} | med={_fmt(clean.median())} | "
                f"min={_fmt(clean.min())} | max={_fmt(clean.max())}"
                if len(clean)
                else "All missing"
            )
        else:
            vc = s.dropna().astype(str).value_counts().head(4)
            stats_html = ", ".join(f"{html.escape(k[:28])} ({v})" for k, v in vc.items()) or "All missing"

        badge_color = "#dc2626" if null_pct > 20 else ("#d97706" if null_pct > 0 else "#16a34a")
        col_rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(str(col))}</strong></td>"
            f"<td><code>{html.escape(str(s.dtype))}</code></td>"
            f"<td style='color:{badge_color};font-weight:600'>{nulls:,} ({null_pct:.1f}%)</td>"
            f"<td>{uniq:,}</td>"
            f"<td style='font-size:12px;color:#334155'>{stats_html}</td>"
            f"</tr>"
        )

    # Numeric correlation table
    num_df = df.select_dtypes(include=[np.number])
    corr_html = "<p style='color:#64748b'>Not enough numeric columns for correlation matrix.</p>"
    if num_df.shape[1] >= 2:
        corr = num_df.iloc[:, :12].corr(numeric_only=True)
        headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in corr.columns)
        body = []
        for idx, row in corr.iterrows():
            cells = []
            for val in row:
                if pd.isna(val):
                    cells.append("<td>—</td>")
                else:
                    intensity = min(0.75, abs(float(val)) * 0.75)
                    bg = f"rgba(37,99,235,{intensity:.2f})" if val >= 0 else f"rgba(220,38,38,{intensity:.2f})"
                    fg = "#fff" if intensity > 0.45 else "#0f172a"
                    cells.append(f"<td style='background:{bg};color:{fg};text-align:center'>{val:.2f}</td>")
            body.append(f"<tr><th>{html.escape(str(idx))}</th>{''.join(cells)}</tr>")
        corr_html = f"<div style='overflow-x:auto'><table><thead><tr><th></th>{headers}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"

    # Top-10 preview
    preview_html = df.head(10).to_html(index=False, border=0, classes="preview-table")

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>EDA Report — {html.escape(dataset_path.name)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
  h1 {{ margin:0 0 4px 0; font-size:22px; }}
  .sub {{ color:#64748b; font-size:13px; margin-bottom:20px; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:24px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:14px; }}
  .card .lbl {{ font-size:11px; text-transform:uppercase; letter-spacing:0.06em; color:#64748b; font-weight:700; }}
  .card .val {{ font-size:22px; font-weight:800; margin-top:4px; }}
  .panel {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:18px; margin-bottom:20px; }}
  .panel h2 {{ margin:0 0 12px 0; font-size:15px; text-transform:uppercase; letter-spacing:0.05em; color:#334155; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #e2e8f0; text-align:left; }}
  th {{ background:#f1f5f9; font-size:11px; text-transform:uppercase; color:#475569; }}
  code {{ background:#f1f5f9; padding:2px 5px; border-radius:4px; font-size:12px; }}
  .preview-table {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; }}
</style>
</head>
<body>
  <h1>Exploratory Data Analysis Report</h1>
  <div class="sub">Source: <code>{html.escape(dataset_path.name)}</code> ({html.escape(dataset_path.parent.name)}/)</div>
  <div class="grid">
    <div class="card"><div class="lbl">Rows</div><div class="val">{n_rows:,}</div></div>
    <div class="card"><div class="lbl">Columns</div><div class="val">{n_cols:,}</div></div>
    <div class="card"><div class="lbl">Missing Cells</div><div class="val">{missing_cells:,} ({missing_cells / total_cells * 100:.1f}%)</div></div>
    <div class="card"><div class="lbl">Duplicate Rows</div><div class="val">{dup_rows:,}</div></div>
    <div class="card"><div class="lbl">Memory</div><div class="val">{mem_mb:.2f} MB</div></div>
  </div>
  <div class="panel">
    <h2>Column Summary</h2>
    <div style="overflow-x:auto">
      <table>
        <thead><tr><th>Column</th><th>Dtype</th><th>Missing</th><th>Unique</th><th>Distribution / Top Values</th></tr></thead>
        <tbody>{''.join(col_rows)}</tbody>
      </table>
    </div>
  </div>
  <div class="panel">
    <h2>Numeric Correlations</h2>
    {corr_html}
  </div>
  <div class="panel">
    <h2>Sample Preview (First 10 Rows)</h2>
    <div style="overflow-x:auto">{preview_html}</div>
  </div>
</body>
</html>"""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html_doc, encoding="utf-8")
    return report_path
