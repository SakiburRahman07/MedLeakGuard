# SPDX-License-Identifier: Apache-2.0
"""Self-contained HTML reporting."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, cast

import pandas as pd
import plotly.express as px
from jinja2 import BaseLoader, Environment, select_autoescape

REPORT_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{{ title }}</title>
<style>
:root { color-scheme: light; --ink:#172033; --muted:#5e6a7d; --line:#dce2ea;
  --panel:#f7f9fc; --accent:#176b87; --warn:#a14b00; }
* { box-sizing:border-box; }
body { margin:0; font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif; color:var(--ink); }
header { padding:2.5rem max(1.5rem,calc((100% - 1180px)/2)); background:#0f2438; color:white; }
main { max-width:1180px; margin:auto; padding:2rem 1.5rem 4rem; }
h1,h2,h3 { line-height:1.2; }
.meta,.notice { padding:1rem 1.2rem; border:1px solid var(--line); border-radius:8px; background:var(--panel); }
.notice { border-left:5px solid var(--warn); }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:1rem; margin:1.5rem 0; }
.card { border:1px solid var(--line); border-radius:8px; padding:1rem; }
.card strong { display:block; font-size:1.7rem; color:var(--accent); }
table { border-collapse:collapse; width:100%; display:block; overflow:auto; margin:1rem 0; }
th,td { border:1px solid var(--line); padding:.45rem .6rem; text-align:left; white-space:nowrap; }
th { background:var(--panel); }
code { overflow-wrap:anywhere; }
.muted { color:var(--muted); }
</style>
</head>
<body>
<header>
  <h1>{{ title }}</h1>
  <p>Graph-based leakage detection, provenance auditing, and safe splitting</p>
</header>
<main>
  <div class="notice"><strong>Research use only.</strong> MedLeakGuard is not a clinical device
  and this report is not a regulatory-compliance certificate. Similarity thresholds require
  calibration for the target modality.</div>
  <section>
    <h2>Executive summary</h2>
    <div class="cards">
      <div class="card"><strong>{{ summary.samples }}</strong>samples</div>
      <div class="card"><strong>{{ summary.findings }}</strong>findings</div>
      <div class="card"><strong>{{ summary.hard_findings }}</strong>hard findings</div>
      <div class="card"><strong>{{ summary.soft_findings }}</strong>soft findings</div>
      <div class="card"><strong>{{ split_diagnostics.moved_samples }}</strong>moved samples</div>
      <div class="card"><strong>{{ split_diagnostics.quarantined_samples }}</strong>quarantined</div>
    </div>
    <div class="meta">
      <div><b>Software:</b> MedLeakGuard {{ summary.version }}</div>
      <div><b>Configuration hash:</b> <code>{{ config_hash }}</code></div>
      <div><b>Seed:</b> {{ seed }}</div>
      <div><b>Command:</b> <code>{{ command }}</code></div>
      <div><b>Runtime:</b> {{ runtime_seconds }} seconds; peak RSS {{ peak_memory_mb }} MiB</div>
    </div>
  </section>
  <section><h2>Available and unavailable checks</h2>
    <p><b>Available:</b> {{ summary.available_checks|join(", ") }}</p>
    <p><b>Unavailable:</b> {{ summary.unavailable_checks|join(", ") or "None" }}</p>
  </section>
  <section><h2>Leakage metrics</h2>{{ charts.findings|safe }}{{ metrics_table|safe }}</section>
  <section><h2>Original versus safe splits</h2>{{ charts.splits|safe }}{{ split_table|safe }}</section>
  <section><h2>Findings</h2>
    <p class="muted">Identifiers and paths use the configured privacy policy. Thumbnails are disabled.</p>
    {{ findings_table|safe }}
  </section>
  <section><h2>Duplicate and entity components</h2>{{ clusters_table|safe }}</section>
  <section><h2>Entity fragmentation</h2>{{ entity_table|safe }}</section>
  <section><h2>Cross-dataset overlap</h2>{{ cross_dataset_table|safe }}</section>
  <section><h2>Provenance completeness</h2>{{ provenance_table|safe }}</section>
  <section><h2>Recommendations</h2>
    <ol>
      <li>Resolve or quarantine hard label-conflict components.</li>
      <li>Use the generated split manifest without separating hard components.</li>
      <li>Review soft and ambiguous pairs before treating them as duplicates.</li>
      <li>Complete source, version, license, and derivation fields before release.</li>
      <li>Recalibrate perceptual thresholds for the target modality and acquisition pipeline.</li>
    </ol>
  </section>
</main>
</body></html>"""


def _table(frame: pd.DataFrame, limit: int = 200) -> str:
    if frame.empty:
        return "<p class='muted'>No applicable records.</p>"
    display = frame.head(limit).copy()
    for column in display.columns:
        display[column] = display[column].map(
            lambda value: (
                json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
            )
        )
    result = cast(str, display.to_html(index=False, escape=True, border=0))
    if len(frame) > limit:
        result += f"<p class='muted'>Showing {limit} of {len(frame)} rows.</p>"
    return result


def generate_report(
    output_path: Path,
    figures_dir: Path,
    *,
    title: str,
    summary: dict[str, Any],
    metrics: dict[str, Any],
    findings: pd.DataFrame,
    clusters: pd.DataFrame,
    entities: pd.DataFrame,
    cross_dataset: pd.DataFrame,
    safe_splits: pd.DataFrame,
    split_diagnostics: dict[str, Any],
    config_hash: str,
    seed: int,
    command: str,
    runtime_seconds: float,
    peak_memory_mb: float,
) -> Path:
    """Write an offline, self-contained report and reusable figures."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    counts = (
        findings["finding_type"].value_counts().rename_axis("type").reset_index(name="count")
        if not findings.empty
        else pd.DataFrame({"type": ["none"], "count": [0]})
    )
    finding_figure = px.bar(
        counts, x="type", y="count", color="type", title="Findings by leakage type"
    )
    finding_figure.update_layout(showlegend=False)
    split_counts = (
        safe_splits.groupby(["safe_split", "moved"]).size().reset_index(name="count")
        if not safe_splits.empty
        else pd.DataFrame({"safe_split": ["none"], "moved": [False], "count": [0]})
    )
    split_figure = px.bar(
        split_counts,
        x="safe_split",
        y="count",
        color="moved",
        barmode="stack",
        title="Safe split sizes and movements",
    )
    (figures_dir / "finding_counts.html").write_text(
        finding_figure.to_html(full_html=True, include_plotlyjs="inline"), encoding="utf-8"
    )
    (figures_dir / "safe_split_distribution.html").write_text(
        split_figure.to_html(full_html=True, include_plotlyjs="inline"), encoding="utf-8"
    )
    findings_chart = finding_figure.to_html(
        full_html=False, include_plotlyjs="inline", config={"displayModeBar": False}
    )
    splits_chart = split_figure.to_html(
        full_html=False, include_plotlyjs=False, config={"displayModeBar": False}
    )
    metric_rows = [
        {"metric": key, "value": json.dumps(value, sort_keys=True)}
        for key, value in metrics.items()
        if key != "provenance_completeness"
    ]
    provenance = metrics.get("provenance_completeness", {})
    provenance_rows = [{"scope": "global", "completeness": provenance.get("global", 0.0)}]
    provenance_rows.extend(
        {"scope": f"dataset:{dataset}", "completeness": value}
        for dataset, value in provenance.get("per_dataset", {}).items()
    )
    environment = Environment(
        loader=BaseLoader(), autoescape=select_autoescape(default_for_string=True)
    )
    rendered = environment.from_string(REPORT_TEMPLATE).render(
        title=title,
        summary=summary,
        split_diagnostics=split_diagnostics,
        config_hash=config_hash,
        seed=seed,
        command=command,
        runtime_seconds=round(runtime_seconds, 3),
        peak_memory_mb=round(peak_memory_mb, 2),
        charts={"findings": findings_chart, "splits": splits_chart},
        metrics_table=_table(pd.DataFrame(metric_rows)),
        split_table=_table(safe_splits),
        findings_table=_table(findings),
        clusters_table=_table(clusters),
        entity_table=_table(entities),
        cross_dataset_table=_table(cross_dataset),
        provenance_table=_table(pd.DataFrame(provenance_rows)),
    )
    output_path.write_text(rendered, encoding="utf-8")
    if "<script" not in rendered or html.escape(title) not in rendered:
        raise RuntimeError("generated report failed self-contained HTML validation")
    return output_path
