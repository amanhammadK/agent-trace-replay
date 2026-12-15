"""Human-readable plain-text and deterministic JSON report formatters."""

from __future__ import annotations

import json
from typing import Any

from agent_trace_replay.models import (
    AnalysisReport,
    ComparisonReport,
    EntityProfile,
    ReplayReport,
)


def _format_table(headers: list[str], rows: list[list[str]], right_align: set[int]) -> list[str]:
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def render_row(values: list[str]) -> str:
        parts: list[str] = []
        for idx, val in enumerate(values):
            if idx in right_align:
                parts.append(val.rjust(widths[idx]))
            else:
                parts.append(val.ljust(widths[idx]))
        return "  ".join(parts)

    lines = [render_row(headers), "  ".join("-" * w for w in widths)]
    for row in rows:
        lines.append(render_row(row))
    return lines


def _format_profiles_table(
    title: str, profiles: tuple[EntityProfile, ...], limit: int
) -> list[str]:
    lines = [f"\n{title}"]
    if not profiles:
        lines.append("  (none)")
        return lines
    rows: list[list[str]] = []
    for p in profiles[:limit]:
        rows.append(
            [
                p.name,
                str(p.calls),
                str(p.errors),
                f"{p.total_tokens:,}",
                f"${p.cost_usd:.4f}",
                f"{p.cost_share * 100:.1f}%",
                f"{p.latency_ms:.1f}",
                f"{p.p95_latency_ms:.1f}",
            ]
        )
    table = _format_table(
        ["Name", "Calls", "Err", "Tokens", "Cost", "Cost%", "Lat(ms)", "P95(ms)"],
        rows,
        right_align={1, 2, 3, 4, 5, 6, 7},
    )
    lines.extend(f"  {line}" for line in table)
    return lines


def format_json(payload: dict[str, Any]) -> str:
    """Serialize any report dict to clean indented JSON."""
    return json.dumps(payload, indent=2, sort_keys=False)


def format_analysis_text(report: AnalysisReport, *, top: int = 8) -> str:
    """Render an AnalysisReport as a crisp terminal summary."""
    lines: list[str] = [
        f"Trace Analysis: {report.trace_id} (digest: {report.trace_digest})",
        "=" * 72,
        (
            f"Spans: {report.span_count} | Agents: {report.agent_count} | "
            f"Tools: {report.tool_count} | Errors: {report.error_count}"
        ),
        (
            f"Tokens: {report.total_tokens:,} (in={report.total_tokens_in:,}, "
            f"out={report.total_tokens_out:,}) | Cost: ${report.total_cost_usd:.4f} | "
            f"Work: {report.total_latency_ms:.1f} ms"
        ),
    ]

    cp = report.critical_path
    lines.append(
        f"Critical Path ({cp.mode}): {cp.critical_path_ms:.1f} ms "
        f"(parallelism={cp.parallelism_factor:.2f}x, "
        f"bottleneck={cp.bottleneck_agent}::{cp.bottleneck_tool} [{cp.bottleneck_span_id}])"
    )

    lines.append(f"\nForensic Findings ({len(report.findings)})")
    if not report.findings:
        lines.append("  No loops, identical error retries, or handoff ping-pong cycles detected.")
    else:
        for idx, finding in enumerate(report.findings, start=1):
            lines.append(
                f"  {idx}. [{finding.severity.upper()}] {finding.kind} "
                f"(steps {finding.start_step}-{finding.end_step}, reps={finding.repetitions})"
            )
            lines.append(f"     {finding.description}")
            lines.append(
                f"     Waste: {finding.wasted_tokens:,} tokens, "
                f"${finding.wasted_cost_usd:.4f}, {finding.wasted_latency_ms:.1f} ms"
            )

    lines.extend(_format_profiles_table("Agent Attribution", report.agent_profiles, limit=top))
    lines.extend(_format_profiles_table("Tool Attribution", report.tool_profiles, limit=top))
    lines.extend(
        _format_profiles_table("Top Cost/Token Hotspots (agent::tool)", report.hotspots, limit=top)
    )

    if cp.path_nodes:
        lines.append("\nCritical Path Breakdown")
        cp_rows = [
            [
                str(node.step),
                node.span_id,
                f"{node.agent_id}::{node.tool_name}",
                f"{node.latency_ms:.1f}",
                f"{node.cumulative_ms:.1f}",
                f"{node.share_of_critical_path * 100:.1f}%",
            ]
            for node in cp.path_nodes[:top]
        ]
        table = _format_table(
            ["Step", "Span", "Agent::Tool", "Lat(ms)", "Cum(ms)", "Share"],
            cp_rows,
            right_align={0, 3, 4, 5},
        )
        lines.extend(f"  {line}" for line in table)
        if len(cp.path_nodes) > top:
            lines.append(f"  ... ({len(cp.path_nodes) - top} more critical-path spans omitted)")

    if report.warnings:
        lines.append("\nWarnings")
        for warning in report.warnings:
            lines.append(f"  - {warning}")

    return "\n".join(lines)


def format_comparison_text(report: ComparisonReport, *, max_diffs: int = 25) -> str:
    """Render a ComparisonReport as a deterministic plain-text diff."""
    status = "REGRESSION DETECTED" if report.has_regressions else "PASS"
    lines: list[str] = [
        f"Trace Comparison: {report.baseline_digest} -> {report.candidate_digest} [{status}]",
        "=" * 72,
    ]

    metric_rows: list[list[str]] = []
    for m in report.metrics:
        if m.metric == "cost_usd":
            b_str = f"${m.baseline:.4f}"
            c_str = f"${m.candidate:.4f}"
            d_str = f"{m.delta:+.4f}"
        elif m.metric.endswith("_ms"):
            b_str = f"{m.baseline:.1f}"
            c_str = f"{m.candidate:.1f}"
            d_str = f"{m.delta:+.1f}"
        else:
            b_str = f"{int(m.baseline):,}"
            c_str = f"{int(m.candidate):,}"
            d_str = f"{int(m.delta):+,}"
        pct_str = "n/a" if m.pct_change is None else f"{m.pct_change:+.1f}%"
        metric_rows.append([m.metric, b_str, c_str, d_str, pct_str])

    lines.append("\nMetric Deltas")
    table = _format_table(
        ["Metric", "Baseline", "Candidate", "Delta", "Change"],
        metric_rows,
        right_align={1, 2, 3, 4},
    )
    lines.extend(f"  {line}" for line in table)

    if report.regressions:
        lines.append("\nRegressions")
        for reg in report.regressions:
            lines.append(f"  - {reg}")

    if report.new_findings:
        lines.append(f"\nNew Anomalies ({len(report.new_findings)})")
        for f in report.new_findings:
            lines.append(
                f"  + [{f.severity.upper()}] {f.kind} (steps {f.start_step}-{f.end_step}): "
                f"{f.description}"
            )

    if report.resolved_findings:
        lines.append(f"\nResolved Anomalies ({len(report.resolved_findings)})")
        for f in report.resolved_findings:
            lines.append(
                f"  - [{f.severity.upper()}] {f.kind} (steps {f.start_step}-{f.end_step}): "
                f"{f.description}"
            )

    lines.append(f"\nBehavioral Step Diff ({len(report.step_diffs)} changes)")
    if not report.step_diffs:
        lines.append("  Identical execution sequence.")
    else:
        prefix_map = {"added": "+", "removed": "-", "modified": "~", "status_changed": "!"}
        for diff in report.step_diffs[:max_diffs]:
            prefix = prefix_map.get(diff.change, "*")
            b_step = "-" if diff.baseline_step is None else str(diff.baseline_step)
            c_step = "-" if diff.candidate_step is None else str(diff.candidate_step)
            lines.append(
                f"  {prefix} [{diff.change}] step {b_step} -> {c_step} "
                f"{diff.agent_id}::{diff.tool_name} ({diff.detail})"
            )
        if len(report.step_diffs) > max_diffs:
            lines.append(f"  ... ({len(report.step_diffs) - max_diffs} more diffs omitted)")

    return "\n".join(lines)


def format_replay_text(report: ReplayReport) -> str:
    """Render a ReplayReport as plain text."""
    status = "PASS" if report.passed else "MISMATCH"
    lines = [
        f"Offline Replay ({report.mode}): {report.trace_id} [{status}]",
        "=" * 72,
        (
            f"Digest: {report.trace_digest} | Total: {report.total_spans} | "
            f"Replayed: {report.replayed_spans} | Matched: {report.matched_spans} | "
            f"Mismatches: {len(report.mismatches)}"
        ),
    ]
    if report.mismatches:
        lines.append("\nMismatches")
        for item in report.mismatches:
            lines.append(
                f"  - step {item.step} ({item.span_id}) {item.agent_id}::{item.tool_name}: "
                f"{item.reason}"
            )
            if item.expected is not None or item.actual is not None:
                lines.append(f"    expected={item.expected!r} actual={item.actual!r}")
    return "\n".join(lines)
