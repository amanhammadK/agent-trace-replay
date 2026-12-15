"""Deterministic offline trace comparison and regression detection."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

from agent_trace_replay.analyzer import AnalysisConfig, analyze_trace
from agent_trace_replay.io import args_fingerprint
from agent_trace_replay.models import (
    ComparisonReport,
    LoopFinding,
    MetricDelta,
    Span,
    StepDiff,
    Trace,
)
from agent_trace_replay.pricing import PricingTable


@dataclass(frozen=True)
class CompareThresholds:
    """Configurable regression gates for comparing candidate against baseline traces."""

    max_cost_increase_pct: float | None = None
    max_latency_increase_pct: float | None = None
    max_token_increase_pct: float | None = None
    fail_on_new_anomalies: bool = True
    fail_on_status_regression: bool = True
    strict_args: bool = True


def _metric_delta(name: str, baseline: float, candidate: float) -> MetricDelta:
    delta = candidate - baseline
    pct = (0.0 if candidate == 0 else None) if baseline == 0 else (delta / baseline) * 100.0
    return MetricDelta(
        metric=name,
        baseline=baseline,
        candidate=candidate,
        delta=delta,
        pct_change=pct,
    )


def _span_key(span: Span, strict_args: bool) -> tuple[str, ...]:
    if strict_args:
        return (span.agent_id, span.tool_name, args_fingerprint(span.args))
    return (span.agent_id, span.tool_name)


def _finding_identity(finding: LoopFinding) -> tuple[str, tuple[str, ...], tuple[str, ...], str]:
    return (finding.kind, finding.agents, finding.tools, finding.signature)


def _diff_sequences(
    baseline_spans: list[Span],
    candidate_spans: list[Span],
    *,
    strict_args: bool,
) -> list[StepDiff]:
    base_keys = [_span_key(s, strict_args) for s in baseline_spans]
    cand_keys = [_span_key(s, strict_args) for s in candidate_spans]
    matcher = SequenceMatcher(a=base_keys, b=cand_keys, autojunk=False)
    diffs: list[StepDiff] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for b_span, c_span in zip(baseline_spans[i1:i2], candidate_spans[j1:j2], strict=True):
                if b_span.status != c_span.status:
                    diffs.append(
                        StepDiff(
                            change="status_changed",
                            baseline_step=b_span.step,
                            candidate_step=c_span.step,
                            baseline_span_id=b_span.span_id,
                            candidate_span_id=c_span.span_id,
                            agent_id=c_span.agent_id,
                            tool_name=c_span.tool_name,
                            detail=f"status {b_span.status} -> {c_span.status}",
                        )
                    )
                elif not strict_args and args_fingerprint(b_span.args) != args_fingerprint(
                    c_span.args
                ):
                    diffs.append(
                        StepDiff(
                            change="modified",
                            baseline_step=b_span.step,
                            candidate_step=c_span.step,
                            baseline_span_id=b_span.span_id,
                            candidate_span_id=c_span.span_id,
                            agent_id=c_span.agent_id,
                            tool_name=c_span.tool_name,
                            detail=(
                                f"args digest {args_fingerprint(b_span.args)} -> "
                                f"{args_fingerprint(c_span.args)}"
                            ),
                        )
                    )
        elif tag == "delete":
            for b_span in baseline_spans[i1:i2]:
                diffs.append(
                    StepDiff(
                        change="removed",
                        baseline_step=b_span.step,
                        candidate_step=None,
                        baseline_span_id=b_span.span_id,
                        candidate_span_id=None,
                        agent_id=b_span.agent_id,
                        tool_name=b_span.tool_name,
                        detail=(
                            f"removed call (args={args_fingerprint(b_span.args)}, "
                            f"status={b_span.status})"
                        ),
                    )
                )
        elif tag == "insert":
            for c_span in candidate_spans[j1:j2]:
                diffs.append(
                    StepDiff(
                        change="added",
                        baseline_step=None,
                        candidate_step=c_span.step,
                        baseline_span_id=None,
                        candidate_span_id=c_span.span_id,
                        agent_id=c_span.agent_id,
                        tool_name=c_span.tool_name,
                        detail=(
                            f"added call (args={args_fingerprint(c_span.args)}, "
                            f"status={c_span.status})"
                        ),
                    )
                )
        elif tag == "replace":
            b_slice = baseline_spans[i1:i2]
            c_slice = candidate_spans[j1:j2]
            paired = min(len(b_slice), len(c_slice))
            for idx in range(paired):
                b_span = b_slice[idx]
                c_span = c_slice[idx]
                if b_span.agent_id == c_span.agent_id and b_span.tool_name == c_span.tool_name:
                    parts: list[str] = []
                    b_fp = args_fingerprint(b_span.args)
                    c_fp = args_fingerprint(c_span.args)
                    if b_fp != c_fp:
                        parts.append(f"args {b_fp} -> {c_fp}")
                    if b_span.status != c_span.status:
                        parts.append(f"status {b_span.status} -> {c_span.status}")
                    diffs.append(
                        StepDiff(
                            change="modified",
                            baseline_step=b_span.step,
                            candidate_step=c_span.step,
                            baseline_span_id=b_span.span_id,
                            candidate_span_id=c_span.span_id,
                            agent_id=c_span.agent_id,
                            tool_name=c_span.tool_name,
                            detail="; ".join(parts) if parts else "span payload changed",
                        )
                    )
                else:
                    diffs.append(
                        StepDiff(
                            change="removed",
                            baseline_step=b_span.step,
                            candidate_step=None,
                            baseline_span_id=b_span.span_id,
                            candidate_span_id=None,
                            agent_id=b_span.agent_id,
                            tool_name=b_span.tool_name,
                            detail=f"replaced by {c_span.agent_id}::{c_span.tool_name}",
                        )
                    )
                    diffs.append(
                        StepDiff(
                            change="added",
                            baseline_step=None,
                            candidate_step=c_span.step,
                            baseline_span_id=None,
                            candidate_span_id=c_span.span_id,
                            agent_id=c_span.agent_id,
                            tool_name=c_span.tool_name,
                            detail=f"replaces {b_span.agent_id}::{b_span.tool_name}",
                        )
                    )
            for b_span in b_slice[paired:]:
                diffs.append(
                    StepDiff(
                        change="removed",
                        baseline_step=b_span.step,
                        candidate_step=None,
                        baseline_span_id=b_span.span_id,
                        candidate_span_id=None,
                        agent_id=b_span.agent_id,
                        tool_name=b_span.tool_name,
                        detail=f"removed call (args={args_fingerprint(b_span.args)})",
                    )
                )
            for c_span in c_slice[paired:]:
                diffs.append(
                    StepDiff(
                        change="added",
                        baseline_step=None,
                        candidate_step=c_span.step,
                        baseline_span_id=None,
                        candidate_span_id=c_span.span_id,
                        agent_id=c_span.agent_id,
                        tool_name=c_span.tool_name,
                        detail=f"added call (args={args_fingerprint(c_span.args)})",
                    )
                )

    return diffs


def compare_traces(
    baseline: Trace,
    candidate: Trace,
    *,
    pricing: PricingTable | None = None,
    analysis_config: AnalysisConfig | None = None,
    thresholds: CompareThresholds | None = None,
) -> ComparisonReport:
    """Compare a candidate trace against a baseline trace to catch behavioral regressions."""
    pricing_table = pricing or PricingTable()
    cfg = analysis_config or AnalysisConfig()
    rules = thresholds or CompareThresholds()

    base_report = analyze_trace(baseline, pricing=pricing_table, config=cfg)
    cand_report = analyze_trace(candidate, pricing=pricing_table, config=cfg)

    metrics = (
        _metric_delta("span_count", base_report.span_count, cand_report.span_count),
        _metric_delta("error_count", base_report.error_count, cand_report.error_count),
        _metric_delta("tokens_in", base_report.total_tokens_in, cand_report.total_tokens_in),
        _metric_delta("tokens_out", base_report.total_tokens_out, cand_report.total_tokens_out),
        _metric_delta("total_tokens", base_report.total_tokens, cand_report.total_tokens),
        _metric_delta("cost_usd", base_report.total_cost_usd, cand_report.total_cost_usd),
        _metric_delta(
            "total_latency_ms", base_report.total_latency_ms, cand_report.total_latency_ms
        ),
        _metric_delta(
            "critical_path_ms",
            base_report.critical_path.critical_path_ms,
            cand_report.critical_path.critical_path_ms,
        ),
        _metric_delta("finding_count", len(base_report.findings), len(cand_report.findings)),
    )

    base_agent_costs = {p.name: p.cost_usd for p in base_report.agent_profiles}
    cand_agent_costs = {p.name: p.cost_usd for p in cand_report.agent_profiles}
    all_agents = sorted(set(base_agent_costs) | set(cand_agent_costs))
    agent_cost_deltas = tuple(
        _metric_delta(agent, base_agent_costs.get(agent, 0.0), cand_agent_costs.get(agent, 0.0))
        for agent in all_agents
    )

    base_finding_ids = {_finding_identity(f) for f in base_report.findings}
    cand_finding_ids = {_finding_identity(f) for f in cand_report.findings}
    new_findings = tuple(
        f for f in cand_report.findings if _finding_identity(f) not in base_finding_ids
    )
    resolved_findings = tuple(
        f for f in base_report.findings if _finding_identity(f) not in cand_finding_ids
    )

    step_diffs = tuple(
        _diff_sequences(
            baseline.ordered_spans(),
            candidate.ordered_spans(),
            strict_args=rules.strict_args,
        )
    )

    regressions: list[str] = []
    if rules.fail_on_new_anomalies and new_findings:
        regressions.append(
            f"{len(new_findings)} new forensic anomaly finding(s) introduced in candidate"
        )

    if rules.fail_on_status_regression and cand_report.error_count > base_report.error_count:
        regressions.append(
            f"Error count increased from {base_report.error_count} to {cand_report.error_count}"
        )

    metric_map = {m.metric: m for m in metrics}
    if rules.max_cost_increase_pct is not None:
        cost_m = metric_map["cost_usd"]
        if cost_m.pct_change is not None and cost_m.pct_change > rules.max_cost_increase_pct:
            regressions.append(
                f"Cost increased by {cost_m.pct_change:.2f}% "
                f"(limit: {rules.max_cost_increase_pct:.2f}%)"
            )
        elif cost_m.pct_change is None and cost_m.candidate > 0:
            regressions.append("Cost increased from $0.00 to non-zero")

    if rules.max_latency_increase_pct is not None:
        lat_m = metric_map["critical_path_ms"]
        if lat_m.pct_change is not None and lat_m.pct_change > rules.max_latency_increase_pct:
            regressions.append(
                f"Critical-path latency increased by {lat_m.pct_change:.2f}% "
                f"(limit: {rules.max_latency_increase_pct:.2f}%)"
            )

    if rules.max_token_increase_pct is not None:
        tok_m = metric_map["total_tokens"]
        if tok_m.pct_change is not None and tok_m.pct_change > rules.max_token_increase_pct:
            regressions.append(
                f"Total tokens increased by {tok_m.pct_change:.2f}% "
                f"(limit: {rules.max_token_increase_pct:.2f}%)"
            )

    return ComparisonReport(
        baseline_digest=base_report.trace_digest,
        candidate_digest=cand_report.trace_digest,
        metrics=metrics,
        step_diffs=step_diffs,
        new_findings=new_findings,
        resolved_findings=resolved_findings,
        agent_cost_deltas=agent_cost_deltas,
        regressions=tuple(regressions),
    )
