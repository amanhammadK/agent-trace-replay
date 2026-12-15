"""Core data models for multi-agent trace recording, analysis, diffing, and replay."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HANDOFF_TOOL_NAMES = frozenset(
    {
        "handoff",
        "delegate",
        "transfer",
        "transfer_to_agent",
        "route_to_agent",
        "assign_agent",
        "escalate",
    }
)

HANDOFF_ARG_KEYS = ("target_agent", "to_agent", "delegate_to", "next_agent", "recipient")


@dataclass(frozen=True)
class Span:
    """Single recorded execution span inside a multi-agent run."""

    agent_id: str
    step: int
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: float = 0.0
    status: str = "ok"
    span_id: str = ""
    parent_span_id: str | None = None
    trace_id: str = "default"
    error: str | None = None
    target_agent: str | None = None
    model: str | None = None
    cost_usd: float | None = None
    timestamp_ms: float | None = None
    output: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    @property
    def is_error(self) -> bool:
        return self.status.lower() not in {"ok", "success", "succeeded", "completed"}

    def resolved_target_agent(self) -> str | None:
        """Infer handoff destination from explicit target_agent or tool arguments."""
        if self.target_agent:
            return self.target_agent
        tool_lower = self.tool_name.lower()
        if tool_lower in HANDOFF_TOOL_NAMES or "handoff" in tool_lower or "delegate" in tool_lower:
            for key in HANDOFF_ARG_KEYS:
                val = self.args.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize span to a deterministic JSON-compatible dictionary."""
        payload: dict[str, Any] = {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "agent_id": self.agent_id,
            "step": self.step,
            "tool_name": self.tool_name,
            "args": self.args,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_ms": self.latency_ms,
            "status": self.status,
        }
        if self.parent_span_id is not None:
            payload["parent_span_id"] = self.parent_span_id
        if self.error is not None:
            payload["error"] = self.error
        if self.target_agent is not None:
            payload["target_agent"] = self.target_agent
        if self.model is not None:
            payload["model"] = self.model
        if self.cost_usd is not None:
            payload["cost_usd"] = self.cost_usd
        if self.timestamp_ms is not None:
            payload["timestamp_ms"] = self.timestamp_ms
        if self.output is not None:
            payload["output"] = self.output
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload


@dataclass(frozen=True)
class Trace:
    """Ordered collection of spans from one execution trace."""

    spans: tuple[Span, ...]
    source: str | None = None
    warnings: tuple[str, ...] = ()

    @property
    def trace_id(self) -> str:
        if not self.spans:
            return "empty"
        return self.spans[0].trace_id

    def ordered_spans(self) -> list[Span]:
        """Return spans in deterministic execution order."""
        indexed = list(enumerate(self.spans))
        indexed.sort(
            key=lambda item: (
                item[1].step,
                item[1].timestamp_ms if item[1].timestamp_ms is not None else float(item[0]),
                item[0],
            )
        )
        return [span for _, span in indexed]


@dataclass(frozen=True)
class PricingRate:
    """USD token pricing per 1,000,000 tokens."""

    input_per_1m: float
    output_per_1m: float

    def compute_cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input_per_1m + tokens_out * self.output_per_1m) / 1_000_000.0


@dataclass(frozen=True)
class LoopFinding:
    """Detected execution anomaly (tool loop, identical error retry, or handoff ping-pong)."""

    kind: str  # "tool_loop" | "error_retry" | "handoff_ping_pong"
    severity: str  # "high" | "medium" | "low"
    agents: tuple[str, ...]
    tools: tuple[str, ...]
    start_step: int
    end_step: int
    repetitions: int
    span_ids: tuple[str, ...]
    signature: str
    wasted_tokens: int
    wasted_cost_usd: float
    wasted_latency_ms: float
    description: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "severity": self.severity,
            "agents": list(self.agents),
            "tools": list(self.tools),
            "start_step": self.start_step,
            "end_step": self.end_step,
            "repetitions": self.repetitions,
            "span_ids": list(self.span_ids),
            "signature": self.signature,
            "wasted_tokens": self.wasted_tokens,
            "wasted_cost_usd": round(self.wasted_cost_usd, 6),
            "wasted_latency_ms": round(self.wasted_latency_ms, 3),
            "description": self.description,
        }


@dataclass(frozen=True)
class EntityProfile:
    """Aggregated token, cost, error, and latency attribution for an agent, tool, or pair."""

    name: str
    calls: int
    errors: int
    error_rate: float
    tokens_in: int
    tokens_out: int
    total_tokens: int
    cost_usd: float
    latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    cost_share: float
    token_share: float
    latency_share: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "calls": self.calls,
            "errors": self.errors,
            "error_rate": round(self.error_rate, 4),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "total_tokens": self.total_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": round(self.latency_ms, 3),
            "p50_latency_ms": round(self.p50_latency_ms, 3),
            "p95_latency_ms": round(self.p95_latency_ms, 3),
            "cost_share": round(self.cost_share, 4),
            "token_share": round(self.token_share, 4),
            "latency_share": round(self.latency_share, 4),
        }


@dataclass(frozen=True)
class CriticalPathNode:
    """One span lying on the trace's critical latency path."""

    span_id: str
    agent_id: str
    step: int
    tool_name: str
    latency_ms: float
    cumulative_ms: float
    share_of_critical_path: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "agent_id": self.agent_id,
            "step": self.step,
            "tool_name": self.tool_name,
            "latency_ms": round(self.latency_ms, 3),
            "cumulative_ms": round(self.cumulative_ms, 3),
            "share_of_critical_path": round(self.share_of_critical_path, 4),
        }


@dataclass(frozen=True)
class CriticalPathResult:
    """Critical-path latency breakdown across sequential or parent-linked DAG spans."""

    mode: str  # "dag" | "sequential"
    total_work_ms: float
    critical_path_ms: float
    parallelism_factor: float
    path_nodes: tuple[CriticalPathNode, ...]
    bottleneck_span_id: str | None
    bottleneck_agent: str | None
    bottleneck_tool: str | None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "total_work_ms": round(self.total_work_ms, 3),
            "critical_path_ms": round(self.critical_path_ms, 3),
            "parallelism_factor": round(self.parallelism_factor, 3),
            "bottleneck_span_id": self.bottleneck_span_id,
            "bottleneck_agent": self.bottleneck_agent,
            "bottleneck_tool": self.bottleneck_tool,
            "path_nodes": [node.to_dict() for node in self.path_nodes],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class AnalysisReport:
    """Full forensic analysis report for a single trace."""

    trace_id: str
    trace_digest: str
    span_count: int
    agent_count: int
    tool_count: int
    error_count: int
    total_tokens_in: int
    total_tokens_out: int
    total_cost_usd: float
    total_latency_ms: float
    findings: tuple[LoopFinding, ...]
    agent_profiles: tuple[EntityProfile, ...]
    tool_profiles: tuple[EntityProfile, ...]
    hotspots: tuple[EntityProfile, ...]
    critical_path: CriticalPathResult
    warnings: tuple[str, ...] = ()

    @property
    def total_tokens(self) -> int:
        return self.total_tokens_in + self.total_tokens_out

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "trace_digest": self.trace_digest,
            "summary": {
                "span_count": self.span_count,
                "agent_count": self.agent_count,
                "tool_count": self.tool_count,
                "error_count": self.error_count,
                "total_tokens_in": self.total_tokens_in,
                "total_tokens_out": self.total_tokens_out,
                "total_tokens": self.total_tokens,
                "total_cost_usd": round(self.total_cost_usd, 6),
                "total_latency_ms": round(self.total_latency_ms, 3),
                "finding_count": len(self.findings),
            },
            "findings": [finding.to_dict() for finding in self.findings],
            "agent_profiles": [profile.to_dict() for profile in self.agent_profiles],
            "tool_profiles": [profile.to_dict() for profile in self.tool_profiles],
            "hotspots": [hotspot.to_dict() for hotspot in self.hotspots],
            "critical_path": self.critical_path.to_dict(),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class MetricDelta:
    """Numeric delta between baseline and candidate trace metrics."""

    metric: str
    baseline: float
    candidate: float
    delta: float
    pct_change: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline": round(self.baseline, 6),
            "candidate": round(self.candidate, 6),
            "delta": round(self.delta, 6),
            "pct_change": round(self.pct_change, 2) if self.pct_change is not None else None,
        }


@dataclass(frozen=True)
class StepDiff:
    """Single behavioral alignment difference between baseline and candidate spans."""

    change: str  # "added" | "removed" | "modified" | "status_changed"
    baseline_step: int | None
    candidate_step: int | None
    baseline_span_id: str | None
    candidate_span_id: str | None
    agent_id: str
    tool_name: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "change": self.change,
            "baseline_step": self.baseline_step,
            "candidate_step": self.candidate_step,
            "baseline_span_id": self.baseline_span_id,
            "candidate_span_id": self.candidate_span_id,
            "agent_id": self.agent_id,
            "tool_name": self.tool_name,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ComparisonReport:
    """Deterministic regression diff between a baseline and candidate trace."""

    baseline_digest: str
    candidate_digest: str
    metrics: tuple[MetricDelta, ...]
    step_diffs: tuple[StepDiff, ...]
    new_findings: tuple[LoopFinding, ...]
    resolved_findings: tuple[LoopFinding, ...]
    agent_cost_deltas: tuple[MetricDelta, ...]
    regressions: tuple[str, ...]

    @property
    def has_regressions(self) -> bool:
        return len(self.regressions) > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_digest": self.baseline_digest,
            "candidate_digest": self.candidate_digest,
            "has_regressions": self.has_regressions,
            "regressions": list(self.regressions),
            "metrics": [m.to_dict() for m in self.metrics],
            "new_findings": [f.to_dict() for f in self.new_findings],
            "resolved_findings": [f.to_dict() for f in self.resolved_findings],
            "agent_cost_deltas": [m.to_dict() for m in self.agent_cost_deltas],
            "step_diffs": [d.to_dict() for d in self.step_diffs],
        }


@dataclass(frozen=True)
class ReplayMismatch:
    """Single divergence detected during deterministic offline replay."""

    step: int
    span_id: str
    agent_id: str
    tool_name: str
    reason: str
    expected: Any = None
    actual: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "span_id": self.span_id,
            "agent_id": self.agent_id,
            "tool_name": self.tool_name,
            "reason": self.reason,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass(frozen=True)
class ReplayReport:
    """Outcome of running the deterministic offline replay harness on a trace."""

    trace_id: str
    trace_digest: str
    mode: str
    total_spans: int
    replayed_spans: int
    matched_spans: int
    mismatches: tuple[ReplayMismatch, ...]

    @property
    def passed(self) -> bool:
        return len(self.mismatches) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "trace_digest": self.trace_digest,
            "mode": self.mode,
            "passed": self.passed,
            "total_spans": self.total_spans,
            "replayed_spans": self.replayed_spans,
            "matched_spans": self.matched_spans,
            "mismatch_count": len(self.mismatches),
            "mismatches": [m.to_dict() for m in self.mismatches],
        }
