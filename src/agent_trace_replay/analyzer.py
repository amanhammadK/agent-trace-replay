"""Forensic trace analyzer: loop/retry detection, ping-pong cycles, cost hotspots, critical path."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

from agent_trace_replay.io import args_fingerprint, trace_digest
from agent_trace_replay.models import (
    AnalysisReport,
    CriticalPathNode,
    CriticalPathResult,
    EntityProfile,
    LoopFinding,
    Span,
    Trace,
)
from agent_trace_replay.pricing import PricingTable


@dataclass(frozen=True)
class AnalysisConfig:
    """Thresholds controlling anomaly detection sensitivity."""

    loop_threshold: int = 3
    max_cycle_period: int = 4
    retry_threshold: int = 3
    ping_pong_threshold: int = 3
    max_handoff_cycle: int = 3
    top_hotspots: int = 10


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_values[low]
    weight = rank - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _normalize_error(span: Span) -> str:
    if span.error and span.error.strip():
        return " ".join(span.error.strip().lower().split())
    return f"status:{span.status.strip().lower()}"


def _detect_error_retries(
    spans: list[Span],
    pricing: PricingTable,
    threshold: int,
) -> tuple[list[LoopFinding], set[int]]:
    """Detect consecutive repeated identical error retries per agent."""
    findings: list[LoopFinding] = []
    claimed_indices: set[int] = set()

    by_agent: dict[str, list[tuple[int, Span]]] = defaultdict(list)
    for idx, span in enumerate(spans):
        by_agent[span.agent_id].append((idx, span))

    for agent_entries in by_agent.values():
        m = len(agent_entries)
        i = 0
        while i < m:
            _, span = agent_entries[i]
            if not span.is_error:
                i += 1
                continue

            sig_key = (
                span.agent_id,
                span.tool_name,
                args_fingerprint(span.args),
                _normalize_error(span),
            )
            j = i + 1
            while j < m:
                _, nxt = agent_entries[j]
                if not nxt.is_error:
                    break
                nxt_key = (
                    nxt.agent_id,
                    nxt.tool_name,
                    args_fingerprint(nxt.args),
                    _normalize_error(nxt),
                )
                if nxt_key != sig_key:
                    break
                j += 1

            run_len = j - i
            if run_len >= threshold:
                run_entries = agent_entries[i:j]
                run_spans = [s for _, s in run_entries]
                wasted_spans = run_spans[1:]
                wasted_tokens = sum(s.total_tokens for s in wasted_spans)
                wasted_cost = sum(pricing.span_cost(s) for s in wasted_spans)
                wasted_latency = sum(s.latency_ms for s in wasted_spans)
                severity = (
                    "high" if run_len >= max(threshold + 1, 4) or wasted_cost >= 0.05 else "medium"
                )
                findings.append(
                    LoopFinding(
                        kind="error_retry",
                        severity=severity,
                        agents=(span.agent_id,),
                        tools=(span.tool_name,),
                        start_step=run_spans[0].step,
                        end_step=run_spans[-1].step,
                        repetitions=run_len,
                        span_ids=tuple(s.span_id for s in run_spans),
                        signature=f"{span.agent_id}:{span.tool_name}:{sig_key[2]}:{sig_key[3]}",
                        wasted_tokens=wasted_tokens,
                        wasted_cost_usd=wasted_cost,
                        wasted_latency_ms=wasted_latency,
                        description=(
                            f"Agent '{span.agent_id}' retried '{span.tool_name}' {run_len} "
                            f"consecutive times with identical args ({sig_key[2]}) and "
                            f"error '{sig_key[3]}'"
                        ),
                    )
                )
                claimed_indices.update(orig_idx for orig_idx, _ in run_entries)
            i = j

    return findings, claimed_indices


def _detect_tool_loops(
    spans: list[Span],
    pricing: PricingTable,
    threshold: int,
    max_period: int,
    claimed_error_indices: set[int],
) -> list[LoopFinding]:
    """Detect exact single-tool and periodic multi-step tool-call loops."""
    findings: list[LoopFinding] = []
    n = len(spans)
    keys = [(s.agent_id, s.tool_name, args_fingerprint(s.args)) for s in spans]

    i = 0
    while i < n:
        if i in claimed_error_indices:
            i += 1
            continue

        matched_period: int | None = None
        matched_reps = 0

        for period in range(1, max_period + 1):
            if i + period * threshold > n:
                break
            pattern = keys[i : i + period]
            # For period > 1, avoid matching a shorter repeating sub-pattern as a longer period.
            if period > 1 and len(set(pattern)) == 1:
                continue

            reps = 1
            while i + (reps + 1) * period <= n:
                chunk = keys[i + reps * period : i + (reps + 1) * period]
                if chunk != pattern:
                    break
                reps += 1

            if reps >= threshold:
                matched_period = period
                matched_reps = reps
                break

        if matched_period is not None:
            end_idx = i + matched_period * matched_reps
            if all(idx in claimed_error_indices for idx in range(i, end_idx)):
                i = end_idx
                continue

            run_spans = spans[i:end_idx]
            wasted_spans = run_spans[matched_period:]
            wasted_tokens = sum(s.total_tokens for s in wasted_spans)
            wasted_cost = sum(pricing.span_cost(s) for s in wasted_spans)
            wasted_latency = sum(s.latency_ms for s in wasted_spans)

            agents = tuple(dict.fromkeys(s.agent_id for s in run_spans))
            tools = tuple(dict.fromkeys(s.tool_name for s in run_spans))
            pattern_sig = "->".join(f"{a}:{t}:{fp}" for a, t, fp in keys[i : i + matched_period])
            severity = "high" if matched_reps >= threshold + 1 or wasted_cost >= 0.05 else "medium"
            cycle_label = (
                f"repeated '{tools[0]}'"
                if matched_period == 1
                else f"cycled through {matched_period}-step pattern ({' -> '.join(tools)})"
            )
            findings.append(
                LoopFinding(
                    kind="tool_loop",
                    severity=severity,
                    agents=agents,
                    tools=tools,
                    start_step=run_spans[0].step,
                    end_step=run_spans[-1].step,
                    repetitions=matched_reps,
                    span_ids=tuple(s.span_id for s in run_spans),
                    signature=pattern_sig,
                    wasted_tokens=wasted_tokens,
                    wasted_cost_usd=wasted_cost,
                    wasted_latency_ms=wasted_latency,
                    description=(
                        f"Detected tool loop ({matched_reps}x, period={matched_period}): "
                        f"{', '.join(agents)} {cycle_label} with identical arguments"
                    ),
                )
            )
            i = end_idx
        else:
            i += 1

    return findings


def _extract_agent_turns(spans: list[Span]) -> list[tuple[str, list[Span]]]:
    """Collapse consecutive spans by the same agent into agent turns, honoring explicit handoffs."""
    turns: list[tuple[str, list[Span]]] = []
    for span in spans:
        if not turns or turns[-1][0] != span.agent_id:
            turns.append((span.agent_id, [span]))
        else:
            turns[-1][1].append(span)

        target = span.resolved_target_agent()
        if target and target != span.agent_id:
            # Explicit handoff tool signals transfer to target even if target has no immediate span.
            turns.append((target, []))

    # Merge adjacent duplicate turns caused by an explicit handoff followed by target's own spans.
    merged: list[tuple[str, list[Span]]] = []
    for agent, turn_spans in turns:
        if merged and merged[-1][0] == agent:
            merged[-1][1].extend(turn_spans)
        else:
            merged.append((agent, list(turn_spans)))
    return merged


def _detect_handoff_ping_pong(
    spans: list[Span],
    pricing: PricingTable,
    threshold: int,
    max_cycle: int,
) -> list[LoopFinding]:
    """Detect A -> B -> A -> B ping-pong and k-agent delegation cycles."""
    turns = _extract_agent_turns(spans)
    agent_seq = [agent for agent, _ in turns]
    m = len(agent_seq)
    findings: list[LoopFinding] = []

    i = 0
    while i < m:
        found = False
        for period in range(2, max_cycle + 1):
            # Minimum nodes for a ping-pong:
            # period=2, threshold=3 -> A, B, A, B (4 nodes = 3 handoffs)
            # period=3, threshold=3 -> A, B, C, A, B, C (6 nodes = 2 full cycles)
            min_nodes = max(period * 2, threshold + 1) if period == 2 else period * 2
            if i + min_nodes > m:
                continue

            cycle_agents = agent_seq[i : i + period]
            if len(set(cycle_agents)) < period:
                continue

            j = i + period
            while j < m and agent_seq[j] == cycle_agents[(j - i) % period]:
                j += 1

            length = j - i
            if length >= min_nodes:
                handoff_count = length - 1
                involved_spans: list[Span] = []
                for _, turn_spans in turns[i:j]:
                    involved_spans.extend(turn_spans)

                if not involved_spans:
                    i = j
                    found = True
                    break

                # First full pass through the cycle is baseline work; everything after is wasted.
                first_pass_count = sum(len(turn_spans) for _, turn_spans in turns[i : i + period])
                wasted_spans = involved_spans[first_pass_count:]
                wasted_tokens = sum(s.total_tokens for s in wasted_spans)
                wasted_cost = sum(pricing.span_cost(s) for s in wasted_spans)
                wasted_latency = sum(s.latency_ms for s in wasted_spans)

                cycle_label = (
                    " <-> ".join(cycle_agents) if period == 2 else " -> ".join(cycle_agents)
                )
                tools = tuple(dict.fromkeys(s.tool_name for s in involved_spans))
                severity = "high" if handoff_count >= threshold + 1 else "medium"
                findings.append(
                    LoopFinding(
                        kind="handoff_ping_pong",
                        severity=severity,
                        agents=tuple(cycle_agents),
                        tools=tools,
                        start_step=involved_spans[0].step,
                        end_step=involved_spans[-1].step,
                        repetitions=handoff_count,
                        span_ids=tuple(s.span_id for s in involved_spans),
                        signature=f"handoff:{'->'.join(cycle_agents)}",
                        wasted_tokens=wasted_tokens,
                        wasted_cost_usd=wasted_cost,
                        wasted_latency_ms=wasted_latency,
                        description=(
                            f"Handoff ping-pong cycle ({handoff_count} transfers) between "
                            f"{cycle_label}"
                        ),
                    )
                )
                i = j
                found = True
                break
        if not found:
            i += 1

    return findings


def _build_profiles(
    grouped: dict[str, list[Span]],
    pricing: PricingTable,
    total_cost: float,
    total_tokens: int,
    total_latency: float,
) -> tuple[EntityProfile, ...]:
    profiles: list[EntityProfile] = []
    for name, items in grouped.items():
        calls = len(items)
        errors = sum(1 for s in items if s.is_error)
        tokens_in = sum(s.tokens_in for s in items)
        tokens_out = sum(s.tokens_out for s in items)
        ent_tokens = tokens_in + tokens_out
        ent_cost = sum(pricing.span_cost(s) for s in items)
        latencies = sorted(s.latency_ms for s in items)
        ent_latency = sum(latencies)
        profiles.append(
            EntityProfile(
                name=name,
                calls=calls,
                errors=errors,
                error_rate=(errors / calls) if calls else 0.0,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                total_tokens=ent_tokens,
                cost_usd=ent_cost,
                latency_ms=ent_latency,
                p50_latency_ms=_percentile(latencies, 50.0),
                p95_latency_ms=_percentile(latencies, 95.0),
                cost_share=(ent_cost / total_cost) if total_cost > 0 else 0.0,
                token_share=(ent_tokens / total_tokens) if total_tokens > 0 else 0.0,
                latency_share=(ent_latency / total_latency) if total_latency > 0 else 0.0,
            )
        )
    profiles.sort(key=lambda p: (-p.cost_usd, -p.total_tokens, -p.latency_ms, p.name))
    return tuple(profiles)


def _compute_critical_path(spans: list[Span]) -> CriticalPathResult:
    """Compute critical-path latency breakdown over parent-linked DAG or sequential order."""
    if not spans:
        return CriticalPathResult(
            mode="sequential",
            total_work_ms=0.0,
            critical_path_ms=0.0,
            parallelism_factor=1.0,
            path_nodes=(),
            bottleneck_span_id=None,
            bottleneck_agent=None,
            bottleneck_tool=None,
        )

    total_work_ms = sum(s.latency_ms for s in spans)
    by_id = {s.span_id: s for s in spans}
    warnings: list[str] = []

    has_valid_parent = any(
        s.parent_span_id is not None and s.parent_span_id in by_id and s.parent_span_id != s.span_id
        for s in spans
    )

    if not has_valid_parent:
        for s in spans:
            if s.parent_span_id is not None and s.parent_span_id not in by_id:
                warnings.append(
                    f"Span '{s.span_id}' references missing parent '{s.parent_span_id}'"
                )
        cumulative = 0.0
        nodes: list[CriticalPathNode] = []
        for s in spans:
            cumulative += s.latency_ms
            share = (s.latency_ms / total_work_ms) if total_work_ms > 0 else 0.0
            nodes.append(
                CriticalPathNode(
                    span_id=s.span_id,
                    agent_id=s.agent_id,
                    step=s.step,
                    tool_name=s.tool_name,
                    latency_ms=s.latency_ms,
                    cumulative_ms=cumulative,
                    share_of_critical_path=share,
                )
            )
        bottleneck = max(spans, key=lambda s: (s.latency_ms, -s.step))
        return CriticalPathResult(
            mode="sequential",
            total_work_ms=total_work_ms,
            critical_path_ms=total_work_ms,
            parallelism_factor=1.0,
            path_nodes=tuple(nodes),
            bottleneck_span_id=bottleneck.span_id,
            bottleneck_agent=bottleneck.agent_id,
            bottleneck_tool=bottleneck.tool_name,
            warnings=tuple(warnings),
        )

    # DAG mode: resolve parent chains with cycle protection.
    parent_map: dict[str, str | None] = {}
    for s in spans:
        pid = s.parent_span_id
        if pid is None:
            parent_map[s.span_id] = None
        elif pid == s.span_id:
            warnings.append(f"Span '{s.span_id}' references itself as parent; treating as root")
            parent_map[s.span_id] = None
        elif pid not in by_id:
            warnings.append(
                f"Span '{s.span_id}' references missing parent '{pid}'; treating as root"
            )
            parent_map[s.span_id] = None
        else:
            parent_map[s.span_id] = pid

    memo: dict[str, float] = {}
    visiting: set[str] = set()

    def path_cost(span_id: str) -> float:
        if span_id in memo:
            return memo[span_id]
        if span_id in visiting:
            warnings.append(f"Cycle detected in parent_span_id chain at '{span_id}'; breaking edge")
            parent_map[span_id] = None
            return by_id[span_id].latency_ms
        visiting.add(span_id)
        pid = parent_map[span_id]
        cost = by_id[span_id].latency_ms + (path_cost(pid) if pid is not None else 0.0)
        visiting.remove(span_id)
        memo[span_id] = cost
        return cost

    for s in spans:
        path_cost(s.span_id)

    end_span_id = max(spans, key=lambda s: (memo[s.span_id], s.step)).span_id
    critical_path_ms = memo[end_span_id]

    chain_ids: list[str] = []
    seen_chain: set[str] = set()
    curr: str | None = end_span_id
    while curr is not None and curr not in seen_chain:
        seen_chain.add(curr)
        chain_ids.append(curr)
        curr = parent_map.get(curr)
    chain_ids.reverse()

    path_nodes: list[CriticalPathNode] = []
    cumulative = 0.0
    for sid in chain_ids:
        s = by_id[sid]
        cumulative += s.latency_ms
        share = (s.latency_ms / critical_path_ms) if critical_path_ms > 0 else 0.0
        path_nodes.append(
            CriticalPathNode(
                span_id=s.span_id,
                agent_id=s.agent_id,
                step=s.step,
                tool_name=s.tool_name,
                latency_ms=s.latency_ms,
                cumulative_ms=cumulative,
                share_of_critical_path=share,
            )
        )

    bottleneck_node = max(path_nodes, key=lambda node: node.latency_ms)
    parallelism = (total_work_ms / critical_path_ms) if critical_path_ms > 0 else 1.0

    return CriticalPathResult(
        mode="dag",
        total_work_ms=total_work_ms,
        critical_path_ms=critical_path_ms,
        parallelism_factor=parallelism,
        path_nodes=tuple(path_nodes),
        bottleneck_span_id=bottleneck_node.span_id,
        bottleneck_agent=bottleneck_node.agent_id,
        bottleneck_tool=bottleneck_node.tool_name,
        warnings=tuple(warnings),
    )


def analyze_trace(
    trace: Trace,
    *,
    pricing: PricingTable | None = None,
    config: AnalysisConfig | None = None,
) -> AnalysisReport:
    """Run full forensic analysis on a parsed multi-agent trace."""
    pricing_table = pricing or PricingTable()
    cfg = config or AnalysisConfig()
    spans = trace.ordered_spans()

    total_tokens_in = sum(s.tokens_in for s in spans)
    total_tokens_out = sum(s.tokens_out for s in spans)
    total_tokens = total_tokens_in + total_tokens_out
    total_cost = sum(pricing_table.span_cost(s) for s in spans)
    total_latency = sum(s.latency_ms for s in spans)
    error_count = sum(1 for s in spans if s.is_error)

    error_findings, claimed_error_indices = _detect_error_retries(
        spans,
        pricing_table,
        threshold=cfg.retry_threshold,
    )
    loop_findings = _detect_tool_loops(
        spans,
        pricing_table,
        threshold=cfg.loop_threshold,
        max_period=cfg.max_cycle_period,
        claimed_error_indices=claimed_error_indices,
    )
    handoff_findings = _detect_handoff_ping_pong(
        spans,
        pricing_table,
        threshold=cfg.ping_pong_threshold,
        max_cycle=cfg.max_handoff_cycle,
    )

    all_findings = sorted(
        [*error_findings, *loop_findings, *handoff_findings],
        key=lambda f: (f.start_step, f.end_step, f.kind),
    )

    by_agent: dict[str, list[Span]] = defaultdict(list)
    by_tool: dict[str, list[Span]] = defaultdict(list)
    by_pair: dict[str, list[Span]] = defaultdict(list)
    for s in spans:
        by_agent[s.agent_id].append(s)
        by_tool[s.tool_name].append(s)
        by_pair[f"{s.agent_id}::{s.tool_name}"].append(s)

    agent_profiles = _build_profiles(
        by_agent, pricing_table, total_cost, total_tokens, total_latency
    )
    tool_profiles = _build_profiles(by_tool, pricing_table, total_cost, total_tokens, total_latency)
    hotspots = _build_profiles(by_pair, pricing_table, total_cost, total_tokens, total_latency)[
        : cfg.top_hotspots
    ]
    critical_path = _compute_critical_path(spans)

    combined_warnings = (*trace.warnings, *critical_path.warnings)

    return AnalysisReport(
        trace_id=trace.trace_id,
        trace_digest=trace_digest(trace),
        span_count=len(spans),
        agent_count=len(by_agent),
        tool_count=len(by_tool),
        error_count=error_count,
        total_tokens_in=total_tokens_in,
        total_tokens_out=total_tokens_out,
        total_cost_usd=total_cost,
        total_latency_ms=total_latency,
        findings=tuple(all_findings),
        agent_profiles=agent_profiles,
        tool_profiles=tool_profiles,
        hotspots=hotspots,
        critical_path=critical_path,
        warnings=combined_warnings,
    )
