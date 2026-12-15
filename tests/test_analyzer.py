"""Tests for forensic analysis: tool loops, error retries, ping-pong, cost, critical path."""

from __future__ import annotations

import pytest

from agent_trace_replay import AnalysisConfig, Span, Trace, analyze_trace


def test_detects_single_tool_infinite_loop() -> None:
    spans = tuple(
        Span(
            span_id=f"s{i}",
            agent_id="researcher",
            step=i,
            tool_name="web_search",
            args={"q": "quarterly revenue", "limit": 5},
            tokens_in=1000,
            tokens_out=200,
            latency_ms=300.0,
            status="ok",
            model="gpt-4o",
        )
        for i in range(1, 5)
    )
    report = analyze_trace(Trace(spans=spans))

    loop_findings = [f for f in report.findings if f.kind == "tool_loop"]
    assert len(loop_findings) == 1
    finding = loop_findings[0]
    assert finding.repetitions == 4
    assert finding.start_step == 1
    assert finding.end_step == 4
    assert finding.wasted_tokens == 3 * 1200
    assert finding.wasted_latency_ms == pytest.approx(900.0)
    assert finding.severity == "high"


def test_detects_periodic_two_step_tool_loop() -> None:
    spans = []
    for cycle in range(3):
        base = cycle * 2
        spans.append(
            Span(
                span_id=f"s{base + 1}",
                agent_id="coder",
                step=base + 1,
                tool_name="read_file",
                args={"path": "app.py"},
                tokens_in=400,
                tokens_out=100,
                latency_ms=50.0,
            )
        )
        spans.append(
            Span(
                span_id=f"s{base + 2}",
                agent_id="coder",
                step=base + 2,
                tool_name="run_tests",
                args={"target": "tests/"},
                tokens_in=600,
                tokens_out=150,
                latency_ms=200.0,
            )
        )

    report = analyze_trace(Trace(spans=tuple(spans)))
    loop_findings = [f for f in report.findings if f.kind == "tool_loop"]
    assert len(loop_findings) == 1
    finding = loop_findings[0]
    assert finding.repetitions == 3
    assert finding.tools == ("read_file", "run_tests")
    # First cycle (2 spans) is baseline; 2 repeated cycles (4 spans) are wasted.
    assert finding.wasted_tokens == 2 * (500 + 750)


def test_detects_repeated_identical_error_retries() -> None:
    spans = (
        Span(
            span_id="s1",
            agent_id="ops",
            step=1,
            tool_name="deploy_api",
            args={"env": "staging"},
            tokens_in=500,
            tokens_out=100,
            latency_ms=400.0,
            status="error",
            error="HTTP 429 Rate Limit Exceeded",
        ),
        Span(
            span_id="s2",
            agent_id="ops",
            step=2,
            tool_name="deploy_api",
            args={"env": "staging"},
            tokens_in=500,
            tokens_out=100,
            latency_ms=410.0,
            status="error",
            error="  http 429   rate limit exceeded ",
        ),
        Span(
            span_id="s3",
            agent_id="ops",
            step=3,
            tool_name="deploy_api",
            args={"env": "staging"},
            tokens_in=500,
            tokens_out=100,
            latency_ms=420.0,
            status="error",
            error="HTTP 429 Rate Limit Exceeded",
        ),
    )

    report = analyze_trace(Trace(spans=spans))
    assert len(report.findings) == 1
    finding = report.findings[0]
    assert finding.kind == "error_retry"
    assert finding.repetitions == 3
    assert finding.wasted_tokens == 1200
    assert finding.wasted_latency_ms == pytest.approx(830.0)


def test_detects_handoff_ping_pong_cycle() -> None:
    spans = (
        Span(
            span_id="s1",
            agent_id="planner",
            step=1,
            tool_name="handoff",
            args={"target_agent": "reviewer", "reason": "check plan"},
            tokens_in=300,
            tokens_out=100,
            latency_ms=100.0,
        ),
        Span(
            span_id="s2",
            agent_id="reviewer",
            step=2,
            tool_name="handoff",
            args={"target_agent": "planner", "reason": "needs detail"},
            tokens_in=350,
            tokens_out=120,
            latency_ms=120.0,
        ),
        Span(
            span_id="s3",
            agent_id="planner",
            step=3,
            tool_name="handoff",
            args={"target_agent": "reviewer", "reason": "added detail"},
            tokens_in=400,
            tokens_out=110,
            latency_ms=110.0,
        ),
        Span(
            span_id="s4",
            agent_id="reviewer",
            step=4,
            tool_name="handoff",
            args={"target_agent": "planner", "reason": "still unclear"},
            tokens_in=420,
            tokens_out=130,
            latency_ms=130.0,
        ),
    )
    report = analyze_trace(Trace(spans=spans))
    ping_pong = [f for f in report.findings if f.kind == "handoff_ping_pong"]
    assert len(ping_pong) == 1
    assert ping_pong[0].agents == ("planner", "reviewer")
    assert ping_pong[0].repetitions >= 3
    assert ping_pong[0].wasted_tokens > 0


def test_cost_attribution_and_hotspots() -> None:
    spans = (
        Span(
            span_id="s1",
            agent_id="analyst",
            step=1,
            tool_name="summarize",
            tokens_in=100_000,
            tokens_out=20_000,
            latency_ms=1500.0,
            model="claude-3-5-sonnet",
        ),
        Span(
            span_id="s2",
            agent_id="router",
            step=2,
            tool_name="classify",
            tokens_in=2_000,
            tokens_out=100,
            latency_ms=80.0,
            model="gpt-4o-mini",
        ),
        Span(
            span_id="s3",
            agent_id="analyst",
            step=3,
            tool_name="summarize",
            tokens_in=50_000,
            tokens_out=10_000,
            latency_ms=900.0,
            model="claude-3-5-sonnet",
        ),
    )
    report = analyze_trace(Trace(spans=spans), config=AnalysisConfig(top_hotspots=5))

    assert report.agent_profiles[0].name == "analyst"
    assert report.agent_profiles[0].calls == 2
    assert report.agent_profiles[0].cost_share > 0.99
    assert report.hotspots[0].name == "analyst::summarize"
    assert report.hotspots[0].p50_latency_ms == pytest.approx(1200.0)


def test_critical_path_dag_parallel_branches_and_cycle_guard() -> None:
    # Root (100ms) fans out to fast branch (200ms) and slow branch (500ms -> 300ms = 800ms).
    # Total work = 1100ms; critical path = 100 + 500 + 300 = 900ms.
    spans = (
        Span(span_id="root", agent_id="orch", step=1, tool_name="plan", latency_ms=100.0),
        Span(
            span_id="fast",
            parent_span_id="root",
            agent_id="worker_a",
            step=2,
            tool_name="fetch_cache",
            latency_ms=200.0,
        ),
        Span(
            span_id="slow_1",
            parent_span_id="root",
            agent_id="worker_b",
            step=2,
            tool_name="vector_query",
            latency_ms=500.0,
        ),
        Span(
            span_id="slow_2",
            parent_span_id="slow_1",
            agent_id="worker_b",
            step=3,
            tool_name="rerank",
            latency_ms=300.0,
        ),
    )
    report = analyze_trace(Trace(spans=spans))
    cp = report.critical_path

    assert cp.mode == "dag"
    assert cp.total_work_ms == pytest.approx(1100.0)
    assert cp.critical_path_ms == pytest.approx(900.0)
    assert cp.parallelism_factor == pytest.approx(1100.0 / 900.0)
    assert [n.span_id for n in cp.path_nodes] == ["root", "slow_1", "slow_2"]
    assert cp.bottleneck_span_id == "slow_1"
    assert cp.bottleneck_tool == "vector_query"

    # Malformed cyclic parent references must warn without recursing forever.
    cyclic = (
        Span(
            span_id="a", parent_span_id="b", agent_id="x", step=1, tool_name="t1", latency_ms=50.0
        ),
        Span(
            span_id="b", parent_span_id="a", agent_id="x", step=2, tool_name="t2", latency_ms=75.0
        ),
    )
    cyclic_report = analyze_trace(Trace(spans=cyclic))
    assert cyclic_report.critical_path.critical_path_ms > 0
    assert any("Cycle detected" in w for w in cyclic_report.warnings)


def test_detects_interleaved_parallel_agent_error_retries() -> None:
    spans = (
        Span(
            span_id="a1",
            agent_id="worker_a",
            step=1,
            tool_name="call_api",
            args={"id": 1},
            status="error",
            error="connection reset",
        ),
        Span(
            span_id="b1",
            agent_id="worker_b",
            step=1,
            tool_name="read_cache",
            args={"key": "k"},
            status="ok",
        ),
        Span(
            span_id="a2",
            agent_id="worker_a",
            step=2,
            tool_name="call_api",
            args={"id": 1},
            status="error",
            error="connection reset",
        ),
        Span(
            span_id="b2",
            agent_id="worker_b",
            step=2,
            tool_name="write_log",
            args={"msg": "done"},
            status="ok",
        ),
        Span(
            span_id="a3",
            agent_id="worker_a",
            step=3,
            tool_name="call_api",
            args={"id": 1},
            status="error",
            error="connection reset",
        ),
    )
    report = analyze_trace(Trace(spans=spans))
    retries = [f for f in report.findings if f.kind == "error_retry"]
    assert len(retries) == 1
    assert retries[0].agents == ("worker_a",)
    assert retries[0].repetitions == 3
