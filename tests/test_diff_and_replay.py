"""Tests for deterministic trace comparison and offline replay harness."""

from __future__ import annotations

from typing import Any

from agent_trace_replay import (
    CompareThresholds,
    ReplayHarness,
    Span,
    Trace,
    compare_traces,
    replay_trace,
)


def _baseline_trace() -> Trace:
    return Trace(
        spans=(
            Span(
                span_id="s1",
                agent_id="planner",
                step=1,
                tool_name="plan",
                args={"task": "audit"},
                tokens_in=1000,
                tokens_out=200,
                latency_ms=200.0,
                model="gpt-4o",
                output={"plan": ["fetch", "summarize"]},
            ),
            Span(
                span_id="s2",
                parent_span_id="s1",
                agent_id="worker",
                step=2,
                tool_name="fetch_records",
                args={"limit": 10},
                tokens_in=500,
                tokens_out=300,
                latency_ms=300.0,
                model="gpt-4o",
                output={"rows": 10},
            ),
            Span(
                span_id="s3",
                parent_span_id="s2",
                agent_id="writer",
                step=3,
                tool_name="summarize",
                args={"style": "concise"},
                tokens_in=800,
                tokens_out=400,
                latency_ms=250.0,
                model="gpt-4o",
                output={"summary": "ok"},
            ),
        )
    )


def test_compare_detects_new_loop_cost_spike_and_step_diffs() -> None:
    baseline = _baseline_trace()
    candidate = Trace(
        spans=(
            baseline.spans[0],
            # Candidate gets stuck retrying fetch_records 3 times with an error
            Span(
                span_id="c2",
                parent_span_id="s1",
                agent_id="worker",
                step=2,
                tool_name="fetch_records",
                args={"limit": 10},
                tokens_in=600,
                tokens_out=100,
                latency_ms=400.0,
                status="error",
                error="timeout",
                model="gpt-4o",
            ),
            Span(
                span_id="c3",
                parent_span_id="c2",
                agent_id="worker",
                step=3,
                tool_name="fetch_records",
                args={"limit": 10},
                tokens_in=600,
                tokens_out=100,
                latency_ms=400.0,
                status="error",
                error="timeout",
                model="gpt-4o",
            ),
            Span(
                span_id="c4",
                parent_span_id="c3",
                agent_id="worker",
                step=4,
                tool_name="fetch_records",
                args={"limit": 10},
                tokens_in=600,
                tokens_out=100,
                latency_ms=400.0,
                status="error",
                error="timeout",
                model="gpt-4o",
            ),
            Span(
                span_id="s3",
                parent_span_id="c4",
                agent_id="writer",
                step=5,
                tool_name="summarize",
                args={"style": "concise"},
                tokens_in=800,
                tokens_out=400,
                latency_ms=250.0,
                model="gpt-4o",
                output={"summary": "ok"},
            ),
        )
    )

    report = compare_traces(
        baseline,
        candidate,
        thresholds=CompareThresholds(
            max_cost_increase_pct=10.0,
            max_latency_increase_pct=15.0,
            fail_on_new_anomalies=True,
            fail_on_status_regression=True,
        ),
    )

    assert report.has_regressions
    assert len(report.new_findings) == 1
    assert report.new_findings[0].kind == "error_retry"
    assert any("new forensic anomaly" in r for r in report.regressions)
    assert any("Error count increased" in r for r in report.regressions)
    assert any("Critical-path latency increased" in r for r in report.regressions)
    assert len(report.step_diffs) >= 2


def test_compare_identical_traces_has_no_regressions() -> None:
    trace = _baseline_trace()
    report = compare_traces(
        trace,
        trace,
        thresholds=CompareThresholds(
            max_cost_increase_pct=0.0,
            max_latency_increase_pct=0.0,
            max_token_increase_pct=0.0,
        ),
    )
    assert not report.has_regressions
    assert report.step_diffs == ()
    assert report.new_findings == ()
    assert report.resolved_findings == ()


def test_replay_with_handlers_detects_output_divergence() -> None:
    trace = _baseline_trace()
    harness = ReplayHarness()
    harness.register("plan", lambda args, span: {"plan": ["fetch", "summarize"]})
    harness.register("fetch_records", lambda args, span: {"rows": args["limit"]})
    harness.register("summarize", lambda args, span: {"summary": "ok"})

    passing = harness.replay(trace, require_handlers=True)
    assert passing.passed
    assert passing.mode == "handler"
    assert passing.matched_spans == 3

    # Mutate one handler to return divergent output.
    def drifted_fetch(args: dict[str, Any], span: Span) -> dict[str, Any]:
        return {"rows": args["limit"] + 1}

    harness.register("fetch_records", drifted_fetch)
    failing = harness.replay(trace, require_handlers=True)
    assert not failing.passed
    assert len(failing.mismatches) == 1
    assert failing.mismatches[0].tool_name == "fetch_records"
    assert "diverged" in failing.mismatches[0].reason


def test_replay_against_fixture_cassette() -> None:
    fixture = _baseline_trace()
    mutated = Trace(
        spans=(
            fixture.spans[0],
            Span(
                span_id="s2",
                parent_span_id="s1",
                agent_id="worker",
                step=2,
                tool_name="fetch_records",
                args={"limit": 25},  # Changed argument!
                tokens_in=500,
                tokens_out=300,
                latency_ms=300.0,
                output={"rows": 10},
            ),
            fixture.spans[2],
        )
    )

    ok_report = replay_trace(fixture, fixtures=fixture)
    assert ok_report.passed
    assert ok_report.mode == "fixture"

    bad_report = replay_trace(mutated, fixtures=fixture)
    assert not bad_report.passed
    assert len(bad_report.mismatches) == 1
    assert "arguments diverged" in bad_report.mismatches[0].reason


def test_replay_self_verification_flags_dangling_parent() -> None:
    bad_trace = Trace(
        spans=(
            Span(
                span_id="s1",
                parent_span_id="missing-root",
                agent_id="planner",
                step=1,
                tool_name="plan",
            ),
        )
    )
    report = replay_trace(bad_trace)
    assert not report.passed
    assert report.mode == "verify"
    assert "dangling parent_span_id" in report.mismatches[0].reason
