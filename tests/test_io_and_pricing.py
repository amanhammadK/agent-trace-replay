"""Tests for JSONL trace I/O, canonical fingerprinting, TraceRecorder, and PricingTable."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_trace_replay import (
    PricingRate,
    PricingTable,
    Span,
    TraceParseError,
    TraceRecorder,
    args_fingerprint,
    load_trace,
    load_trace_lines,
    trace_digest,
    write_trace,
)


def test_recorder_round_trip_and_deterministic_digest(tmp_path: Path) -> None:
    trace_file = tmp_path / "run.jsonl"
    with TraceRecorder(trace_file, trace_id="run-001") as rec:
        rec.record(
            agent_id="planner",
            step=1,
            tool_name="search_docs",
            args={"b": 2, "a": 1},
            tokens_in=500,
            tokens_out=120,
            latency_ms=210.5,
            model="gpt-4o-mini",
            output={"hits": 3},
        )
        rec.record(
            agent_id="executor",
            step=2,
            tool_name="run_sql",
            args={"query": "SELECT 1"},
            tokens_in=800,
            tokens_out=250,
            latency_ms=420.0,
            parent_span_id="span-0001",
            model="gpt-4o",
        )

    loaded = load_trace(trace_file)
    assert loaded.trace_id == "run-001"
    assert len(loaded.spans) == 2
    assert loaded.spans[0].span_id == "span-0001"
    assert loaded.spans[1].parent_span_id == "span-0001"

    # Rewriting produces an identical behavioral digest regardless of key insertion order.
    second_file = tmp_path / "run_copy.jsonl"
    write_trace(loaded, second_file)
    reloaded = load_trace(second_file)
    assert trace_digest(loaded) == trace_digest(reloaded)
    assert args_fingerprint({"a": 1, "b": 2}) == args_fingerprint({"b": 2, "a": 1})


def test_recorder_append_preserves_monotonic_span_ids(tmp_path: Path) -> None:
    trace_file = tmp_path / "append.jsonl"
    with TraceRecorder(trace_file, trace_id="run-append") as rec:
        s1 = rec.record(agent_id="a1", step=1, tool_name="t1")
    with TraceRecorder(trace_file, trace_id="run-append", append=True) as rec:
        s2 = rec.record(agent_id="a1", step=2, tool_name="t2")

    assert s1.span_id == "span-0001"
    assert s2.span_id == "span-0002"
    loaded = load_trace(trace_file)
    assert [s.span_id for s in loaded.spans] == ["span-0001", "span-0002"]


def test_parse_errors_strict_vs_lenient() -> None:
    lines = [
        '{"agent_id": "planner", "step": 1, "tool_name": "search", "tokens_in": 100}',
        "{not valid json",
        '{"agent_id": "", "step": 2, "tool_name": "search"}',
        '{"agent_id": "planner", "step": 3, "tool_name": "write", "tokens_in": -5}',
        '{"agent_id": "planner", "step": 4, "tool_name": "finish", "status": "ok"}',
    ]

    with pytest.raises(TraceParseError, match="Line 2"):
        load_trace_lines(lines, strict=True)

    trace = load_trace_lines(lines, strict=False)
    assert len(trace.spans) == 2
    assert len(trace.warnings) == 3
    assert [s.step for s in trace.spans] == [1, 4]


def test_duplicate_span_id_rejected_in_strict_mode() -> None:
    lines = [
        '{"span_id": "s1", "agent_id": "a", "step": 1, "tool_name": "t"}',
        '{"span_id": "s1", "agent_id": "a", "step": 2, "tool_name": "t"}',
    ]
    with pytest.raises(TraceParseError, match="duplicate span_id"):
        load_trace_lines(lines, strict=True)


def test_pricing_table_versioned_prefix_and_json_override(tmp_path: Path) -> None:
    pricing_file = tmp_path / "pricing.json"
    pricing_file.write_text(
        json.dumps({"custom-llm": {"input_per_1m": 5.0, "output_per_1m": 20.0}}),
        encoding="utf-8",
    )
    table = PricingTable.from_json_file(pricing_file)

    # Exact custom match
    s_custom = Span(
        agent_id="a",
        step=1,
        tool_name="llm",
        tokens_in=100_000,
        tokens_out=50_000,
        model="custom-llm-2026",
    )
    assert pytest.approx(table.span_cost(s_custom), rel=1e-6) == 1.5

    # Built-in prefix match (gpt-4o-mini must win over gpt-4o)
    rate = table.resolve_rate("gpt-4o-mini-2024-07-18")
    assert rate == PricingRate(input_per_1m=0.15, output_per_1m=0.60)

    # Explicit cost_usd takes precedence over model rate
    s_explicit = Span(
        agent_id="a",
        step=2,
        tool_name="llm",
        tokens_in=1_000_000,
        tokens_out=0,
        model="gpt-4o",
        cost_usd=0.0123,
    )
    assert table.span_cost(s_explicit) == 0.0123
