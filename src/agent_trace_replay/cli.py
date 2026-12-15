"""Command-line interface for agent-trace-replay."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from agent_trace_replay.analyzer import AnalysisConfig, analyze_trace
from agent_trace_replay.diff import CompareThresholds, compare_traces
from agent_trace_replay.io import TraceParseError, TraceRecorder, load_trace, trace_digest
from agent_trace_replay.pricing import PricingTable
from agent_trace_replay.replay import load_handler_spec, replay_trace
from agent_trace_replay.report import (
    format_analysis_text,
    format_comparison_text,
    format_json,
    format_replay_text,
)


def _load_pricing(path: str | None) -> PricingTable:
    if path is None:
        return PricingTable()
    return PricingTable.from_json_file(path)


def _cmd_analyze(args: argparse.Namespace) -> int:
    pricing = _load_pricing(args.pricing)
    trace = load_trace(args.trace, strict=not args.lenient)
    config = AnalysisConfig(
        loop_threshold=args.loop_threshold,
        retry_threshold=args.retry_threshold,
        ping_pong_threshold=args.ping_pong_threshold,
        top_hotspots=args.top,
    )
    report = analyze_trace(trace, pricing=pricing, config=config)

    if args.format == "json":
        print(format_json(report.to_dict()))
    else:
        print(format_analysis_text(report, top=args.top))

    if args.fail_on_findings and report.findings:
        return 2
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    pricing = _load_pricing(args.pricing)
    baseline = load_trace(args.baseline, strict=not args.lenient)
    candidate = load_trace(args.candidate, strict=not args.lenient)
    analysis_cfg = AnalysisConfig(
        loop_threshold=args.loop_threshold,
        retry_threshold=args.retry_threshold,
        ping_pong_threshold=args.ping_pong_threshold,
    )
    thresholds = CompareThresholds(
        max_cost_increase_pct=args.max_cost_increase_pct,
        max_latency_increase_pct=args.max_latency_increase_pct,
        max_token_increase_pct=args.max_token_increase_pct,
        fail_on_new_anomalies=not args.allow_new_anomalies,
        fail_on_status_regression=not args.allow_status_regression,
        strict_args=not args.ignore_args,
    )
    report = compare_traces(
        baseline,
        candidate,
        pricing=pricing,
        analysis_config=analysis_cfg,
        thresholds=thresholds,
    )

    if args.format == "json":
        print(format_json(report.to_dict()))
    else:
        print(format_comparison_text(report))

    if args.fail_on_regression and report.has_regressions:
        return 2
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    trace = load_trace(args.trace, strict=not args.lenient)
    fixtures = load_trace(args.fixtures, strict=not args.lenient) if args.fixtures else None
    fallback = load_handler_spec(args.handler) if args.handler else None

    report = replay_trace(
        trace,
        fallback_handler=fallback,
        fixtures=fixtures,
        verify_outputs=not args.no_verify_outputs,
        require_handlers=args.require_handlers,
    )

    if args.format == "json":
        print(format_json(report.to_dict()))
    else:
        print(format_replay_text(report))

    if args.fail_on_mismatch and not report.passed:
        return 2
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    try:
        parsed_args = json.loads(args.args)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--args must be valid JSON: {exc.msg}") from exc
    if not isinstance(parsed_args, dict):
        raise ValueError("--args must decode to a JSON object")

    parsed_output = None
    if args.output_json is not None:
        try:
            parsed_output = json.loads(args.output_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--output-json must be valid JSON: {exc.msg}") from exc

    with TraceRecorder(args.file, trace_id=args.trace_id, append=not args.overwrite) as recorder:
        span = recorder.record(
            agent_id=args.agent,
            step=args.step,
            tool_name=args.tool,
            args=parsed_args,
            tokens_in=args.tokens_in,
            tokens_out=args.tokens_out,
            latency_ms=args.latency_ms,
            status=args.status,
            span_id=args.span_id,
            parent_span_id=args.parent_span_id,
            error=args.error,
            target_agent=args.target_agent,
            model=args.model,
            cost_usd=args.cost_usd,
            output=parsed_output,
        )

    if args.format == "json":
        print(format_json(span.to_dict()))
    else:
        print(f"Recorded {span.span_id} (step={span.step}, {span.agent_id}::{span.tool_name})")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    trace = load_trace(args.trace, strict=True)
    digest = trace_digest(trace)
    payload = {
        "valid": True,
        "trace_id": trace.trace_id,
        "trace_digest": digest,
        "span_count": len(trace.spans),
        "warnings": list(trace.warnings),
    }
    if args.format == "json":
        print(format_json(payload))
    else:
        print(f"Valid trace: {trace.trace_id} (spans={len(trace.spans)}, digest={digest})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-trace-replay",
        description=(
            "Deterministic JSONL trace recorder, loop/retry detector, cost attribution profiler, "
            "and offline replay harness for multi-agent runs."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_analyze = subparsers.add_parser(
        "analyze",
        help="Run forensic loop, error-retry, ping-pong, cost hotspot, and critical-path analysis",
    )
    p_analyze.add_argument("trace", help="Path to JSONL trace file")
    p_analyze.add_argument("--format", choices=["text", "json"], default="text")
    p_analyze.add_argument("--pricing", help="Path to custom model pricing JSON file")
    p_analyze.add_argument("--loop-threshold", type=int, default=3)
    p_analyze.add_argument("--retry-threshold", type=int, default=3)
    p_analyze.add_argument("--ping-pong-threshold", type=int, default=3)
    p_analyze.add_argument("--top", type=int, default=10, help="Max rows per attribution table")
    p_analyze.add_argument(
        "--fail-on-findings",
        action="store_true",
        help="Exit with code 2 if any forensic anomalies are detected",
    )
    p_analyze.add_argument(
        "--lenient",
        action="store_true",
        help="Skip malformed JSONL lines as warnings instead of failing",
    )
    p_analyze.set_defaults(func=_cmd_analyze)

    # compare
    p_compare = subparsers.add_parser(
        "compare",
        help="Deterministically diff a candidate trace against a baseline trace",
    )
    p_compare.add_argument("baseline", help="Path to baseline JSONL trace file")
    p_compare.add_argument("candidate", help="Path to candidate JSONL trace file")
    p_compare.add_argument("--format", choices=["text", "json"], default="text")
    p_compare.add_argument("--pricing", help="Path to custom model pricing JSON file")
    p_compare.add_argument("--loop-threshold", type=int, default=3)
    p_compare.add_argument("--retry-threshold", type=int, default=3)
    p_compare.add_argument("--ping-pong-threshold", type=int, default=3)
    p_compare.add_argument("--max-cost-increase-pct", type=float, default=None)
    p_compare.add_argument("--max-latency-increase-pct", type=float, default=None)
    p_compare.add_argument("--max-token-increase-pct", type=float, default=None)
    p_compare.add_argument("--allow-new-anomalies", action="store_true")
    p_compare.add_argument("--allow-status-regression", action="store_true")
    p_compare.add_argument(
        "--ignore-args",
        action="store_true",
        help="Align spans by agent and tool name without requiring identical argument hashes",
    )
    p_compare.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with code 2 when any regression gate fails",
    )
    p_compare.add_argument("--lenient", action="store_true")
    p_compare.set_defaults(func=_cmd_compare)

    # replay
    p_replay = subparsers.add_parser(
        "replay",
        help="Replay a trace offline against fixtures, handlers, or determinism invariants",
    )
    p_replay.add_argument("trace", help="Path to JSONL trace file")
    p_replay.add_argument("--fixtures", help="Path to expected fixture cassette JSONL file")
    p_replay.add_argument(
        "--handler",
        help="Python callable as 'module.path:callable_name' invoked offline for each span",
    )
    p_replay.add_argument("--no-verify-outputs", action="store_true")
    p_replay.add_argument("--require-handlers", action="store_true")
    p_replay.add_argument("--format", choices=["text", "json"], default="text")
    p_replay.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit with code 2 if replay reports any mismatch",
    )
    p_replay.add_argument("--lenient", action="store_true")
    p_replay.set_defaults(func=_cmd_replay)

    # record
    p_record = subparsers.add_parser(
        "record",
        help="Append a canonical execution span to a JSONL trace file",
    )
    p_record.add_argument("file", help="Target JSONL trace file")
    p_record.add_argument("--agent", required=True, help="Agent identifier")
    p_record.add_argument("--step", type=int, required=True, help="Execution step number")
    p_record.add_argument("--tool", required=True, help="Tool or action name")
    p_record.add_argument("--args", default="{}", help="JSON object string for tool arguments")
    p_record.add_argument("--tokens-in", type=int, default=0)
    p_record.add_argument("--tokens-out", type=int, default=0)
    p_record.add_argument("--latency-ms", type=float, default=0.0)
    p_record.add_argument("--status", default="ok")
    p_record.add_argument("--error", default=None)
    p_record.add_argument("--target-agent", default=None)
    p_record.add_argument("--model", default=None)
    p_record.add_argument("--cost-usd", type=float, default=None)
    p_record.add_argument("--span-id", default=None)
    p_record.add_argument("--parent-span-id", default=None)
    p_record.add_argument("--trace-id", default="default")
    p_record.add_argument("--output-json", default=None, help="JSON value for recorded output")
    p_record.add_argument(
        "--overwrite", action="store_true", help="Overwrite file instead of append"
    )
    p_record.add_argument("--format", choices=["text", "json"], default="text")
    p_record.set_defaults(func=_cmd_record)

    # validate
    p_validate = subparsers.add_parser(
        "validate",
        help="Strictly validate a JSONL trace file and print its deterministic digest",
    )
    p_validate.add_argument("trace", help="Path to JSONL trace file")
    p_validate.add_argument("--format", choices=["text", "json"], default="text")
    p_validate.set_defaults(func=_cmd_validate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, TraceParseError, ValueError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
