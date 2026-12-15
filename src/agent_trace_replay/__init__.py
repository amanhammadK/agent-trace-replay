"""Deterministic multi-agent trace recorder, forensic analyzer, differ, and replay harness."""

from agent_trace_replay.analyzer import AnalysisConfig, analyze_trace
from agent_trace_replay.diff import CompareThresholds, compare_traces
from agent_trace_replay.io import (
    TraceParseError,
    TraceRecorder,
    args_fingerprint,
    canonical_json,
    load_trace,
    load_trace_lines,
    trace_digest,
    write_trace,
)
from agent_trace_replay.models import (
    AnalysisReport,
    ComparisonReport,
    CriticalPathNode,
    CriticalPathResult,
    EntityProfile,
    LoopFinding,
    MetricDelta,
    PricingRate,
    ReplayMismatch,
    ReplayReport,
    Span,
    StepDiff,
    Trace,
)
from agent_trace_replay.pricing import DEFAULT_RATES, PricingTable
from agent_trace_replay.replay import ReplayHarness, ToolHandler, load_handler_spec, replay_trace

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_RATES",
    "AnalysisConfig",
    "AnalysisReport",
    "CompareThresholds",
    "ComparisonReport",
    "CriticalPathNode",
    "CriticalPathResult",
    "EntityProfile",
    "LoopFinding",
    "MetricDelta",
    "PricingRate",
    "PricingTable",
    "ReplayHarness",
    "ReplayMismatch",
    "ReplayReport",
    "Span",
    "StepDiff",
    "ToolHandler",
    "Trace",
    "TraceParseError",
    "TraceRecorder",
    "__version__",
    "analyze_trace",
    "args_fingerprint",
    "canonical_json",
    "compare_traces",
    "load_handler_spec",
    "load_trace",
    "load_trace_lines",
    "replay_trace",
    "trace_digest",
    "write_trace",
]
