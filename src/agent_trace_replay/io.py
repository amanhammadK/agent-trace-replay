"""Deterministic JSONL trace parsing, canonical fingerprinting, and recording."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TextIO

from agent_trace_replay.models import Span, Trace

KNOWN_SPAN_FIELDS = frozenset(
    {
        "span_id",
        "parent_span_id",
        "trace_id",
        "agent_id",
        "step",
        "tool_name",
        "args",
        "tokens_in",
        "tokens_out",
        "latency_ms",
        "status",
        "error",
        "target_agent",
        "model",
        "cost_usd",
        "timestamp_ms",
        "output",
        "metadata",
    }
)


class TraceParseError(ValueError):
    """Raised when a JSONL trace cannot be parsed under strict validation."""

    def __init__(self, message: str, line_number: int | None = None) -> None:
        self.line_number = line_number
        prefix = f"Line {line_number}: " if line_number is not None else ""
        super().__init__(f"{prefix}{message}")


def canonical_json(value: Any) -> str:
    """Serialize any JSON-compatible value into a stable compact string."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def args_fingerprint(args: dict[str, Any]) -> str:
    """Return a short deterministic SHA-256 prefix for canonicalized tool arguments."""
    digest = hashlib.sha256(canonical_json(args).encode("utf-8")).hexdigest()
    return digest[:12]


def trace_digest(trace: Trace) -> str:
    """Compute a deterministic SHA-256 digest over a trace's ordered behavioral payload."""
    hasher = hashlib.sha256()
    for span in trace.ordered_spans():
        record = {
            "agent_id": span.agent_id,
            "step": span.step,
            "tool_name": span.tool_name,
            "args": span.args,
            "status": span.status,
            "error": span.error,
            "target_agent": span.resolved_target_agent(),
            "output": span.output,
        }
        hasher.update(canonical_json(record).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()[:16]


def _require_non_empty_str(raw: dict[str, Any], key: str, line_number: int) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or not val.strip():
        raise TraceParseError(f"missing or invalid non-empty string field '{key}'", line_number)
    return val.strip()


def _parse_int(raw: dict[str, Any], key: str, line_number: int, default: int = 0) -> int:
    if key not in raw or raw[key] is None:
        return default
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise TraceParseError(f"field '{key}' must be an integer", line_number)
    if val < 0:
        raise TraceParseError(f"field '{key}' must be non-negative", line_number)
    return val


def _parse_float(raw: dict[str, Any], key: str, line_number: int, default: float = 0.0) -> float:
    if key not in raw or raw[key] is None:
        return default
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TraceParseError(f"field '{key}' must be numeric", line_number)
    fval = float(val)
    if fval < 0:
        raise TraceParseError(f"field '{key}' must be non-negative", line_number)
    return fval


def parse_span_dict(raw: dict[str, Any], index: int, line_number: int) -> Span:
    """Validate and convert a raw JSON dictionary into a Span."""
    if not isinstance(raw, dict):
        raise TraceParseError("span entry must be a JSON object", line_number)

    agent_id = _require_non_empty_str(raw, "agent_id", line_number)
    tool_name = _require_non_empty_str(raw, "tool_name", line_number)

    if "step" not in raw or raw["step"] is None:
        step = index
    else:
        step = _parse_int(raw, "step", line_number)

    args_val = raw.get("args", {})
    if args_val is None:
        args_val = {}
    if not isinstance(args_val, dict):
        raise TraceParseError("field 'args' must be a JSON object", line_number)

    tokens_in = _parse_int(raw, "tokens_in", line_number, default=0)
    tokens_out = _parse_int(raw, "tokens_out", line_number, default=0)
    latency_ms = _parse_float(raw, "latency_ms", line_number, default=0.0)

    status_raw = raw.get("status", "ok")
    if not isinstance(status_raw, str) or not status_raw.strip():
        raise TraceParseError("field 'status' must be a non-empty string", line_number)
    status = status_raw.strip()

    span_id_raw = raw.get("span_id")
    if span_id_raw is None or span_id_raw == "":
        span_id = f"span-{index + 1:04d}"
    elif isinstance(span_id_raw, str):
        span_id = span_id_raw.strip()
    else:
        raise TraceParseError("field 'span_id' must be a string", line_number)

    parent_raw = raw.get("parent_span_id")
    if parent_raw is not None and not isinstance(parent_raw, str):
        raise TraceParseError("field 'parent_span_id' must be a string or null", line_number)
    parent_span_id = (
        parent_raw.strip() if isinstance(parent_raw, str) and parent_raw.strip() else None
    )

    trace_id_raw = raw.get("trace_id", "default")
    if not isinstance(trace_id_raw, str) or not trace_id_raw.strip():
        raise TraceParseError("field 'trace_id' must be a non-empty string", line_number)

    error_raw = raw.get("error")
    if error_raw is not None and not isinstance(error_raw, str):
        error_val: str | None = str(error_raw)
    else:
        error_val = error_raw

    target_agent_raw = raw.get("target_agent")
    if target_agent_raw is not None and not isinstance(target_agent_raw, str):
        raise TraceParseError("field 'target_agent' must be a string or null", line_number)
    target_agent = (
        target_agent_raw.strip()
        if isinstance(target_agent_raw, str) and target_agent_raw.strip()
        else None
    )

    model_raw = raw.get("model")
    if model_raw is not None and not isinstance(model_raw, str):
        raise TraceParseError("field 'model' must be a string or null", line_number)
    model = model_raw.strip() if isinstance(model_raw, str) and model_raw.strip() else None

    cost_usd: float | None = None
    if "cost_usd" in raw and raw["cost_usd"] is not None:
        cost_usd = _parse_float(raw, "cost_usd", line_number)

    timestamp_ms: float | None = None
    if "timestamp_ms" in raw and raw["timestamp_ms"] is not None:
        timestamp_ms = _parse_float(raw, "timestamp_ms", line_number)

    metadata_raw = raw.get("metadata", {})
    if metadata_raw is None:
        metadata_raw = {}
    if not isinstance(metadata_raw, dict):
        raise TraceParseError("field 'metadata' must be a JSON object", line_number)
    extra = {k: v for k, v in raw.items() if k not in KNOWN_SPAN_FIELDS}
    merged_metadata = {**extra, **metadata_raw}

    return Span(
        span_id=span_id,
        parent_span_id=parent_span_id,
        trace_id=trace_id_raw.strip(),
        agent_id=agent_id,
        step=step,
        tool_name=tool_name,
        args=args_val,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_ms=latency_ms,
        status=status,
        error=error_val,
        target_agent=target_agent,
        model=model,
        cost_usd=cost_usd,
        timestamp_ms=timestamp_ms,
        output=raw.get("output"),
        metadata=merged_metadata,
    )


def load_trace_lines(
    lines: Iterable[str],
    *,
    source: str | None = None,
    strict: bool = True,
) -> Trace:
    """Parse an iterable of JSONL lines into a validated Trace."""
    spans: list[Span] = []
    warnings: list[str] = []
    seen_ids: set[str] = set()

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            obj = json.loads(stripped)
            span = parse_span_dict(obj, index=len(spans), line_number=line_no)
        except json.JSONDecodeError as exc:
            err = TraceParseError(f"invalid JSON ({exc.msg})", line_no)
            if strict:
                raise err from exc
            warnings.append(str(err))
            continue
        except TraceParseError as exc:
            if strict:
                raise
            warnings.append(str(exc))
            continue

        if span.span_id in seen_ids:
            msg = f"Line {line_no}: duplicate span_id '{span.span_id}'"
            if strict:
                raise TraceParseError(f"duplicate span_id '{span.span_id}'", line_no)
            warnings.append(msg)
        seen_ids.add(span.span_id)
        spans.append(span)

    return Trace(spans=tuple(spans), source=source, warnings=tuple(warnings))


def load_trace(path: str | Path, *, strict: bool = True) -> Trace:
    """Load and parse a JSONL trace file from disk."""
    trace_path = Path(path)
    with trace_path.open("r", encoding="utf-8") as handle:
        return load_trace_lines(handle, source=str(trace_path), strict=strict)


def write_trace(trace: Trace | Iterable[Span], path: str | Path) -> None:
    """Write spans deterministically to a JSONL file."""
    spans = trace.spans if isinstance(trace, Trace) else trace
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as handle:
        for span in spans:
            handle.write(canonical_json(span.to_dict()))
            handle.write("\n")


class TraceRecorder:
    """Deterministic streaming JSONL trace recorder for multi-agent runs."""

    def __init__(
        self,
        path: str | Path,
        *,
        trace_id: str = "default",
        append: bool = False,
    ) -> None:
        self.path = Path(path)
        self.trace_id = trace_id
        self.append = append
        self._handle: TextIO | None = None
        self._counter = 0

    def __enter__(self) -> TraceRecorder:
        self.open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def open(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if self.append else "w"
        self._handle = self.path.open(mode, encoding="utf-8", newline="\n")
        if self.append and self.path.exists():
            # Keep span IDs monotonic when appending to an existing trace.
            with self.path.open("r", encoding="utf-8") as reader:
                self._counter = sum(1 for line in reader if line.strip())

    def close(self) -> None:
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()
            self._handle = None

    def record(
        self,
        *,
        agent_id: str,
        step: int,
        tool_name: str,
        args: dict[str, Any] | None = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        latency_ms: float = 0.0,
        status: str = "ok",
        span_id: str | None = None,
        parent_span_id: str | None = None,
        error: str | None = None,
        target_agent: str | None = None,
        model: str | None = None,
        cost_usd: float | None = None,
        timestamp_ms: float | None = None,
        output: Any = None,
        metadata: dict[str, Any] | None = None,
    ) -> Span:
        """Record a single span immediately to the JSONL stream."""
        if self._handle is None:
            self.open()
        assert self._handle is not None

        self._counter += 1
        resolved_span_id = span_id or f"span-{self._counter:04d}"
        span = Span(
            span_id=resolved_span_id,
            parent_span_id=parent_span_id,
            trace_id=self.trace_id,
            agent_id=agent_id,
            step=step,
            tool_name=tool_name,
            args=dict(args) if args else {},
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            status=status,
            error=error,
            target_agent=target_agent,
            model=model,
            cost_usd=cost_usd,
            timestamp_ms=timestamp_ms,
            output=output,
            metadata=dict(metadata) if metadata else {},
        )
        self._handle.write(canonical_json(span.to_dict()))
        self._handle.write("\n")
        self._handle.flush()
        return span
