"""Deterministic offline replay harness for multi-agent execution traces."""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from typing import Any

from agent_trace_replay.io import args_fingerprint, canonical_json, trace_digest
from agent_trace_replay.models import ReplayMismatch, ReplayReport, Span, Trace

ToolHandler = Callable[[dict[str, Any], Span], Any]


def load_handler_spec(spec: str) -> ToolHandler:
    """Dynamically load a Python callable specified as 'module.path:callable_name'."""
    if ":" not in spec:
        raise ValueError(f"Handler spec must use 'module:callable' syntax, got {spec!r}")
    module_name, attr_name = spec.split(":", 1)
    if not module_name.strip() or not attr_name.strip():
        raise ValueError(f"Invalid handler spec {spec!r}")
    module = importlib.import_module(module_name.strip())
    target = getattr(module, attr_name.strip(), None)
    if not callable(target):
        raise ValueError(f"Resolved handler {spec!r} is not callable")
    return target


class ReplayHarness:
    """Replays recorded spans offline against handlers, fixture cassettes, or invariants."""

    def __init__(
        self,
        handlers: dict[str, ToolHandler] | None = None,
        fallback_handler: ToolHandler | None = None,
    ) -> None:
        self._handlers: dict[str, ToolHandler] = dict(handlers) if handlers else {}
        self._fallback = fallback_handler

    def register(self, tool_name: str, handler: ToolHandler) -> None:
        """Register an offline deterministic handler for a tool name."""
        self._handlers[tool_name] = handler

    def replay(
        self,
        trace: Trace,
        *,
        fixtures: Trace | None = None,
        verify_outputs: bool = True,
        require_handlers: bool = False,
    ) -> ReplayReport:
        """Execute deterministic offline replay and return a structured ReplayReport."""
        spans = trace.ordered_spans()
        digest = trace_digest(trace)

        if fixtures is not None:
            return self._replay_against_fixtures(
                trace=trace,
                spans=spans,
                fixtures=fixtures,
                digest=digest,
                verify_outputs=verify_outputs,
            )

        if self._handlers or self._fallback is not None:
            return self._replay_with_handlers(
                trace=trace,
                spans=spans,
                digest=digest,
                verify_outputs=verify_outputs,
                require_handlers=require_handlers,
            )

        return self._verify_self_determinism(trace=trace, spans=spans, digest=digest)

    def _replay_with_handlers(
        self,
        *,
        trace: Trace,
        spans: list[Span],
        digest: str,
        verify_outputs: bool,
        require_handlers: bool,
    ) -> ReplayReport:
        mismatches: list[ReplayMismatch] = []
        replayed = 0
        matched = 0

        for span in spans:
            handler = self._handlers.get(span.tool_name, self._fallback)
            if handler is None:
                if require_handlers:
                    mismatches.append(
                        ReplayMismatch(
                            step=span.step,
                            span_id=span.span_id,
                            agent_id=span.agent_id,
                            tool_name=span.tool_name,
                            reason=f"no handler registered for tool '{span.tool_name}'",
                        )
                    )
                continue

            replayed += 1
            try:
                actual_output = handler(dict(span.args), span)
            except Exception as exc:
                if span.is_error:
                    matched += 1
                else:
                    mismatches.append(
                        ReplayMismatch(
                            step=span.step,
                            span_id=span.span_id,
                            agent_id=span.agent_id,
                            tool_name=span.tool_name,
                            reason=f"handler raised {type(exc).__name__}: {exc}",
                            expected=span.output,
                            actual=str(exc),
                        )
                    )
                continue

            if verify_outputs and span.output is not None:
                if canonical_json(actual_output) != canonical_json(span.output):
                    mismatches.append(
                        ReplayMismatch(
                            step=span.step,
                            span_id=span.span_id,
                            agent_id=span.agent_id,
                            tool_name=span.tool_name,
                            reason="replayed output diverged from recorded span output",
                            expected=span.output,
                            actual=actual_output,
                        )
                    )
                else:
                    matched += 1
            else:
                matched += 1

        return ReplayReport(
            trace_id=trace.trace_id,
            trace_digest=digest,
            mode="handler",
            total_spans=len(spans),
            replayed_spans=replayed,
            matched_spans=matched,
            mismatches=tuple(mismatches),
        )

    def _replay_against_fixtures(
        self,
        *,
        trace: Trace,
        spans: list[Span],
        fixtures: Trace,
        digest: str,
        verify_outputs: bool,
    ) -> ReplayReport:
        expected_spans = fixtures.ordered_spans()
        mismatches: list[ReplayMismatch] = []
        matched = 0
        limit = max(len(spans), len(expected_spans))

        for idx in range(limit):
            if idx >= len(expected_spans):
                actual = spans[idx]
                mismatches.append(
                    ReplayMismatch(
                        step=actual.step,
                        span_id=actual.span_id,
                        agent_id=actual.agent_id,
                        tool_name=actual.tool_name,
                        reason="unexpected extra span beyond fixture cassette",
                        expected=None,
                        actual=f"{actual.agent_id}::{actual.tool_name}",
                    )
                )
                continue
            if idx >= len(spans):
                expected = expected_spans[idx]
                mismatches.append(
                    ReplayMismatch(
                        step=expected.step,
                        span_id=expected.span_id,
                        agent_id=expected.agent_id,
                        tool_name=expected.tool_name,
                        reason="missing expected span from fixture cassette",
                        expected=f"{expected.agent_id}::{expected.tool_name}",
                        actual=None,
                    )
                )
                continue

            actual = spans[idx]
            expected = expected_spans[idx]
            span_ok = True

            if actual.agent_id != expected.agent_id or actual.tool_name != expected.tool_name:
                mismatches.append(
                    ReplayMismatch(
                        step=actual.step,
                        span_id=actual.span_id,
                        agent_id=actual.agent_id,
                        tool_name=actual.tool_name,
                        reason="agent/tool mismatch against fixture",
                        expected=f"{expected.agent_id}::{expected.tool_name}",
                        actual=f"{actual.agent_id}::{actual.tool_name}",
                    )
                )
                span_ok = False
            elif args_fingerprint(actual.args) != args_fingerprint(expected.args):
                mismatches.append(
                    ReplayMismatch(
                        step=actual.step,
                        span_id=actual.span_id,
                        agent_id=actual.agent_id,
                        tool_name=actual.tool_name,
                        reason="tool arguments diverged from fixture",
                        expected=expected.args,
                        actual=actual.args,
                    )
                )
                span_ok = False
            elif actual.status != expected.status:
                mismatches.append(
                    ReplayMismatch(
                        step=actual.step,
                        span_id=actual.span_id,
                        agent_id=actual.agent_id,
                        tool_name=actual.tool_name,
                        reason="status diverged from fixture",
                        expected=expected.status,
                        actual=actual.status,
                    )
                )
                span_ok = False
            elif (
                verify_outputs
                and expected.output is not None
                and canonical_json(actual.output) != canonical_json(expected.output)
            ):
                mismatches.append(
                    ReplayMismatch(
                        step=actual.step,
                        span_id=actual.span_id,
                        agent_id=actual.agent_id,
                        tool_name=actual.tool_name,
                        reason="output diverged from fixture",
                        expected=expected.output,
                        actual=actual.output,
                    )
                )
                span_ok = False

            if span_ok:
                matched += 1

        return ReplayReport(
            trace_id=trace.trace_id,
            trace_digest=digest,
            mode="fixture",
            total_spans=len(spans),
            replayed_spans=len(spans),
            matched_spans=matched,
            mismatches=tuple(mismatches),
        )

    def _verify_self_determinism(
        self,
        *,
        trace: Trace,
        spans: list[Span],
        digest: str,
    ) -> ReplayReport:
        mismatches: list[ReplayMismatch] = []
        known_ids = {s.span_id for s in spans}
        matched = 0
        prev_step: int | None = None

        for span in spans:
            span_ok = True
            if span.parent_span_id is not None and span.parent_span_id not in known_ids:
                mismatches.append(
                    ReplayMismatch(
                        step=span.step,
                        span_id=span.span_id,
                        agent_id=span.agent_id,
                        tool_name=span.tool_name,
                        reason=f"dangling parent_span_id '{span.parent_span_id}'",
                        expected="existing span_id",
                        actual=span.parent_span_id,
                    )
                )
                span_ok = False

            if prev_step is not None and span.step < prev_step:
                mismatches.append(
                    ReplayMismatch(
                        step=span.step,
                        span_id=span.span_id,
                        agent_id=span.agent_id,
                        tool_name=span.tool_name,
                        reason="non-monotonic step sequence",
                        expected=f">= {prev_step}",
                        actual=span.step,
                    )
                )
                span_ok = False
            prev_step = span.step

            # Verify canonical JSON round-trip stability of args and output.
            encoded = canonical_json(span.to_dict())
            decoded = json.loads(encoded)
            if canonical_json(decoded) != encoded:
                mismatches.append(
                    ReplayMismatch(
                        step=span.step,
                        span_id=span.span_id,
                        agent_id=span.agent_id,
                        tool_name=span.tool_name,
                        reason="non-deterministic JSON serialization round-trip",
                    )
                )
                span_ok = False

            if span_ok:
                matched += 1

        return ReplayReport(
            trace_id=trace.trace_id,
            trace_digest=digest,
            mode="verify",
            total_spans=len(spans),
            replayed_spans=len(spans),
            matched_spans=matched,
            mismatches=tuple(mismatches),
        )


def replay_trace(
    trace: Trace,
    *,
    handlers: dict[str, ToolHandler] | None = None,
    fallback_handler: ToolHandler | None = None,
    fixtures: Trace | None = None,
    verify_outputs: bool = True,
    require_handlers: bool = False,
) -> ReplayReport:
    """Convenience wrapper to run ReplayHarness on a trace."""
    harness = ReplayHarness(handlers=handlers, fallback_handler=fallback_handler)
    return harness.replay(
        trace,
        fixtures=fixtures,
        verify_outputs=verify_outputs,
        require_handlers=require_handlers,
    )
