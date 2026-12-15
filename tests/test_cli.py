"""End-to-end CLI tests covering all subcommands, JSON/text output, and exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_trace_replay import TraceRecorder
from agent_trace_replay.cli import main


def _write_sample_traces(tmp_path: Path) -> tuple[Path, Path]:
    baseline = tmp_path / "baseline.jsonl"
    candidate = tmp_path / "candidate.jsonl"

    with TraceRecorder(baseline, trace_id="run-v1") as rec:
        s1 = rec.record(
            agent_id="planner",
            step=1,
            tool_name="plan",
            args={"goal": "invoice"},
            tokens_in=800,
            tokens_out=200,
            latency_ms=150.0,
            model="gpt-4o-mini",
            output={"ok": True},
        )
        rec.record(
            agent_id="worker",
            step=2,
            tool_name="query_db",
            args={"id": 42},
            tokens_in=400,
            tokens_out=150,
            latency_ms=220.0,
            parent_span_id=s1.span_id,
            model="gpt-4o-mini",
            output={"amount": 199},
        )

    with TraceRecorder(candidate, trace_id="run-v2") as rec:
        s1 = rec.record(
            agent_id="planner",
            step=1,
            tool_name="plan",
            args={"goal": "invoice"},
            tokens_in=800,
            tokens_out=200,
            latency_ms=150.0,
            model="gpt-4o-mini",
            output={"ok": True},
        )
        for step in (2, 3, 4):
            rec.record(
                agent_id="worker",
                step=step,
                tool_name="query_db",
                args={"id": 42},
                tokens_in=400,
                tokens_out=150,
                latency_ms=260.0,
                parent_span_id=s1.span_id,
                model="gpt-4o-mini",
                output={"amount": 199},
            )

    return baseline, candidate


def test_cli_analyze_text_and_json_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline, candidate = _write_sample_traces(tmp_path)

    # Clean baseline passes with --fail-on-findings
    rc = main(["analyze", str(baseline), "--fail-on-findings"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Trace Analysis: run-v1" in out
    assert "No loops" in out

    # Looping candidate exits 2 with --fail-on-findings and outputs valid JSON
    rc = main(["analyze", str(candidate), "--format", "json", "--fail-on-findings"])
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["summary"]["finding_count"] == 1
    assert payload["findings"][0]["kind"] == "tool_loop"


def test_cli_compare_regression_exit_code(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    baseline, candidate = _write_sample_traces(tmp_path)

    rc = main(
        [
            "compare",
            str(baseline),
            str(candidate),
            "--max-cost-increase-pct",
            "10",
            "--fail-on-regression",
            "--format",
            "json",
        ]
    )
    assert rc == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["has_regressions"] is True
    assert len(payload["new_findings"]) == 1

    # Comparing baseline against itself passes with exit code 0
    rc_ok = main(["compare", str(baseline), str(baseline), "--fail-on-regression"])
    assert rc_ok == 0
    assert "[PASS]" in capsys.readouterr().out


def test_cli_replay_and_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    baseline, candidate = _write_sample_traces(tmp_path)

    assert main(["validate", str(baseline), "--format", "json"]) == 0
    val_payload = json.loads(capsys.readouterr().out)
    assert val_payload["valid"] is True
    assert val_payload["span_count"] == 2

    assert main(["replay", str(baseline), "--fixtures", str(baseline), "--fail-on-mismatch"]) == 0
    assert "[PASS]" in capsys.readouterr().out

    assert (
        main(
            [
                "replay",
                str(candidate),
                "--fixtures",
                str(baseline),
                "--fail-on-mismatch",
                "--format",
                "json",
            ]
        )
        == 2
    )
    rep_payload = json.loads(capsys.readouterr().out)
    assert rep_payload["passed"] is False
    assert rep_payload["mismatch_count"] >= 1


def test_cli_record_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace_file = tmp_path / "recorded.jsonl"
    rc = main(
        [
            "record",
            str(trace_file),
            "--trace-id",
            "cli-run",
            "--agent",
            "triage",
            "--step",
            "1",
            "--tool",
            "classify_ticket",
            "--args",
            '{"priority":"high"}',
            "--tokens-in",
            "320",
            "--tokens-out",
            "45",
            "--latency-ms",
            "112.5",
            "--model",
            "gpt-4o-mini",
            "--format",
            "json",
        ]
    )
    assert rc == 0
    rec_payload = json.loads(capsys.readouterr().out)
    assert rec_payload["agent_id"] == "triage"
    assert rec_payload["tool_name"] == "classify_ticket"
    assert trace_file.exists()


def test_cli_malformed_file_returns_exit_code_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_file = tmp_path / "broken.jsonl"
    bad_file.write_text("{bad json\n", encoding="utf-8")

    rc = main(["analyze", str(bad_file)])
    assert rc == 1
    assert "error:" in capsys.readouterr().err
