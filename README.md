# agent-trace-replay

Deterministic JSONL trace recorder, loop and retry detector, cost attribution profiler, and offline replay harness for multi-agent runs.

`agent-trace-replay` ingests structured JSONL execution traces (`agent_id`, `step`, `tool_name`, `args`, `tokens_in`, `tokens_out`, `latency_ms`, `status`, `parent_span_id`) with zero third-party runtime dependencies. It identifies runaway tool loops, repeated identical error retries, agent handoff ping-pong cycles, token/cost hotspots, critical-path latency bottlenecks, and behavioral regressions between agent versions.

## Architecture

```
+-------------------+      +-----------------------+      +------------------------+
| Multi-Agent Run   | ---> | TraceRecorder / JSONL | ---> | Canonical Span Loader  |
| (Python or CLI)   |      | (sorted keys, UTF-8)  |      | (strict/lenient parse) |
+-------------------+      +-----------------------+      +-----------+------------+
                                                                      |
               +------------------------------------------------------+
               |                          |                           |
               v                          v                           v
   +-----------------------+  +-----------------------+   +-----------------------+
   | Forensic Analyzer     |  | Deterministic Differ  |   | Offline Replay Harness|
   | - Tool-call loops     |  | - Metric deltas       |   | - Tool handler stubs  |
   | - Identical retries   |  | - LCS sequence diff   |   | - Fixture cassettes   |
   | - Handoff ping-pong   |  | - Anomaly diffing     |   | - Determinism checks  |
   | - Cost/token hotspots |  | - CI regression gates |   | - Output verification |
   | - DAG critical path   |  +-----------+-----------+   +-----------+-----------+
   +-----------+-----------+              |                           |
               +--------------------------+---------------------------+
                                          |
                                          v
                            +---------------------------+
                            | Plain-Text / JSON Reports |
                            | Exit codes: 0, 1, 2       |
                            +---------------------------+
```

## Installation

Requires Python 3.10+. No external runtime packages are installed.

```bash
pip install git+https://github.com/amanhammadK/agent-trace-replay.git
```

For local development:

```bash
git clone https://github.com/amanhammadK/agent-trace-replay.git
cd agent-trace-replay
pip install -e ".[dev]"
```

## Trace Schema (JSONL)

Each line in a `.jsonl` trace file represents one execution span:

```json
{"span_id":"s-003","parent_span_id":"s-002","trace_id":"support-run-v1","agent_id":"billing_agent","step":3,"tool_name":"fetch_invoice","args":{"invoice_id":"INV-4821"},"tokens_in":1420,"tokens_out":260,"latency_ms":310.0,"status":"ok","model":"gpt-4o","output":{"amount":420.0,"paid":false}}
```

Required fields: `agent_id`, `tool_name`.
Optional fields: `span_id`, `parent_span_id`, `trace_id`, `step`, `args`, `tokens_in`, `tokens_out`, `latency_ms`, `status`, `error`, `target_agent`, `model`, `cost_usd`, `timestamp_ms`, `output`, `metadata`.

## CLI Usage

### 1. Forensic Analysis

```bash
agent-trace-replay analyze examples/candidate.jsonl --fail-on-findings
```

Sample output:

```text
Trace Analysis: support-run-v2 (digest: 4c84b2173862ad8d)
========================================================================
Spans: 6 | Agents: 3 | Tools: 4 | Errors: 3
Tokens: 9,095 (in=8,140, out=955) | Cost: $0.0266 | Work: 2335.0 ms
Critical Path (dag): 2335.0 ms (parallelism=1.00x, bottleneck=billing_agent::fetch_invoice [s-004])

Forensic Findings (1)
  1. [MEDIUM] error_retry (steps 3-5, reps=3)
     Agent 'billing_agent' retried 'fetch_invoice' 3 consecutive times with identical args (f6b889fc5606) and error 'http 503 upstream timeout'
     Waste: 3,840 tokens, $0.0112, 1075.0 ms

Agent Attribution
  Name           Calls  Err  Tokens     Cost  Cost%  Lat(ms)  P95(ms)
  -------------  -----  ---  ------  -------  -----  -------  -------
  billing_agent      3    3   5,370  $0.0159  59.7%   1595.0    539.5
  writer_agent       1    0   2,740  $0.0105  39.5%    510.0    510.0
  orchestrator       2    0     985  $0.0002   0.8%    230.0    178.0

Critical Path Breakdown
  Step  Span   Agent::Tool                    Lat(ms)  Cum(ms)  Share
  ----  -----  -----------------------------  -------  -------  -----
     1  s-001  orchestrator::classify_ticket    185.0    185.0   7.9%
     2  s-002  orchestrator::handoff             45.0    230.0   1.9%
     3  s-003  billing_agent::fetch_invoice     520.0    750.0  22.3%
     4  s-004  billing_agent::fetch_invoice     540.0   1290.0  23.1%
     5  s-005  billing_agent::fetch_invoice     535.0   1825.0  22.9%
     6  s-006  writer_agent::draft_response     510.0   2335.0  21.8%
```

### 2. Offline Regression Comparison

```bash
agent-trace-replay compare examples/baseline.jsonl examples/candidate.jsonl \
  --max-cost-increase-pct 15 \
  --max-latency-increase-pct 20 \
  --fail-on-regression
```

Sample output:

```text
Trace Comparison: 2fb24f7ac6b0951a -> 4c84b2173862ad8d [REGRESSION DETECTED]
========================================================================

Metric Deltas
  Metric            Baseline  Candidate    Delta   Change
  ----------------  --------  ---------  -------  -------
  span_count               5          6       +1   +20.0%
  error_count              0          3       +3      n/a
  tokens_in            4,750      8,140   +3,390   +71.4%
  tokens_out             940        955      +15    +1.6%
  total_tokens         5,690      9,095   +3,405   +59.8%
  cost_usd           $0.0165    $0.0266  +0.0101   +61.4%
  total_latency_ms    1165.0     2335.0  +1170.0  +100.4%
  critical_path_ms    1025.0     2335.0  +1310.0  +127.8%
  finding_count            0          1       +1      n/a

Regressions
  - 1 new forensic anomaly finding(s) introduced in candidate
  - Error count increased from 0 to 3
  - Cost increased by 61.37% (limit: 15.00%)
  - Critical-path latency increased by 127.80% (limit: 20.00%)

Behavioral Step Diff (4 changes)
  ! [status_changed] step 3 -> 3 billing_agent::fetch_invoice (status ok -> error)
  - [removed] step 3 -> - billing_agent::fetch_customer (replaced by billing_agent::fetch_invoice)
  + [added] step - -> 4 billing_agent::fetch_invoice (replaces billing_agent::fetch_customer)
  + [added] step - -> 5 billing_agent::fetch_invoice (added call (args=f6b889fc5606))
```

### 3. Deterministic Offline Replay

Replay a trace against a golden fixture cassette or a Python tool handler without hitting live LLM or tool APIs:

```bash
agent-trace-replay replay examples/candidate.jsonl \
  --fixtures examples/baseline.jsonl \
  --fail-on-mismatch

agent-trace-replay replay examples/baseline.jsonl \
  --handler my_project.stubs:dispatch_tool \
  --fail-on-mismatch
```

### 4. Recording and Validation

```bash
agent-trace-replay record run.jsonl \
  --trace-id run-42 \
  --agent planner \
  --step 1 \
  --tool search_docs \
  --args '{"query": "retry policy"}' \
  --tokens-in 420 \
  --tokens-out 85 \
  --latency-ms 140.0 \
  --model gpt-4o-mini

agent-trace-replay validate run.jsonl
```

## Subcommand Reference

| Subcommand | Purpose | Key Flags | Exit Codes |
| :--- | :--- | :--- | :--- |
| `analyze <trace>` | Detect tool loops, identical error retries, handoff ping-pong cycles, cost hotspots, and critical path | `--format text\|json`, `--pricing FILE`, `--loop-threshold N`, `--retry-threshold N`, `--ping-pong-threshold N`, `--top N`, `--fail-on-findings`, `--lenient` | `0` ok, `1` error, `2` findings detected (with `--fail-on-findings`) |
| `compare <base> <cand>` | Diff two traces across metrics, anomalies, and behavioral step sequences | `--format text\|json`, `--pricing FILE`, `--max-cost-increase-pct PCT`, `--max-latency-increase-pct PCT`, `--max-token-increase-pct PCT`, `--ignore-args`, `--fail-on-regression` | `0` ok, `1` error, `2` regression detected (with `--fail-on-regression`) |
| `replay <trace>` | Replay trace offline against fixtures, a Python handler, or structural determinism checks | `--fixtures FILE`, `--handler MOD:FN`, `--no-verify-outputs`, `--require-handlers`, `--format text\|json`, `--fail-on-mismatch` | `0` ok, `1` error, `2` mismatch (with `--fail-on-mismatch`) |
| `record <file>` | Append a canonical JSONL span to a trace file | `--agent`, `--step`, `--tool`, `--args JSON`, `--tokens-in`, `--tokens-out`, `--latency-ms`, `--status`, `--error`, `--target-agent`, `--model`, `--parent-span-id`, `--overwrite` | `0` ok, `1` error |
| `validate <trace>` | Strictly validate schema and print deterministic behavioral digest | `--format text\|json` | `0` valid, `1` invalid |

## Python API

```python
from agent_trace_replay import (
    CompareThresholds,
    ReplayHarness,
    TraceRecorder,
    analyze_trace,
    compare_traces,
    load_trace,
)

with TraceRecorder("run.jsonl", trace_id="demo") as rec:
    root = rec.record(
        agent_id="planner",
        step=1,
        tool_name="fetch_docs",
        args={"topic": "billing"},
        tokens_in=600,
        tokens_out=140,
        latency_ms=190.0,
        model="gpt-4o-mini",
        output={"count": 2},
    )

trace = load_trace("run.jsonl")
report = analyze_trace(trace)
print(report.total_cost_usd, report.critical_path.critical_path_ms)

harness = ReplayHarness(handlers={"fetch_docs": lambda args, span: {"count": 2}})
replay_result = harness.replay(trace, require_handlers=True)
assert replay_result.passed
```

## Development

```bash
ruff format --check src tests
ruff check src tests
pytest -q
python -m agent_trace_replay --help
```

## License

MIT. See [LICENSE](LICENSE).
