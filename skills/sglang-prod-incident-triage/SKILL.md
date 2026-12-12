---
name: sglang-prod-incident-triage
description: Replay-first debug flow for SGLang serving problems. Use when a live or recent server shows health-check failures, latency or throughput regressions, queue growth, timeouts, distributed stalls, crash dumps, wrong outputs after deploys, or PD/EP/HiCache issues, and the job is to turn the problem into a replay plus the right next debug tool.
---

# SGLang Serving Debug

Use the maintained [source contracts](../../docs/upstream-source-contracts.md)
when applying historical evidence to a current branch. The review/history
corpora retain their own capture dates; they do not certify today's dispatch
or numerical defaults. For kernel replacements, verify that the real model
executes the candidate before treating end-to-end tests as coverage.

## Overview

Use this skill to turn a live serving problem into a debug path you can replay.

Use one loop:

- collect a baseline bundle
- save the failing request or crash dump
- replay on a clean target
- only then switch tools

Do not start with profiling.

Version-sensitive live-server signals:

- `--enable-session-radix-cache` plus `/close_session`: agent or RL rollouts
  that forget to close sessions can look like unexplained KV growth
- current Rust ingress enforces API/admin keys and supports profiling;
  older Rust builds differ. Confirm the ingress binary and source revision
  before interpreting a 401 or 404 (see the endpoint reference).

This skill should work with more focused skills instead of re-implementing them:

- `debug-cuda-crash` when replay plus coredump points to a CUDA crash path
- `debug-distributed-hang` when the problem is clearly a TP/PP/DP/EP hang
- `llm-torch-profiler-analysis` when the issue is already narrowed to a
  compute-side path

Three examples are included:

- TTFT spike with low queue time
- replay-first CUDA crash flow
- request-shaped distributed hang flow

## Output Contract

Return:

- problem class
- what was checked
- strongest signal so far
- current best guess
- what was ruled out
- next step
- production risk

## When To Use It

- `/health` or `/health_generate` is unhealthy
- latency or throughput regressed under serving load
- queue size grows while health still looks green
- one request class times out or hangs
- the server crashes only after some requests
- outputs changed after a deploy, topology change, or weight switch
- one older commit is known-good and a newer commit is known-bad

## Workflow

### 1. Collect a baseline bundle

Record which ingress and build served the bundle. Current Python and Rust
ingresses expose `/ready`. A 503 is a readiness verdict. A 404 can identify
an older build or a route missing from the proxy. Each Rust listener reports
one scheduler's load as rank 0, so keep its address with the snapshot.

If a live server is reachable, collect a read-only bundle before anything more
intrusive:

```bash
python3 scripts/incident_artifact_tool.py collect-bundle \
  --base-url http://127.0.0.1:30000 \
  --outdir /tmp/incident_bundle

python3 scripts/incident_artifact_tool.py summarize-bundle \
  /tmp/incident_bundle
```

For a keyed server, set `SGLANG_BEARER_TOKEN` to its API key. Set
`SGLANG_ADMIN_API_KEY` separately when collecting HiCache status.

If one saved JSON response is unreadable, check `invalid_artifacts` in the summary.
The report can still use a complete alternate load snapshot and the other probes.

The bundle script collects:

- `/ready`
- `/health`
- `/health_generate`
- `/model_info`
- `/server_info`
- `/v1/loads?include=all`
- `/v1/loads?include=core,queues,disagg,spec`
- `/metrics`
- `/hicache/storage-backend` on a best-effort basis

If stale or corrupt HiCache contents are the working diagnosis, capture the
bundle and relevant request dumps before calling
`POST /hicache/storage-backend/clear`. That endpoint clears the attached
backend's contents without detaching it; treat it as destructive and use it
only when losing the cached contents is acceptable. Attach, detach, and clear
details are in
[references/endpoints-and-signals.md](references/endpoints-and-signals.md).

Use the summary for a quick read on:

- health vs. active health state
- topology and runtime flags
- point-in-time queue and token usage
- TTFT / E2E / queue-time heuristics from Prometheus metrics

Check the load source and per-rank timestamps before calling a server idle.
A zero timestamp marks a scheduler slot that has yet to publish. The frontend
can already have pushed work to that rank. On disaggregated decode, inspect
each rank's host staging pool and count of landed requests awaiting device
admission. For partial bundles, the summary identifies missing probes and
which of the two load responses supplied the numbers.
[Load and capacity fields](references/endpoints-and-signals.md#load-and-capacity).

If no live server is reachable, start from the best dump or log already available:

- crash dump
- request dump
- logs
- CUDA coredump
- OTel trace
- torch profile

### 2. Save the failing request

Read [references/decision-tree.md](references/decision-tree.md) only if the
problem class is still unclear:

- server down or unhealthy
- latency or throughput regression
- wrong output or behavior regression
- intermittent timeout or hang

Then preserve the request payload that actually triggers the problem:

- crash path: use `--crash-dump-folder`
- non-crash path: enable request dump or save the exact trigger request

Do not jump straight from a live symptom to low-level debugging without first
saving something you can replay.

### 3. Replay on a clean target

Read [references/endpoints-and-signals.md](references/endpoints-and-signals.md)
when you need help reading the baseline bundle or the replay target.

Read [references/replay-trace-profile.md](references/replay-trace-profile.md)
when you need the replay, trace, profile, or bisect paths.

Standard order:

1. collect baseline bundle
2. capture request dump or crash dump
3. restart a clean debug target if needed
4. replay the same issue
5. collect replay-time logs and dumps

### 4. Only go deeper after replay

#### Replay

Use replay when:

- a crash dump exists
- a request dump exists
- the problem depends on request shape or workload mix

If a crash dump exists, summarize it first:

```bash
python3 scripts/incident_artifact_tool.py summarize-dump \
  --input-file /path/to/crash_dump.pkl
```

Then replay:

```bash
python3 /path/to/sglang/scripts/playground/replay_request_dump.py \
  --input-file /path/to/crash_dump.pkl \
  --host 127.0.0.1 \
  --port 30000 \
  --parallel 128
```

If `safe_pickle_load` blocks a locally captured trusted dump, use:

```bash
python3 scripts/replay_trusted_request_dump.py \
  --input-file /path/to/request_dump.pkl \
  --host 127.0.0.1 \
  --port 30000 \
  --parallel 1
```

For a keyed replay target, set `SGLANG_BEARER_TOKEN` to its serving API key.
Use `--base-url https://serving.example/sglang` for an HTTPS endpoint with
a gateway path prefix. The helper appends `/generate` to this URL.

Check the replay exit status and the native generation result. SGLang can
send a scheduler abort or an input error after the stream has opened with
HTTP 200. The helper reads through the final event, reports batch outputs
individually and fails on an abort, API error or interrupted stream.
[Stream timing and failure evidence](references/replay-trace-profile.md#replay).

If replay indicates a CUDA crash path, restart the same build with coredumps
enabled before reproducing again:

```bash
SGLANG_CUDA_COREDUMP=1 \
SGLANG_CUDA_COREDUMP_DIR=/tmp/sglang_cuda_coredumps \
python -m sglang.launch_server \
  --model-path ... \
  --crash-dump-folder /tmp/sglang_crash_dump \
  ...
```

Then inspect the generated coredump:

```bash
cuda-gdb "$(which python3)" \
  -ex "target cudacore /tmp/sglang_cuda_coredumps/cuda_coredump_<host>.<pid>.<ts>"
```

For a replay-first crash example, read
[references/case-studies.md](references/case-studies.md).

#### OTel trace

Use tracing when:

- request-stage timing is unclear
- router vs. worker attribution is unclear
- PD prefill/decode transfer may be implicated

If tracing was enabled at startup, you can change the level without restart:

```bash
curl "http://127.0.0.1:30000/set_trace_level?level=1"
curl "http://127.0.0.1:30000/set_trace_level?level=2"
```

#### Torch profile

Use profiling when:

- the issue is already narrowed to compute-side ownership
- replay already reproduces the problem
- metrics and loads do not explain the regression

At that point, switch to `llm-torch-profiler-analysis`. Do not duplicate
its profiling workflow here.

For a low-noise latency example, read
[references/case-studies.md](references/case-studies.md).

#### Distributed hang

If this looks like a collective stall, save the failing request, replay it on a
clean target, collect the replay-time bundle and stacks, then switch to
`debug-distributed-hang`.

For an example of that flow, read
[references/case-studies.md](references/case-studies.md).

#### Regression between two commits

If one commit is known-good and another is known-bad, build a deterministic
harness before doing deeper manual debugging:

1. choose a stable reproducer: request replay, benchmark command, or correctness check
2. make the harness return `0` on good behavior and non-zero on bad behavior
3. run `git bisect start <bad> <good>`
4. run `git bisect run <harness>`
5. return here only after a candidate commit is isolated

Prefer replay-backed bisect when the regression depends on request shape or
long-running serving state.

For a throughput drop or queue spike, save `metrics.txt` immediately before
and after the affected interval on the same endpoint. A lifetime mean in one
bundle can hide a short incident. Compare the two raw scrapes using:

```bash
python3 scripts/incident_artifact_tool.py compare-scrapes before/metrics.txt after/metrics.txt
```

The JSON reports request and token increments and observation-weighted TTFT,
end-to-end and queue means for the interval. Inspect `unavailable` for missing
series, counter resets and changed labels before interpreting an empty metric.

### 5. Switch tools when the boundary is clear

Switch tools once the fault class is clear:

- `llm-torch-profiler-analysis` for kernel and overlap attribution
- `debug-distributed-hang` for collective or rank-divergence hangs
- `debug-cuda-crash` for CUDA crash reproduction and kernel API logging

Do not switch tools before collecting the first bundle unless the user already has
decisive logs or dumps.

## References

Load only what the current step needs:

- [references/decision-tree.md](references/decision-tree.md)
  - problem classes, tool switch points, return shape
- [references/endpoints-and-signals.md](references/endpoints-and-signals.md)
  - endpoint behavior, auth notes, field reading
- [references/replay-trace-profile.md](references/replay-trace-profile.md)
  - request dump, crash dump, replay, trace, profiler step, bisect
- [references/case-studies.md](references/case-studies.md)
  - compact examples for replay-first CUDA crash, latency, and distributed-hang triage

## Scripts

- [scripts/incident_artifact_tool.py](scripts/incident_artifact_tool.py)
  - collect a read-only live bundle
  - summarize a collected bundle into a compact debug note
  - summarize a trusted request dump or crash dump before replay
- [scripts/replay_trusted_request_dump.py](scripts/replay_trusted_request_dump.py)
  - replay a trusted request dump when `safe_pickle_load` blocks stock replay

If a live bundle was collected, include its path.

If replay, trace, or profiling was chosen, say why bundle plus dump were not enough.

## Current upstream debug controls — 2026-10-05

SGLang-repo companion skills now live under `.agents/skills/` (#40515):
`debug-cuda-crash`, `debug-distributed-hang`, `generate-profile`, and
`sglang-bisect-ci-regression`. Verify the repository copy before invoking it.

`--crash-dump-folder X` configures CUDA coredumps when their environment keys
are unset, with `CUDA_COREDUMP_FILE=X/%h/core.cuda.%t.%p` and
`CUDA_COREDUMP_PIPE=/tmp/corepipe.cuda.%h.%p`. Before a crash, py-spy and
user-triggered CUDA dumps are enabled by default, with a 60 s coredump wait.
`SGLANG_CUDA_COREDUMP=1` uses its separate `cuda_coredump_%h.%p.%t` naming;
by import-order code reading its already-set path wins. This precedence was
not GPU-tested. A configured pipe can also capture a wedged kernel.

Source: [crash dump hook](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/arg_groups/serving_hook.py),
[Rust ingress](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/rust/sglang-server/src/api_server/native_api.rs).

### Locate a skewed queue in a scrape interval

Read the `series.queue` label sets from `compare-scrapes` alongside the
aggregate. For example, one observation totaling 5 s on rank 0 and three
totaling 3 s on rank 1 give an overall 2 s mean. The per-rank means are
5 s and 1 s. A rank with zero observations has a null mean. Compare the
affected rank with the corresponding scheduler snapshot before attributing a
global backlog. Missing series, resets or inconsistent sum/count increments
appear under `unavailable`. Keep label values private when sharing reports.
