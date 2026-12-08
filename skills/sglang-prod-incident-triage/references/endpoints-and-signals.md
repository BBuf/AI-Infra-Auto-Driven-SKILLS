# SGLang Endpoints and Signals

Use this reference when checking a live server.

## Auth

Python and Rust read the same [route table](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/utils/auth_levels.json).
Use the key for the endpoint being collected.

| Endpoints used in triage | Credential |
|---|---|
| `/health*`, `/liveness*`, `/ready*`, `/metrics*` | Open, as are OPTIONS requests. |
| `/model_info`, `/server_info`, `/v1/loads`, `/ping` | API key when the server has one. |
| `/configure_logging`, `/start_profile`, `/stop_profile`, `/set_internal_state`, expert-distribution controls, `/hicache/storage-backend` | Admin key required. An unconfigured admin key returns 403. A configured key with missing or incorrect credentials returns 401. |
| `/set_trace_level`, `/freeze_gc`, `/abort_request`, `/hicache/storage-backend/clear` | Admin key when configured, otherwise API key when configured. |

For a read-only bundle on a server with distinct keys, use `SGLANG_BEARER_TOKEN`
for the normal API and `SGLANG_ADMIN_API_KEY` for HiCache status.

## Rust ingress

The [Rust router](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/rust/sglang-server/src/api_server/http/info.rs)
mounts `GET /ready` and `GET /ping` as flag checks. Pause makes only
`/ready` return 503. Startup, drain and a runtime thread panic can make both
return 503. Older builds may return 404 for an unmounted route. Record the
status code and ingress revision before interpreting the probe.

## Core Endpoints

### `/health` and `/health_generate`

On Python ingress both use the same handler and probe the scheduler with generation or embedding, depending on the model. They return
503 during startup/shutdown or when no detokenizer output arrives within
`SGLANG_HEALTH_CHECK_TIMEOUT` (default 20 s). Use a client timeout of at least
25 s; transport timeout is not a server 503 verdict.
`SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` disables generation only for
`/health`. `SGLANG_DIAG_BYPASS_HEALTH_GENERATE=1` forces success and hides hangs.

### `/ready`

Both ingresses expose a readiness flag. On Python ingress it returns 503
during pause, drain or startup. Check this alongside the generation probe.
A 404 on an older build gives no readiness verdict.

### `/model_info`

Use for model identity:

- `model_path`
- `tokenizer_path`
- `is_generation`
- `weight_version`
- multimodal flags
- model type or architectures

This is the first check for wrong-output or wrong-weight problems.

### `/server_info`

Use for runtime shape:

- flattened resolved startup fields and the original `launch_command`
- scheduler info
- per-DP `internal_states`; `memory_usage.graph` maps capture phases to GiB
- SGLang version

This is usually the single best live snapshot.

## Load And Capacity

### `/v1/loads?include=all`

The JSON response contains `loads` and engine metadata. Check `process_start_time`
(Unix seconds, when available) before comparing cumulative counters across
samples from the same listener. Python can return several DP ranks. A
[Rust listener](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/rust/sglang-server/src/api_server/http/loads.rs)
returns its own scheduler under `dp_rank=0`, so preserve the listener identity
when comparing ranks. Sum running and waiting only across the ranks sampled.
Valid include values are `core,memory,spec,lora,disagg,queues,all`.

The shared-memory writer seeds a rank with a zero-timestamp snapshot. Treat
its scheduler occupancy as unknown until it publishes. The frontend may
already supply `num_unreceived_reqs` on this row. The bundle summary exposes
`unpublished_dp_ranks` alongside totals from the published rows. Historical
snapshots that omit the timestamp still contribute their recorded fields.
If `include=all` provides no rows, the summary can use its separately
collected core/queues/disagg/spec response. It names the selected file and
takes the entire snapshot from it. [Initial slot](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/managers/load_snapshot.py#L504-L512)
and [frontend intake](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/managers/tokenizer_control_mixin.py#L1073-L1085).

On each decode rank, `decode_host_pool_blocked=1` means the host staging
pool is holding back preallocation. `decode_host_staged_landed_reqs` counts
requests whose KV has landed but is waiting for device admission. These
two observations locate different waits. The summary retains the queue and
disaggregation objects for each DP rank. [Upstream PD metrics](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/managers/load_snapshot.py#L177-L191).

The frontend fills `num_unreceived_reqs` from the number of generation
requests pushed to a known rank beyond the intake recorded in its snapshot.
This can rise while the scheduler queues still read zero. The accompanying
`num_unreceived_uncached_tokens` estimates input tokens using the recent
cache miss rate. Python leaves these fields at zero for elastic EP and cannot
assign a multi-rank request without a known destination. Older snapshots omit
them. [Counter implementation](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/managers/load_snapshot.py)

Useful fields:

- `num_running_reqs`
- `num_waiting_reqs`
- `num_total_tokens`
- `num_used_tokens`
- `token_usage`
- `gen_throughput`
- `cache_hit_rate`
- `memory`
- `speculative`
- `disaggregation`
- `queues`

Useful queries:

```bash
curl -s http://127.0.0.1:30000/v1/loads
curl -s "http://127.0.0.1:30000/v1/loads?include=all"
curl -s "http://127.0.0.1:30000/v1/loads?include=core,queues,disagg"
curl -s "http://127.0.0.1:30000/v1/loads?format=prometheus"
```

What to look for:

- high `num_waiting_reqs` with low compute throughput usually means queueing or capacity pressure
- `token_usage` near `1.0` usually means KV or token-capacity pressure
- low `cache_hit_rate` after a deploy can explain TTFT regressions
- PD queue fields often explain transfer or prealloc bottlenecks hidden by plain queue size

### `/metrics`

The artifact tool accepts raw or timestamped Prometheus text samples. An unavailable counter total appears as `null` in the JSON report.

Prometheus endpoint, mounted only with `--enable-metrics` (otherwise 404).
An absent counter is unknown. A reported zero is a measured zero. Histogram
sums and counts in one scrape describe its cumulative observation period.
Use it when you need trends rather than one live snapshot. TTFT/E2E/TPOT
histograms carry `is_streaming` labels.

High-value metrics:

- `sglang:time_to_first_token_seconds`
- `sglang:inter_token_latency_seconds`
- `sglang:request_time_per_output_token_seconds`
- `sglang:e2e_request_latency_seconds`
- `sglang:num_running_reqs`
- `sglang:num_queue_reqs`
- `sglang:num_used_tokens`
- `sglang:cache_hit_rate`
- `sglang:gen_throughput`
- `sglang:token_usage`

Additional signals: `sglang:queue_time_seconds`, `sglang:per_stage_req_latency_seconds`,
`sglang:spec_accept_length`, `sglang:spec_accept_rate`, `sglang:num_retracted_reqs`,
`sglang:num_retracted_requests_total`, `sglang:num_paused_reqs`,
`sglang:scheduler_idle_seconds_total`, `sglang:kv_transfer_latency_ms`,
`sglang:kv_transfer_speed_gb_s`, `sglang:num_transfer_failed_reqs_total`,
`sglang:num_streaming_sessions`, `sglang:streaming_session_held_tokens`,
`sglang:get_loads_duration_seconds`.

## Request Capture

### `/configure_logging`

Used by `python -m sglang.srt.managers.configure_logging`.

Main use:

- enable request logging
- set request logging level
- enable request dump folder
- set request dump threshold

Typical payload:

```json
{
  "log_requests": true,
  "log_requests_level": 3,
  "dump_requests_folder": "/tmp/sglang_request_dump",
  "dump_requests_threshold": 1
}
```

The payload also accepts `log_level`, `log_requests_format`, `crash_dump_folder`
(runtime activation without restart), and `dump_requests_exclude_meta_keys`.
The [logging CLI](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/managers/configure_logging.py)
accepts `--admin-api-key` or `SGLANG_ADMIN_API_KEY` and sends only options
you supplied. Set the threshold explicitly for a rare failure. Dumps flush
after finished requests.

Use this when the problem is ongoing and you need the next failing request
without restarting the service.

## HiCache

### `GET /hicache/storage-backend`

Returns tokenizer-side HiCache storage status:

- `hicache_storage_backend`
- `hicache_storage_backend_extra_config`
- `hicache_storage_prefetch_policy`
- `hicache_write_policy`

Use this when long-context or PD problems may involve storage-backed KV reuse.

### `PUT /hicache/storage-backend`
### `DELETE /hicache/storage-backend`

Runtime attach or detach. These are operational actions, not passive checks.

### `POST /hicache/storage-backend/clear`

Clears the contents of the attached storage backend without changing its
attachment state. This is a destructive operational action: capture the
incident bundle, relevant request dumps, and cache-status output first. Use it
only when stale or corrupt backend state is the working diagnosis and losing
the cached contents is acceptable.

## Profiling And Tracing Controls

### `/start_profile`
### `/stop_profile`

Use only after the problem is already narrowed down.

### `/set_trace_level?level=N`

Changes trace verbosity when tracing was enabled at startup.

Levels:

- `0`: disabled
- `1`: important slices
- `2`: all slices except nested ones
- `3`: all slices

## Quick Reads By Problem Type

### TTFT spike

Read:

- `/server_info`
- `/v1/loads?include=all`
- `/metrics`

Compare:

- queue size
- token usage
- cache hit rate
- PD disaggregation queues

### Hang or timeout

Read:

- `/health`
- `/health_generate`
- `/server_info`
- `/v1/loads?include=all`

If tracing is already enabled, look at trace data before heavier profiling.

### Wrong model behavior

Read:

- `/model_info`
- `/server_info`
- exact request payload and parser or template config

Do not jump to kernel profiling until config drift is ruled out.

Source audit 2026-10-05: [HTTP routes](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/entrypoints/http_server.py), [authorization](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/utils/auth.py), [load response](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/entrypoints/v1_loads.py), [metrics](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/observability/metrics_collector.py).

### Reading two scrapes from one incident

Use `compare-scrapes BEFORE AFTER` on two plain Prometheus text files from the
same server and model, ordered by acquisition time. Request and token totals
are monotonic counter deltas. Mean latency is the increase in the histogram
sum divided by the increase in its observation count. A window with zero
observations has no mean. Queue histograms can have one series per worker.
The tool pairs exact label sets before aggregation and reports counter resets,
changed `_created` or process-start markers, and incomplete sets as unavailable.
A restart that overtakes the previous counters between scrapes and supplies
no creation-time marker is indistinguishable from continuous service. Confirm
the process lifetime in the bundle or launch logs.
[Prometheus histogram sums and counts](https://prometheus.io/docs/practices/histograms/)
