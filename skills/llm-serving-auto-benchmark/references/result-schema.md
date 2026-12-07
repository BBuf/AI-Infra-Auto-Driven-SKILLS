# Result Schema

Write one JSON object per candidate, scenario and measurement. Keep failed
candidates in the same file so the final summary explains what was tried.

## SLA Key Convention

One canonical naming across this skill. Config files and normalized result rows
must agree.

| Key | Where | Type |
| --- | --- | --- |
| `max_p50_ttft_ms` | both | float, milliseconds, p50 |
| `max_p50_tpot_ms` | both | float, milliseconds, p50 |
| `max_p50_e2e_ms` | both | float, milliseconds, median whole-request latency |
| `min_success_rate` | both | float in [0, 1] |
| `passed` | result only | bool; recomputed after the run |

Do not use `max_ttft_ms` or `max_tpot_ms` without the `p50_` prefix; those names
hide whether the target is a mean, median, or tail latency. Older cookbook configs
used stricter p99 targets and have been migrated to the p50 names above.
When replaying archived result rows, the comparator still checks
`max_p99_ttft_ms`, `max_p99_tpot_ms` and `max_p99_e2e_ms` against their
recorded p99 metrics. These tail limits retain their original percentile.

The config-level SLA block lives under `benchmark.sla` (cookbook configs) or at
the top level (example plan). Either location is acceptable, but the key names
must match this table.

## JSONL Row

The values below (`gpu_model`, `gpu_count`, file paths, numeric metrics, etc.)
are illustrative. Replace them with the actual target hardware and measured
values; this schema is not tied to H100.

```json
{
  "framework": "sglang",
  "framework_version": "0.5.0",
  "framework_commit": "abcdef0",
  "candidate_id": "sglang-tp8-flashinfer",
  "model": "meta-llama/Llama-3.1-70B-Instruct",
  "status": "ok",
  "measurement_kind": "timing",
  "failure_reason": "",
  "hardware": {
    "gpu_model": "NVIDIA H100 80GB HBM3",
    "gpu_count": 8,
    "visible_devices": "0,1,2,3,4,5,6,7"
  },
  "workload": {
    "kind": "custom",
    "scenario": "chat",
    "dataset_path": "/bench/workload.autobench.jsonl",
    "input_len": 2048,
    "output_len": 512,
    "input_len_p50": 1800,
    "input_len_p95": 4096,
    "output_len_p50": 384,
    "output_len_p95": 1024,
    "num_prompts": 1000,
    "request_rate": 16,
    "max_concurrency": 256,
    "endpoint": "/v1/chat/completions"
  },
  "sla": {
    "max_p50_ttft_ms": 2000,
    "max_p50_tpot_ms": 80,
    "min_success_rate": 0.99,
    "passed": true
  },
  "metrics": {
    "request_throughput": 15.8,
    "output_token_throughput": 12500.0,
    "total_token_throughput": 42000.0,
    "p50_ttft_ms": 410.0,
    "mean_ttft_ms": 430.0,
    "p99_ttft_ms": 1550.0,
    "p50_tpot_ms": 24.0,
    "mean_tpot_ms": 26.0,
    "p99_tpot_ms": 72.0,
    "p50_e2e_ms": 7900.0,
    "mean_e2e_ms": 8200.0,
    "p99_e2e_ms": 19000.0,
    "success_rate": 0.995
  },
  "spec_decode": {
    "enabled": false,
    "algorithm": null,
    "num_steps": null,
    "num_draft_tokens": null,
    "mean_accept_length": null,
    "acceptance_rate": null
  },
  "phase_metrics": {
    "pre_scheduler_ms": null,
    "scheduler_ms": null,
    "tokenizer_ms": null,
    "detokenizer_ms": null,
    "queue_ms": null
  },
  "cache": {
    "prefix_cache_enabled": null,
    "prefix_cache_hit_rate": null,
    "kv_cache_tokens": null,
    "kv_cache_utilization": null
  },
  "memory": {
    "gpu_memory_utilization": null,
    "kv_cache_dtype": null,
    "cpu_offload_gb": null,
    "gpu_resident_weight_gb": null
  },
  "normalization": {
    "same_gpu_count": true,
    "same_model_weights": true,
    "same_tokenizer": true,
    "same_endpoint": true,
    "notes": ""
  },
  "server_command": "python -m sglang.launch_server ...",
  "benchmark_command": "python -m sglang.benchmark.serving ...",
  "validated_cli_flags": {
    "server": ["tp_size", "attention_backend"],
    "benchmark": ["dataset_name", "request_rate", "max_concurrency"]
  },
  "artifacts": {
    "server_log": "/bench/sglang/server.log",
    "raw_result": "/bench/sglang/results.jsonl",
    "server_help": "/bench/sglang/help_launch_server.txt",
    "benchmark_help": "/bench/sglang/help_benchmark_serving.txt"
  }
}
```

`input_len` and `output_len` are the representative scenario lengths used for
synthetic workloads or a named bucket. For custom production-like datasets,
also include p50/p95 buckets when available. These fields let a follow-up
profiling step pass the slow benchmark shape directly into
`llm-torch-profiler-analysis`:

- prefill profile: `--prefill-input-len <slow input len>` and
  `--prefill-output-len 1`
- decode profile: `--decode-input-len 1` and
  `--decode-output-len <slow output len>`

Optional blocks:

- `spec_decode`: speculative decoding settings and observed accept length. Use
  this for SGLang, vLLM, TensorRT-LLM, and TokenSpeed when a candidate enables a
  drafter/MTP/EAGLE-style path.
- `phase_metrics`: non-kernel overheads that may explain a gap even when kernel
  tables look similar, especially pre-scheduler and queue time.
- `cache`: prefix/KV cache state that can bias repeated workload results.
- `memory`: memory-residency settings that affect capacity and offload.
- `normalization`: explicit fairness checks for same model, tokenizer, endpoint,
  and GPU count.

## Status Values

- `ok`: benchmark finished and metrics are trustworthy
- `failed`: command failed for a known non-OOM reason
- `oom`: model or candidate exhausted GPU/host memory
- `timeout`: server or benchmark timed out
- `skipped`: intentionally not run, with a reason in `failure_reason`

## Measurement provenance

Use `measurement_kind: "timing"` for the unprofiled workload used to rank
deployments, `"profile"` for a profiler-enabled request and `"smoke"` for a
readiness or correctness probe. Rows without this field follow the legacy
timing convention. A timing row may link a separately collected profile in
`artifacts`. Store the metrics from the two measurements in separate rows.

## Ranking Rule

The default ranking is:

1. `status == "ok"`
2. `sla.passed == true`
3. higher `metrics.request_throughput`
4. higher `metrics.output_token_throughput`
5. lower `metrics.p50_ttft_ms`
6. lower `metrics.p50_tpot_ms`
7. lower `hardware.gpu_count`

If the user cares more about token throughput than request throughput, swap
steps 3 and 4 and state that in the final report.

The comparator checks the unprofiled measurement type and excludes an
explicitly failed normalization check. For each supplied SLA threshold, it
compares the matching finite metric to the inclusive limit. A missing p50
leaves a declared median SLA unverified, even if the row reports a mean or
`sla.passed: true`. An explicit failed SLA remains ineligible. Older rows that
record only `sla.passed` retain their reported decision. Ranking requires at
least one measured ranking metric (throughput, TTFT or TPOT).

Exact metric ties use the framework name and candidate ID in ascending order.
For repeated rows with the same identifiers, the sorted-key JSON record
breaks any remaining tie. The CSV preserves the original column order and the
reported `sla_passed` value. It appends `measurement_kind` and a separate
`ranking_exclusion` reason when applicable.

A mean used for ranking is labeled `(mean)` in the Markdown table.

Missing metric semantics:

- If `metrics.p50_ttft_ms` is absent from a row, the ranking script falls back to
  `metrics.mean_ttft_ms`. If both are absent, it treats TTFT as the worst possible
  value, so that row falls below any candidate with a real p50 or mean TTFT
  measurement. Do not write `0` as a placeholder for "no measurement"; leave the
  field out or set it to `null`.
- If `metrics.p50_tpot_ms` is absent from a row, the ranking script falls back to
  `metrics.mean_tpot_ms`. If both are absent, it treats TPOT as the worst possible
  value, so that row falls below any candidate with a real p50 or mean TPOT
  measurement. Do not write `0` as a placeholder for "no measurement"; leave the
  field out or set it to `null`.
- If `metrics.request_throughput` or `metrics.output_token_throughput` is
  missing, the row ranks below any candidate with a real measurement in those
  keys. A failed candidate that still produced partial metrics should keep the
  metrics it did produce.

## Final Report Tables

The markdown summary must include these sections:

1. `Best Commands By Framework`: one table per framework. Each table has one row
   per workload scenario and includes the best candidate, SLA result, throughput,
   latency metrics, GPU count, exact server command, and artifacts.
2. `Cross-Framework Best Comparison`: one table that compares the best SGLang,
   vLLM, TensorRT-LLM, and TokenSpeed command for each scenario. Sort each
   scenario by the ranking rule above so the best deployment choice is first.
3. `Candidates Excluded From Ranking`: include this table when any candidate
   failed, was skipped, or was ineligible due to measurement provenance,
   normalization or SLA evidence. This table records
   tried configs that were not selected. Keep each reason concrete enough to
   tell whether the candidate needs a retry, lower concurrency, a parameter fix,
   or no further action.
