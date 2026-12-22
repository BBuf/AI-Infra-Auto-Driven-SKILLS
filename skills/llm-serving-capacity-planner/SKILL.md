---
name: llm-serving-capacity-planner
description: "Parse SGLang/vLLM startup logs to explain GPU memory use and request capacity. Use for KV cache budget, mem-fraction-static comparisons, OOM triage, and max-concurrency estimates."
---

# LLM Serving Capacity Planner

## Overview

Use this when a serving log has enough memory lines to explain where GPU HBM
went. The analyzer reads SGLang/vLLM startup logs, extracts weight load, KV
pool, CUDA graph, framework overhead, and token-capacity lines, then estimates
concurrent requests for common token lengths.

For DeepSeek-V4.1, read the
[KV layout and page-allocation contract](../llm-torch-profiler-analysis/references/fuse-overlap-catalog.md#paged-kv-storage-contract)
before using 528 B/288 B in an estimate. These are per-stored-token payload and
scale sizes, not allocation after page padding or total model KV bytes. Verify
actual pool layout, compression ratios and sharing from the pinned source and logs.

For Qwen4, supply the checkpoint config to count target QSA and GDN layers.
Report the main K/V allocation, compressed indexer dtype, pending-ring dtype
and recurrent state separately. Use the scheduler's resolved token and request
limits for admission. See the [Qwen4 pool example](references/log-patterns.md#qwen4-gdn-and-qsa-pools).

## Inputs

Before running analysis, collect or verify these inputs:

| Item | Why it matters | How to obtain | Default if user skips |
|---|---|---|---|
| Log file path | Primary input; all memory data comes from here | Ask user for the serving startup log | — (required) |
| GPU type | Determines total HBM for decomposition validation | Ask user or infer from log | Auto-detected from log if possible |
| nvidia-smi output | Provides per-rank actual memory for cross-validation | Capture with `nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader > smi.txt` | — (optional, but recommended) |
| Model config.json | Enables theoretical KV cache byte calculation and replication factor analysis | Ask user for the model's config.json path | — (optional, log data used instead) |
| Request token length | Determines concurrency estimate denominator | Ask user | 4096, 6144, 8192 |

## Workflow

### Step 1: Collect the serving log

The user should provide the startup log from an SGLang or vLLM serving instance. Key log lines that the analyzer needs:

- `Load weight begin. avail mem=XX GB`
- `server_args={'model_path': '...', 'tp_size': 8, ...}` (resolved parameters)
- `Load weight end. ... avail mem=X GB, mem usage=X GB.` (weight footprint)
- `DSV4 memory calculation: ... bytes_per_full_token=X, available_bytes=X GB, ... full_token=N`
- `[label] KV Cache is allocated. dtype: ..., #tokens: N, K size: X GB, V size: Y GB` (or `KV size`)
- `Mamba Cache is allocated. ... conv_state size: X GB, ssm_state size: Y GB`
- `Memory pool end. avail mem=XX GB`
- `Capture target|draft decode|verify|prefill CUDA graph end. elapsed=X s, mem usage=X GB, avail mem=X GB.`
- `Post-capture KV sizing: KV cache allocated. ... KV size: X GB, avail mem=X GB` (opt-in)
- `max_total_num_tokens=XX, ... chunked_prefill_size=-1|N, ... available_gpu_mem=XX GB`

Legacy `ServerArgs(...)`, `Memory profiling:` and `Capture cuda graph end.`
remain accepted for older/private branch logs; they are not current main emitters.

For SGLang, the analyzer selects the log segment beginning with the last
untagged, service-level `server_args=ServerArgs(...)` or `server_args={...}`
line before choosing a worker. It retains all worker records in that segment.
Multiple PIDs for the same worker's memory events make the boundary ambiguous:
the analyzer stops and asks for a separately captured latest-startup log. If no
service-level marker is present, it reports that the boundary cannot be verified.
Missing or truncated markers and interleaved logs can still prevent automatic
identification; capture the latest startup separately when in doubt. vLLM logs
are not automatically segmented.

Missing SGLang memory fields appear as `N/A` in text and `null` in JSON.
Without an `nvidia-smi` measurement, total usage and the residual are unknown.
If known logged categories exceed the measured use by more than 0.05 GiB, the
report warns about inconsistent evidence and shows the residual as unknown.
Different sampling times, overlapping categories, or parsing errors can cause
such discrepancies; the warning alone does not establish their cause.

Current vLLM V1 logs instead expose:

- `Initial free memory: ...; Requested memory: ...` (DEBUG only)
- `Model loading took ... GiB`
- `Available KV cache memory: ... GiB`
- `Graph capturing finished ... took ... GiB`
- `<device> KV cache size: ... tokens, Maximum concurrency for ... tokens per request: ...x` (HiSparse can report `<device> + host`)
- `Free memory on device (F/T GiB) ... Current kv cache memory in use is K GiB` (INFO)
- `CUDA graph pool memory: A GiB (actual), E GiB (estimated), ...`
- `Initial free memory X GiB, reserved Y GiB memory for KV Cache ...` (explicit KV bytes)
- `Maximum concurrency for ... tokens per request: ...x`

If the log is from a running instance, capture it by redirecting stdout/stderr to a file at launch time.

### Step 2: Optionally capture nvidia-smi data

For per-rank memory comparison:

```bash
docker exec <container> nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader > smi.txt
```

### Step 3: Run the analyzer

```bash
python3 skills/llm-serving-capacity-planner/scripts/capacity_analyzer.py \
  --log-file /path/to/sglang.log \
  --nvidia-smi-file /path/to/smi.txt \
  --gpu h200 \
  --config-json /path/to/config.json
```

For JSON output (automation):

```bash
python3 skills/llm-serving-capacity-planner/scripts/capacity_analyzer.py \
  --log-file /path/to/sglang.log \
  --format json
```

### Step 4: Review and interpret results

The analyzer prints:

1. **Memory breakdown table**: each category (weights, KV pool, CUDA graph, framework, other) with GiB, MiB, percentage, and derivation
2. **Per-rank comparison**: nvidia-smi data across all TP ranks
3. **KV pool detail**: pool configuration, KV dtype, replication factor, per-token byte calculation
4. **Concurrency estimate**: max concurrent requests for different token lengths
5. **Tuning notes**: configuration changes that may increase capacity

For vLLM, the report also includes a `vLLM Startup Evidence` section. Values
such as `6512.00x` describe KV capacity at the logged model length. A server
started with `max_num_seqs=4` can still run at most four sequences at once.
On vLLM versions with `max_num_active_seqs`, that setting can further limit
admission while retaining a larger runner slot count.
Use prompt plus generated tokens for `--request-tokens`. Totals above the
logged context length return zero with `reason: exceeds_context_length` in
JSON. When the scheduler cap is absent, report the KV-based estimate and
mark the request limit unknown. For hybrid pools, shorter-length estimates
also depend on block rounding and the mix of KV groups. See the
[log formats and calculations](references/log-patterns.md#vllm-patterns).

## When To Use It

- After launching an LLM serving instance, to understand how GPU memory is distributed
- When comparing different `--mem-fraction-static` values and their impact on KV pool capacity
- When planning deployment capacity: how many concurrent requests can a given GPU configuration support
- When investigating OOM issues: identifying which memory category is consuming the most
- When evaluating whether fp8 KV cache or EP can improve concurrency

## Key Concepts

### mem-fraction-static

The inspected SGLang source reserves runtime headroom from **pre-model-load
free memory**: `headroom = pre_model_load_memory * (1 - mem_fraction_static)`.
The KV budget starts from currently free memory minus this headroom and other
model-specific reservations. For a startup failure, current SGLang reports
a lower bound of
`1 - (free_after_load - multimodal_reserve - draft_ring) / pre_load_free`.
The ring reservation applies to eligible DFlash drafts.
Read the separate activation/Mamba reserves and final pool count before
using the bound for capacity. [Upstream sizing](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/mem_cache/kv_cache_configurator.py#L3428-L3506).
Post-capture sizing may update target and eligible DFlash-family draft pools
in one round. Sum target plus distinct draft-owner summaries per rank; a new
target summary resets the round. VA upper bounds reserve address space rather
than physical bytes. Keep independent pools and recurrent state separate.
Use final logged capacity and
rank-local evidence; see [source contracts](../../docs/upstream-source-contracts.md).

The default is auto-resolved from the hardware and configuration. Read the
resolved value from `server_args={...}`. A lower value increases runtime
headroom at the cost of KV capacity. Do not infer 0.88 when it is absent.

For deployments actually using FlashInfer's Cake MoE all-reduce with an omitted
all-reduce output, account separately for its live and retired scratch sinks.
They grow geometrically and retain addresses used by CUDA graphs; they are not
KV cache or necessarily reclaimable when a request ends. Startup KV logs alone
cannot identify this allocation history. The address-retention behavior was
introduced in [FlashInfer #5894](https://github.com/flashinfer-ai/flashinfer/pull/5894).

### KV Head Replication

For standard GQA/MHA, each rank stores `max(1, num_key_value_heads // tp_size)` KV heads. When TP exceeds the head count, each head is replicated across a subgroup of ranks, not the whole head set on every rank. For `kv_heads=4, tp=8`, each rank stores one head; for `kv_heads=1, tp=8`, all eight ranks store that single head. MLA stores a replicated latent plus RoPE key instead. The theoretical calculation assumes all configured layers reside on the rank; use rank-local layer counts for pipeline parallelism.

For an SGLang cold-request estimate, each request occupies a whole number of KV pages. A 65-token request on a 64-token page allocator reserves 128 token slots. Compare the padded token bound with the scheduler cap. Prefix sharing depends on the actual workload.

For an interleaved SGLang launch, use `--sglang-worker 'PP1 TP0'` or the
complete printed coordinates (for example `'DP1 PP0 TP2 EP2'`). The tool
lists candidates if the same TP number appears in more than one worker.
Scheduler capacity comes from TP0 of the selected pipeline stage and replica.
Pass `--gpu-index` with the physical index from your placement map when
joining this worker to an `nvidia-smi` snapshot. Analyze each launch separately
if the same coordinates are reused after a restart.

For multiplexed vLLM logs, use `--target-rank` to select the tensor-parallel worker. If several workers share a TP rank, pass its complete prefix with `--vllm-worker Worker_DP1_TP0`. The engine reports scheduler capacity for the group.

For Qwen3-Next and Qwen3.5, only the full-attention layers store token-wise
K/V. Report them separately from the Gated DeltaNet recurrent state. Use the
rank's allocator dtype when the launch requests `auto`. For example, a TP2
Qwen3.5-122B-A10B-FP8 run stored BF16 K/V. Use its final scheduler limits
for admission estimates. See the [worked example](references/log-patterns.md#qwen-hybrid-attention-and-recurrent-state).

### SWA (Sliding Window Attention) Compression

Models like DeepSeek-V4 use CSA (Compressed Sliding Attention) and HCA
(Hierarchical Context Attention) with sliding windows. This reduces per-token
KV cache bytes compared to the theoretical full-attention calculation. The logged `bytes_per_full_token` accounts for this compression.
Use the
logged `full_token` after fixed pools and page padding. Dividing the input
budget by the coefficient alone overestimates capacity when these costs apply.

## Reporting Checklist

Include:

1. **Serving configuration**: model, GPU, TP/PP/EP, mem-fraction-static, kv-cache-dtype
2. **Memory breakdown table**: category / GiB / MiB / percentage / derivation source
3. **Per-rank nvidia-smi comparison**: used and free memory per TP rank
4. **KV pool detail**: pool size, bytes_per_full_token, KV dtype, replication factor, theoretical per-token KV calculation (when config.json provided)
5. **Concurrency estimate table**: request token length / token-limit / request-limit / max concurrent
6. **Tuning notes** based on free memory and configuration

## 2026-08-23 Runtime Notes

SGLang `v0.5.18` consolidates compiled-kernel caches under `SGLANG_CACHE_DIR`.
The first launch after an upgrade can look like extra "other" memory and a
longer startup because Triton / FlashInfer / DeepGEMM / Inductor recompile
once. Overlapped checkpoint staging (`--startup-weight-load-mode overlap`)
also changes the startup memory curve: weight pages and CUDA-graph capture
can overlap, so do not treat a shorter load-weight interval as a smaller
weight footprint.

## Known Limitations

| Limitation | Detail | Workaround |
|---|---|---|
| Framework-specific checkpoints | SGLang and vLLM expose different memory checkpoints, so some fields are not comparable one-to-one | Report unknown fields and compare only shared, explicit evidence |
| SWA compression models | Per-token KV bytes cannot be independently calculated from model config for CSA/HCA attention — the framework's internal SWA window parameters are needed | Use `bytes_per_full_token` from the log directly |
| DeepGEMM JIT memory | The analyzer categorizes DeepGEMM JIT compilation memory as "other" because it is not explicitly reported in the log | Compare with nvidia-smi total for accurate accounting |
| PP (Pipeline Parallelism) | Memory decomposition is per-rank; PP configurations may have uneven memory across stages | Select the full worker coordinates or separate logs by stage before calculating a breakdown |
| MoE expert buffer | Some frameworks allocate additional buffers for expert routing that are not separately reported | Included in "model weights" or "other" depending on when allocated |

## References

- `references/log-patterns.md`: log line patterns and their semantics for memory analysis.
- `references/gpu-specs.json`: GPU HBM specifications for `h20`, `h100`, `h200`, and `b200` aliases.
- `scripts/capacity_analyzer.py`: the core analysis script.

## Memory capacity sources

The bundled hardware table records vendor GB maxima, not usable GiB. Prefer
`nvidia-smi` used+free or vLLM's logged total. B200 retains the DGX 180GB SKU;
other Blackwell SKUs may differ. DGX Spark's 128GB is unified system memory,
not dedicated HBM. L20 is the official 48GB SKU; do not infer a capacity for
`l20n` from the name. GB200 records the physical 192GB package maximum; its deployed SKU and
custom SKUs require measured totals. Official
source URLs are stored with each newly added hardware entry.

### Explain a drop in concurrency

For independent cold requests, separate useful tokens from reserved page tails and unallocated slots.
With 257 KV slots, a 64-slot page and an eight-request limit, 64-token requests fit four times.
At 65 tokens, each request reserves 128 slots. Two fit, with 130 useful tokens,
126 padding slots and one unallocated slot. Raising the scheduler cap cannot help this case.
At a two-request limit and 64 tokens each, 129 slots remain unallocated. Check the
scheduler cap before considering more memory.

Use `binding_constraint` in JSON to distinguish those cases, a tie, or a context
rejection. `kv_upper_bound` means the request cap was unavailable. Without a logged
page size the estimate uses one slot per token. These are capacity estimates for
equal lengths, without prefix reuse, and do not predict achieved throughput.
