# Serving Log Patterns for Memory Analysis

This document catalogs the log line patterns used by `capacity_analyzer.py` to extract memory data from LLM serving framework startup logs.

## Legacy SGLang Patterns

These examples remain parser fallbacks; use the current formats below for main.

### 1. Server Arguments

```
[timestamp] server_args=ServerArgs(model_path='...', tp_size=8, pp_size=1, mem_fraction_static=0.88, kv_cache_dtype='fp8_e4m3', ...)
```

Extracts: `model_path`, `tp_size`, `pp_size`, `dp_size`, `ep_size`, `mem_fraction_static`, `kv_cache_dtype`, `cuda_graph_max_bs`, `disable_radix_cache`, `page_size`, `swa_full_tokens_ratio`

### 2. Load Weight Begin

```
[2026-05-15 08:39:36 TP0] Load weight begin. avail mem=93.61 GB
```

Extracts: rank, avail_gb (free GPU memory before weight loading)

This is the baseline for all subsequent memory calculations:
- `framework_overhead = GPU_HBM - avail_before_weight`

### 3. Legacy Memory Profiling (not emitted by current main)

```
[2026-05-15 09:09:53 TP0] Memory profiling: available_gpu_memory=57.01 GB, total_gpu_memory=93.58 GB, mem_fraction_static=0.60, rest_memory=19.58 GB
```

Extracts: rank, available_gpu_memory, total_gpu_memory, mem_fraction_static, rest_memory

Key semantics:
- `total_gpu_memory`: historical reservation baseline, not post-weight free memory
- `available_gpu_memory`: currently free memory before allocating the KV pool
- For this example, `57.01 - 93.58 * (1 - 0.60) ≈ 19.58 GiB`.
  Current sizing also accounts for model-specific reservations and post-capture
  resizing; see [source contracts](../../../docs/upstream-source-contracts.md).
- `rest_memory`: actual memory reserved for KV pool (after subtracting framework buffers from `available_gpu_memory`)

### 4. SW KV Memory Calculation (SWA models)

```
[2026-05-15 09:09:53 TP0] DSv4 memory calculation: bytes_per_full_token=15955.85, available_bytes=19.58 GB, full_token=1317632
```

Extracts: rank, bytes_per_full_token, available_bytes_gb, full_token

Key semantics:
- `available_bytes` is the input budget in GiB, despite the upstream “GB” label.
- `bytes_per_full_token` is the size coefficient for growing the full-token pool.
  DSV4 subtracts fixed C128/C2/C4 state and SWA reservations first. It then
  rounds down to whole pages and removes pages if low-ratio KV padding or
  indexer rounding exceeds the remaining budget.
- `full_token` is the resulting count. Use the scheduler’s final
  `max_total_num_tokens` for concurrency. A sizing budget is an estimate for
  the breakdown when physical allocation logs are missing. [DSV4 sizing](https://github.com/sgl-project/sglang/blob/5bd6a3dd0c7dc0cfe5635fa03a727c4dc6a40f34/python/sglang/srt/model_executor/pool_configurator.py#L2032-L2098).

### 5. Memory Pool End

```
[2026-05-15 09:09:54 TP0] Memory pool end. avail mem=36.31 GB
```

Extracts: rank, avail_gb (free memory after KV pool allocation)

This marks the point where KV pool has been allocated. The difference from `load_weight_begin` gives:
- `weight + kv_pool = avail_before_weight - avail_after_pool`

### 6. CUDA Graph Capture End

```
[2026-05-15 08:40:32 TP0] Capture cuda graph end. Time elapsed: 54.61 s. mem usage=1.93 GB. avail mem=8.16 GB.
```

Extracts: rank, elapsed_s, mem_usage_gb, avail_gb

Key semantics:
- `mem_usage_gb`: CUDA graph memory consumption (graph buffers for all batch sizes)
- `avail_gb`: remaining free memory after CUDA graph capture

### 7. Final Token Capacity

```
[2026-05-15 08:40:32 TP0] max_total_num_tokens=3080960, chunked_prefill_size=8192, max_prefill_tokens=16384, max_running_requests=256, context_len=1048576, available_gpu_mem=8.16 GB
```

Extracts: max_total_num_tokens, chunked_prefill_size, max_prefill_tokens, max_running_requests, context_len, available_gpu_mem_gb

Key semantics:
- `max_total_num_tokens`: total token capacity across all requests (determines max concurrency)
- `max_running_requests`: scheduler limit on concurrent requests
- `context_len` bounds one sequence. Add prompt and requested output tokens. Totals above a known context length yield zero. Within that limit, estimate simultaneous resident requests with `min(max_total_num_tokens // tokens_per_request, max_running_requests)`. A sequence at the boundary can fit this size estimate. Actual input validation and output reservations depend on the runtime.

## Memory Decomposition Logic

### With Memory Profiling Line (newer sglang)

```
framework_overhead = GPU_HBM - avail_before_weight
model_weights      = avail_before_weight - memory_profiling.available_gpu_memory
kv_pool            = memory_profiling.rest_memory
cuda_graph         = cuda_graph_end.mem_usage
other              = nvidia_smi_used - sum(above)
```

### Without Memory Profiling Line (older sglang)

```
framework_overhead = GPU_HBM - avail_before_weight
weight + kv_pool   = avail_before_weight - avail_after_pool
kv_pool            = sw_kv_calc.available_bytes  (or inferred from other data)
model_weights      = (avail_before_weight - avail_after_pool) - kv_pool
cuda_graph         = cuda_graph_end.mem_usage
other              = nvidia_smi_used - sum(above)
```

### Qwen hybrid attention and recurrent state

In Qwen3-Next and Qwen3.5 on SGLang, one layer in every
`full_attention_interval` uses full attention. Its K/V grows with the number
of cached tokens. The remaining layers store convolution and recurrent state
in slots. The allocator can also log additional ReplaySSM or lossless verify
ring buffers. Count those bytes on the emitting rank once. If the ring is
visible but the base state or attention allocation is missing, the logged sum is
a physical lower bound. The report retains the sizing budget when it covers the
visible allocations and identifies which value it used in `reported_size_basis`.
[Layer selection](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/configs/qwen3_next.py#L259-L285)
· [Pool sizing](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/model_executor/pool_configurator.py#L328-L343)
· [Recurrent buffer accounting](https://github.com/sgl-project/sglang/blob/52dd39189390e7ec1ea0cef229a1eac27e11fe31/python/sglang/srt/mem_cache/memory_pool.py#L1172-L1228).

An archived Qwen3.5-122B-A10B-FP8 H200 run logged TP2, 15.00 GiB for K,
15.00 GiB for V and 26.97 GiB for recurrent state on each rank. Its 48-layer
config has 12 full-attention layers, two KV heads and a head dimension of 256.
Each rank stores one KV head in BF16, giving
`2 × 12 × 1 × 256 × 2 = 12,288` bytes of attention payload per token.
The 2,621,190 scheduler tokens account for 30.00 GiB at log precision.
The combined `memory_breakdown.kv_pool_gib` remains 56.97 GiB. Look under
`kv_pool` for the separate physical allocations. Pipeline stage boundaries,
decode context sharding, a missing interval, or an unresolved storage dtype
leave the rank-local payload estimate unknown.
[Checkpoint config](https://huggingface.co/Qwen/Qwen3.5-122B-A10B-FP8/blob/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9/config.json).

## nvidia-smi Output Format

Expected format (from `nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader`):

```
0, 89846 MiB, 7522 MiB
1, 89942 MiB, 7426 MiB
2, 89942 MiB, 7426 MiB
...
```

Use the selected rank’s used and free memory to recover its usable total. With an unrecognized GPU and only a pre-load free-memory reading, the total and pre-load framework overhead are unknown.

## vLLM Patterns

These patterns match the current vLLM V1 sources in
`vllm/v1/worker/gpu_worker.py`,
`vllm/v1/worker/gpu/model_runner.py`, and
`vllm/v1/core/kv_cache_utils.py`.

```text
Initial free memory: 79.20 GiB; Requested memory: 0.900000 (util), 72.00 GiB
Model loading took 14.50 GiB memory and 12.000000 seconds
Available KV cache memory: 52.25 GiB
Graph capturing finished in 8 secs, took 1.25 GiB
GPU KV cache size: 1,572,864 tokens
Maximum concurrency for 8,192 tokens per request: 192.00x
```

The analyzer records initial/requested memory, model-loading memory, available
KV-cache memory, CUDA-graph memory, the scope of the KV pools, equivalent
tokens at the configured model length, and vLLM's reported KV concurrency.
The JSON field `vllm.gpu_kv_cache_tokens` keeps its historical name. Read
`vllm.kv_capacity_scope` for the device or device-plus-host label. The GiB
measurements come from the GPU worker.

On a B300 vLLM run with a 512-token context, the cache held 3,334,144
equivalent tokens and the log printed `6512.00x`. The same startup's
`non-default args` contained both `max_num_seqs=4` and a `ProfilerConfig(...)`
object. The scheduler capped the estimate at four sequences. A 513-token
request exceeds this context.

Newer vLLM can log an explicit `max_num_active_seqs` as well. This sets the
RUNNING admission cap. Without an override, admission uses the runner's
`max_num_seqs`. If neither is logged, the report leaves the request limit
unknown. [Config and slot semantics](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/config/scheduler.py#L68-L80)
and [waiting queue admission](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/v1/core/sched/scheduler.py#L1120-L1129).

Current vLLM sums the whole blocks one full-length request needs across
device groups. If host-resident groups are present, the tighter of the two
pool limits determines capacity. Multiplying that ratio by the configured
model length gives the logged equivalent tokens. Dividing by a shorter
request length extrapolates across different block shapes. Measure the
actual workload for an attainable concurrency or throughput figure.
[KV group calculation](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/v1/core/kv_cache_utils.py#L1148-L1171)
and [capacity log](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/v1/core/kv_cache_utils.py#L1191-L1225).

vLLM and SGLang do not expose identical checkpoints. A missing vLLM field is
reported as unknown; the analyzer does not synthesize
`mem_fraction_static`, `cuda_graph_max_bs`, or SGLang memory-pool events.

### vLLM Memory Decomposition

```text
framework_overhead = GPU_HBM - initial_free_memory
model_weights      = model_loading_memory
kv_pool            = available_kv_cache_memory
cuda_graph         = graph_capture_memory
other              = nvidia_smi_used - sum(above)
```

Without `nvidia-smi`, the known fields are summed and the unreported residual
remains unknown rather than being assigned to a fabricated category.

## Current source formats — 2026-11-08

- Resolved config: `server_args={'model_path': '...', 'tp_size': 8, ...}`.
- Weight end: `Load weight end. elapsed=X s, type=<Cls>, avail mem=X GB, mem usage=X GB.`
- DSV4: `DSV4 memory calculation: unified=..., bytes_per_full_token=..., available_bytes=... GB, c128_state_fixed=... GB, c2_state_fixed=... GB, swa_fixed=... GB, swa_ring_fixed=... GB, c4_state_fixed=... GB, full_token=N`. Extract fields by name.
- KV pools: `[label] KV Cache is allocated. dtype: <dt>, #tokens: N, K size: X GB, V size: Y GB`, or `KV size: X GB`. Sum pools once per rank. `KV Cache VA upper bound` is not an allocation.
- Recurrent pools: `Mamba Cache is allocated. ... conv_state size: XGB, ssm_state size: YGB`; speculative variants also log intermediate SSM and physical conv-window buffers. Keep recurrent allocations separate from KV resizing.
- Graph capture: `Capture target|draft decode|verify|prefill CUDA graph end. elapsed=X s, mem usage=X GB, avail mem=X GB.` Sum phase/role captures per rank.
- Opt-in `SGLANG_ENABLE_POST_CAPTURE_KV_SIZING=1`: target `Post-capture KV sizing: KV cache allocated. ... KV size: X GB, avail mem=X GB` begins a new resize round. Add subsequent `Post-capture KV sizing: draft KV cache allocated. ... KV size: Y GB` lines for distinct DFlash-family backing owners on the same rank. A later target summary resets that rank's round. Do not overwrite the target with a draft value.
- Resized target/draft pools initially log `KV Cache VA upper bound`, not physical allocation. Regular allocation lines alongside them can belong to independent pools and must be retained. Recurrent state is separate. `Memory pool end` precedes final resizing.
- Final limits accept `chunked_prefill_size=-1` and `available_cpu_mem` on CPU.
- Prefix tags are optional, e.g. `[time]` on one GPU or `[time DP0 PP0 ATTN_CP0 MOE_DP0 TP0 EP0]`. Extract TP independently of tag order.

vLLM INFO exposes `Free memory on device (F/T GiB) on startup. Desired GPU memory utilization is (U, R GiB). Actual usage is C GiB for consumed memory (weights + non-torch), P GiB for peak activation, and G GiB for CUDAGraph memory. ... Current kv cache memory in use is K GiB.` Prefer T or measured `nvidia-smi` totals over marketing GB.
The explicit `kv_cache_memory_bytes` path instead logs reserved KV bytes and skips profiling. The old initial-free line requires DEBUG.

MLA stores one latent plus RoPE key: `layers * (kv_lora_rank + qk_rope_head_dim) * dtype_bytes` per GPU, with replicated latent. FP4 payload is 0.5 bytes/element, excluding scales, padding and packing overhead. DSV4 compressed pools require logged sizing, which includes physical page padding (#41091).

Evidence: [pool configurator](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/model_executor/pool_configurator.py),
[memory pools](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/mem_cache/memory_pool.py),
[graph setup](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/model_executor/model_runner_components/cuda_graph_setup.py),
[vLLM memory logs](https://github.com/vllm-project/vllm/blob/0c16eee3f1ff777298cc894c3eeb85f3880c6d6a/vllm/v1/worker/gpu_worker.py).

November resize evidence: [target/draft physical pool summaries](https://github.com/sgl-project/sglang/blob/c24285bde97c3e6424cd5d8cb35788889034d8ea/python/sglang/srt/model_executor/model_runner_components/kv_pool_runtime.py); [current vLLM GPU runner](https://github.com/vllm-project/vllm/blob/b022bb7a4873a47cdcdf474edf3bd499c221f40d/vllm/v1/worker/gpu/model_runner.py).

### Multiplexed SGLang workers

The scheduler logger includes active DP, PP, ATTN_CP, MOE_DP, TP and EP
coordinates and can end in a process ID. Several stages can each print
`Load weight end` with TP0. Each line measures its own worker. Select all
coordinates shown inside the brackets with `--sglang-worker`, excluding the
timestamp and PID. The scheduler emits `max_total_num_tokens` at TP0. Use
the same DP replica and pipeline stage for the group limit.
[Worker prefix](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/managers/scheduler.py#L7938-L7965) ·
[Scheduler capacity log](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/managers/scheduler.py#L1433-L1447)

### Qwen4 GDN and QSA pools

The released Qwen4-35B-A3B-FP8 config lists 30 GDN and 10 QSA target layers.
Use the explicit `layer_types` sequence when present. The QSA indexer budget
is 2048 tokens, or 512 complete blocks at a compression ratio of four. This
limits the selection width. The model still stores full K/V for those ten
layers and separate state for the GDN layers. [Checkpoint config](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c/config.json) · [Layer mapping](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/configs/qwen4_exp.py#L87-L99) · [QSA profile](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/layers/attention/qsa/config.py)

One B300 eager run reported 100.18 GiB of packed main K/V and 95.17 GiB
of recurrent state. The later QSA line identified FP8 compressed index keys
and a BF16 pending ring. The 195.35 GiB sum is a lower bound on pool memory.
The log permits up to 18,676,160 pooled tokens, four concurrent requests,
and 4,096 tokens per request. A later NEXTN run on the same GPU answered
`MARIGOLD` for a 2,454-token prompt and a 2,451-token follow-up sharing its
prefix. Both prompts exceeded the 2,048-token indexer budget. The follow-up
prefill logged 2,432 cached tokens and 19 new tokens. These measurements cover
response correctness and prefix reuse for this pair. [QSA index allocation and accounting](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/mem_cache/qsa_kv_pool.py)
