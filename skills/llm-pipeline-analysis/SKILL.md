---
name: llm-pipeline-analysis
description: "Inspect LLM torch profiler traces at forward-pass, layer, and kernel level. Use when you need layer timings, anchor-kernel boundaries, representative kernel flows, or Perfetto time ranges."
---

# LLM Pipeline Analysis

## Overview

Use this when a whole-trace profiler summary is too coarse. The scripts read a
Chrome-trace JSON file, find layer-boundary anchor kernels, group kernels into
forward passes and layers, and print timing tables you can use for Perfetto
navigation or detailed timing analysis.

## When To Use It

- when you need to know **which layers** contribute most
- when the model has alternating layer types (e.g. models with
  `compress_ratios` like DeepSeek-V4 NSA, or hybrid GDN/GQA stacks such as
  Qwen3.8-27B)
- when you need to compare cold-start vs steady-state forward passes
- when you need to navigate to a specific layer in Perfetto UI
- when you need to select representative layers for deep-dive analysis

## Verify inputs from artifacts

Resolve model config, phase, rank/device and TP/EP/DP from the run manifest,
server arguments and trace. Ask only for missing information that changes the
analysis. `TP-0` identifies a rank, not TP world size; do not default an unknown
run to TP8/EP8 or decode BS1. Speculative request BS and target-verify M differ.
If no config is available, use an explicit profile and verified layer count.

## Model Profiles

Scripts use **ModelProfile** to determine layer boundary detection and kernel
classification. Profiles are auto-inferred from `config.json` or selected
via `--profile`:

| Profile | Anchor kernel | Blocks/layer | Auto-infer condition |
|---|---|---|---|
| `dsv4_csa_hca` | `mhc_pre_big_fuse` | 2 | DeepSeek-V4 or compression fallback |
| `dsv41` | explicit verified anchor | 1 (override for sublayers) | V4.1 text/wrapper identity or KV-source layers |
| `dsv3_mla` | explicit backend anchor or residual boundary | backend-dependent | homogeneous MLA after identity dispatch |
| `mla_dsa` | verified residual boundary | 2 | GLM-5/5.2/5.3, V3.2, DSA MLA |
| `kimi_k3` | explicit `attn_res_fused` (SGLang) / `attn_res_fwd_online_v2_kernel` (vLLM) | 2 + one output aggregation/pass | K3 / Kimi linear with attention residual |
| `glm5_next` | `mhc_pre_big_fuse` | 2 | GLM-5.3-Flash |
| `hy_v4` | explicit `ihc_pre_stage2` on Triton fallback | 2 | Hy4 (hpc symbol requires trace check) |
| `qwen4_exp` | SGLang grouped HC read and two HC combines on the verified eager path | 2 | Qwen4-35B-A3B or Qwen3.8-Flash-Next. Other layouts need an explicit boundary |
| `nemotron_h` | explicit residual norm | 1 | one Mamba/attention/MoE block per config layer |
| `longcat_flash` | explicit residual boundary | 4 | LongCat-Flash architecture |
| `gemma4` | explicit `_gemma_qkv_rmsnorm_kernel` (SGLang CUDA) | 1 | Gemma4 text/wrapper identity |
| `generic_addnorm` | verified fused-add RMSNorm or allreduce fusion | 2 | other configured models |
| `generic` | explicit anchor; residual candidates only | 1, or 2 for residual candidates | config-less fallback |

Nested `text_config`, `language_config` and `llm_config` are flattened before
inference. Model identity takes priority over `kv_lora_rank`: K3, GLM-5 Next,
Hy4, dots3 and LongCat must not be treated as homogeneous V3 MLA.
Read layer count from config: V4 Flash has 43 layers, Pro 61, V4.1 40.
These anchor families are source-verified for SGLang/vLLM, with backend and
phase caveats; TensorRT-LLM/TokenSpeed cadence requires separate trace evidence.

## Prerequisites

- A `torch.profiler` trace in Chrome-trace JSON format (`.json` or `.json.gz`)
- The model's `config.json` (for profile inference, `compress_ratios`, etc.)
- The trace must contain a recognizable layer-boundary anchor kernel
  (auto-detected from the profile, or specified via `--anchor-kernel`)

## Layer Boundary Detection

The scripts use an anchor kernel as a layer-boundary marker. The anchor and
layer structure are determined by the active **ModelProfile**.

Find the model's residual kind at its stage boundary first. SGLang declares
attention/FFN boundaries through `python/sglang/srt/layers/layer_boundary/factories.py`
(add-norm, gated, iHC, mHC, post-norm and stream). Backend dispatch determines
the visible boundary kernel.

V4 currently starts each half at `mhc_pre_big_fuse*`: attention-pre then
FFN-pre, two anchors per layer. Fused post+pre removes `mhc_post_tilelang`
for small-token SGLang traces; retain that old anchor only for verified unfused
traces or the >32-token path. V4.1 uses previous-sublayer pre-mix, which cannot
reuse V4's fused-post-pre formula. Its current `deepseek_v4_mhc.py` dispatch
still carries fused post/combine/norm/quant across eligible boundaries; opt-in
Mega mHC prefill also produces the next coefficients. Engram seams and row
selection can invalidate cached inputs. It always needs explicit anchor
and cadence evidence; a vanished stats/norm launch is not a missing layer.
See the [current boundary matrix](../llm-torch-profiler-analysis/references/fuse-overlap-catalog.md#residual-mixing-and-collective-epilogues).
FlashMLA's `flash_fwd_mla_combine` depends on backend and split count; SM100
SGLang V3 defaults to TRT-LLM MLA, while DSA models use DSA.

All scripts accept `--blocks-per-layer K --anchor-offset I --pid PID --device D`.
`I` is a verified first-layer anchor in the selected GPU, not inferred from
counts. Mixed ranks/devices and a count residue modulo `N*K` are rejected.
A divisible count is necessary but insufficient: separate target/draft phases,
MTP/DSPARK passes and TBO microbatches first. For a phase-filtered K3 worker with a verified repeated post-stack boundary,
supply the observed `--anchor-kernel`, `--blocks-per-layer 2` and
`--extra-anchors-per-pass 1`. The first extra match ends the final decoder
layer. All three analyzers preserve the original kernel indices and exclude
logits, sampling and inter-pass work. One H200 CUDA Graph norm
signature occurred 187 times per DECODE step for a 93-layer target. Recheck
the symbol and its cadence on the actual backend.
[SGLang K3 layer and output aggregation](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/models/kimi_k3.py). For substring anchors, the final interval reaches the end of the selected GPU kernels. Verify that the resulting interval covers the intended layer. Each wall span runs from the first included GPU launch to the latest completion among its kernels. Concurrent streams can overlap adjacent spans.

For a direct Llama checkpoint, all three scripts recognize the SGLang
`sglang::rmsnorm_kernel` mode sequence. The first input norm is plain (0), then
each remaining sublayer starts with fused add-norm (1). The last fused norm
belongs to the model output. Supply the checkpoint config and select a single
rank containing the full stack. The analyzer starts at the plain norm, excludes
the final norm and any token sampling, and validates this cadence for every
pass. Splitting on mode 1 alone shifts the attention and FFN halves by one.
[SGLang layer stages](https://github.com/sgl-project/sglang/blob/32e022c79f5d6bb8e0267781dd52f13e18b65dd4/python/sglang/srt/models/llama.py#L412-L426),
[final norm](https://github.com/sgl-project/sglang/blob/32e022c79f5d6bb8e0267781dd52f13e18b65dd4/python/sglang/srt/models/llama.py#L498-L513),
[CUDA norm modes](https://github.com/sgl-project/sglang/blob/32e022c79f5d6bb8e0267781dd52f13e18b65dd4/python/sglang/kernels/jit/csrc/elementwise/rmsnorm.cuh#L20-L27).

The B300 MiniCPM5-1B capture used 24 Llama layers, TP1 and eager execution.
The stage annotation identified one 30-token EXTEND and three single-request
DECODE steps. Each of the 96 layer intervals contained one paged GQA attention
kernel and one RoPE launch. Read stage annotations and the capture settings to
distinguish prefill, decode and warm-up. The decoder GPU span covers only the
selected stack, while a step annotation can also cover embedding, logits and
other work. [MiniCPM5-1B checkpoint config](https://huggingface.co/openbmb/MiniCPM5-1B/blob/ac83f813ba7da263c51a9f3ec37c2072597e54af/config.json).

For a direct Qwen2 text checkpoint with native vLLM CUDA norms, the analyzer
starts L0 at `vllm::rms_norm_kernel`. Its first `fused_add_rms_norm_kernel`
starts the FFN. The last fused norm closes the stack before logits and
sampling. This sequence was checked on a Qwen2.5-0.5B-Instruct eager trace
from vLLM 0.34.0. Newer versions can route the checkpoint through Transformers.
Check the observed symbols and cadence for each pass.
[Qwen2 decoder norms](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/qwen2.py#L307-L322)
· [Current registry at inspection](https://github.com/vllm-project/vllm/blob/46996afaef52b75cc74132d197b55ecf4899395b/vllm/model_executor/models/registry.py#L831-L832).

For compiled vLLM traces, norms can lower to Inductor kernels. Capture a short
mapping trace with explicit norm custom ops or eager execution and verify an
attention/backend anchor on the actual measured trace. [vLLM Llama residual path](https://github.com/vllm-project/vllm/blob/d83ffa9bd374e69ce77d5767480d5c2f77085ecb/vllm/model_executor/models/llama.py#L319-L330).

Source audit 2026-10-05: [SGLang V4 dispatch](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/models/deepseek_v4.py),
[mHC kernels](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/kernels/ops/layernorm/mhc.py),
[vLLM mHC dispatch](https://github.com/vllm-project/vllm/blob/0c16eee3f1ff777298cc894c3eeb85f3880c6d6a/vllm/model_executor/kernels/mhc/tilelang.py).

## Scripts

### 1. `layer_timeline_analyzer.py` — Per-layer timeline and cluster stats

```bash
# Show all recorded forward passes
python3 scripts/layer_timeline_analyzer.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json \
  --show-all-passes

# Detailed per-layer breakdown for a specific forward pass
python3 scripts/layer_timeline_analyzer.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json \
  --fwd-pass 5

# Auto-select the first relatively stable pass window
python3 scripts/layer_timeline_analyzer.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json
```

The script prints:
- Per-layer wall-clock time, sum-duration, and category breakdown (MLA, MoE, GEMM, NCCL, MHC, Hadamard)
- Layer cluster statistics grouped by type (CSA_C4, HCA_C128, HASH, etc.)
- All-passes summary showing the first captured pass and subsequent layer-0 timing changes

Automatic steady-state selection requires two consecutive layer-0 timing
changes within 5%. It does not use an absolute latency threshold, so the same
rule works across model sizes and accelerators. If no stable window exists,
choose `--fwd-pass` explicitly.

### 2. `layer_kernel_breakdown.py` — Per-layer kernel detail and compute flow

```bash
# Single layer kernel dump
python3 scripts/layer_kernel_breakdown.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json \
  --fwd-pass 5 --layer 3

# Compute flow format (with model architecture summary and category column)
python3 scripts/layer_kernel_breakdown.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json \
  --fwd-pass 5 --layer 3 --format compute-flow

# JSON export
python3 scripts/layer_kernel_breakdown.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json \
  --fwd-pass 5 --layer 3 --format json

# Compare two layers side-by-side
python3 scripts/layer_kernel_breakdown.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json \
  --fwd-pass 5 --layer 2 --compare-layer 3
```

Output formats:
- `--format text` (default): grouped summary + top hot kernels ranked by duration, with simplified names and percentages
- `--format compute-flow`: model architecture summary + per-kernel hotness table with `Category`, `%`, and `ts_rel(ms)` columns
- `--format json`: one machine-readable JSON document ranked by duration; with
  `--compare-layer`, it contains `primary`, `comparison`, and `kernel_diff`
- Kernel diff when comparing two layers (unique kernels in each)

### 3. `perfetto_time_mapper.py` — Perfetto UI time navigation

```bash
# Show all forward pass time ranges in Perfetto
python3 scripts/perfetto_time_mapper.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json

# Layer-level time ranges for a specific forward pass
python3 scripts/perfetto_time_mapper.py \
  --trace /path/to/TP-0.trace.json.gz \
  --config /path/to/config.json \
  --fwd-pass 5 --layers 2,3,38,42
```

The script prints:
- Forward pass time ranges in Perfetto-relative seconds to microsecond precision
- Per-layer start/end times with compress_ratio labels

## Workflow

### Step 1: Identify steady-state forward pass

```bash
python3 scripts/layer_timeline_analyzer.py \
  --trace $TRACE --config $CONFIG --show-all-passes
```

Read the "all-passes" table. Establish warm-up history and token counts from the workload or trace annotations. The first captured pass may already be warm.
Use the first relative-stability window selected by the script, or choose a
pass explicitly when timings continue to change.

### Step 2: Per-layer breakdown on steady-state pass

```bash
python3 scripts/layer_timeline_analyzer.py \
  --trace $TRACE --config $CONFIG --fwd-pass 5
```

Identify:
- Which layer type dominates (CSA_C4 vs HCA_C128 vs HASH)
- The MLA / MoE / GEMM / NCCL proportion per layer type
- Which layer type is the best next target

### Step 3: Compute flow for representative layer(s)

Select 1-2 representative layers (one per bottleneck type), then:

```bash
# Human-readable compute flow table
python3 scripts/layer_kernel_breakdown.py \
  --trace $TRACE --config $CONFIG \
  --fwd-pass 5 --layer 3 --format compute-flow

# JSON export
python3 scripts/layer_kernel_breakdown.py \
  --trace $TRACE --config $CONFIG \
  --fwd-pass 5 --layer 3 --format json > /tmp/layer3_detail.json
```

The `--format compute-flow` output includes:
- Model architecture summary at the top
- Per-kernel hotness table with `# | Half | Category | Simplified Name | dur(us) | % | ts_rel(ms) | Input Dims`
- Rows are ranked by `dur(us)` descending by default; use `ts_rel(ms)` to jump back to the kernel's trace location.

### Step 4: Compare layer types (optional)

```bash
python3 scripts/layer_kernel_breakdown.py \
  --trace $TRACE --config $CONFIG \
  --fwd-pass 5 --layer 2 --compare-layer 3
```

This shows the exact kernel difference between the two layer types.

### Step 5: Navigate in Perfetto UI (optional)

```bash
python3 scripts/perfetto_time_mapper.py \
  --trace $TRACE --config $CONFIG \
  --fwd-pass 5 --layers 2,3,38,42
```

Use the printed time ranges to navigate directly in Perfetto.

## Layer Type Classification

With a complete matching text config, Qwen4 tables identify GDN, QSA or GQA and
add PLE on the configured layers. Gemma 4 tables identify sliding/global
attention and the suffix that reuses earlier KV. The JSON breakdown exposes
these architecture labels as `metadata.config_layer_role`. Verify the actual
kernel backend and layer boundaries against the trace.

The scripts classify layers based on `config.json` fields:

| Config field | Value | Layer Type | Description |
|---|---|---|---|
| `compress_ratios[i]` | 0 | SWA_ONLY | window-only attention, no compressor/indexer |
| `compress_ratios[i]` | 4 | CSA_C4 | compressor + lightning indexer (Hadamard/paged-MQA/top-k) + sparse attention |
| `compress_ratios[i]` | 128 | HCA_C128 | compressor + all compressed rows and window; no indexer |
| `compress_ratios[i]` | 2 / 1 | V41_C2 / V41_C1 | source-layer compressor/indexer; other layers share KV/index |
| `i < num_hash_layers` | — | +HASH | hash routing in the FIRST N layers, composable with FIRST/FINAL |
| `i == 0 / N-1` | — | +FIRST / +FINAL | positional flags, never replace attention/routing work |

V4 Flash/Pro hash-route L0–2. V4.1 has no hash layers; its KV source layers
are `[2,8,14,20]`, index sources `[2,8,14,20,24,28,32,36]`, candidate source
20, and Engram layers `[1,14]`. Use these role fields when choosing representative
layers. Pro starts with ratio-128 layers; do not assume its first two are SWA.
K3's KDA layer ids are 1-indexed, whereas GLM-5 Next uses 0-indexed KDA ids.

The B300 SGLang Qwen4-35B-A3B-FP8 eager path starts at the first HC grouped
norm, after the input streams are widened. Each attention and FFN half ends
with its HC combine. The script checks GDN/QSA dispatch per layer, three
additional grouped norms in the PLE attention half, and a final post-stack
reader before accepting a pass. One 32-token extend and two single-token
decode passes each yielded 40 layers, 80 combines, and 84 grouped norms.
Use the raw checkpoint config with the three pipeline scripts. A changed
kernel layout requires an independently verified anchor.
[Qwen4 layer boundaries](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/models/qwen4_exp.py)

## Kernel Categories

Kernels are classified by the active ModelProfile's rules. Categories marked
with (DSv4) are specific to the `dsv4_csa_hca` profile; all profiles include
the universal categories.

| Category | Match Pattern | Profile | Typical Share (DSv4) |
|---|---|---|---|
| ★ MLA Attention | `flash_fwd_splitkv_mla` | DSv4, DSv3 | 21-33% |
| ★ MoE Fused | `fused_moe_kernel` | DSv4, DSv3 | 11-17% |
| ● NCCL AllReduce | case-insensitive `allreduce`, `all_reduce`, `cross_device_reduce`, `reduce_scatter`, NCCL/Lamport | universal | 5-8% |
| GEMM fp8 | `deep_gemm` | universal | 12-25% |
| GEMM bf16 | `nvjet` | universal | 11-13% |
| Hadamard Xform | `hadamard` | DSv4 | 0-2.4% |
| Indexer Cache | `indexer` | DSv4 | 0-0.1% |
| Paged MQA | `paged_mqa_logits` | DSv4 | 0-1.8% |
| MHC | `mhc_pre_gemm_sqrsum`, `mhc_pre_big_fuse`, `mhc_post_tilelang` | DSv4 | 10-15% |
| C4/C128 Prefill | `c4_prefill`, `c128_prefill` | DSv4 | 0-0.3% |
| RMSNorm | case-insensitive `rms_?norm`, `layernorm` | universal | 1-2% |
| FP8 Quant | `quant`, `Quant` | universal | 1-2% |
| TopK | `topk` | universal | 0-0.7% |
| RoPE | `deepseek_rope`, `fused_norm_rope` | DSv4, DSv3 | 1-2% |
| Activation | `silu_mul_clamp`, `act_and_mul` | universal | 0-0.5% |
| Other | — | universal | 2-5% |

## Reporting Checklist

Include:

1. **Trace metadata**: trace path, model config path, GPU type, TP/EP
2. **Model Architecture Summary** (from `config.json`):
   - model name, num_layers, hidden_size, num_attention_heads, num_key_value_heads, head_dim
   - Attention type (e.g. csa_hca), Q/O LoRA ranks
   - MoE config: num_experts, topk, num_shared_experts, intermediate_size
   - MHC config (if applicable)
   - NSA config (if applicable): index_n_heads, index_head_dim, index_topk, qk_rope_head_dim, sliding_window
   - compress_ratios distribution (how many CSA_C4 / HCA_C128 / SWA_ONLY / HASH layers)
3. **Per-batch forward passes summary table** (from `layer_timeline_analyzer.py --show-all-passes`):
   - Columns: Fwd#, Start(s), End(s), Duration(ms), Avg Layer(ms), First Layer(ms), Notes
   - Report warm-up status when the capture records it
4. **Chosen forward pass**: index, stage and rationale
5. **Per-layer wall-clock and sum-duration table** (from `layer_timeline_analyzer.py --fwd-pass N`):
   - Columns: L, c_r, Type, Wall(ms), SumDur(ms), MLA, MoE, GEMM, NCCL, MHC, Hadam, AR#, K#
   - Each row is one layer, with layer type label
6. **Layer cluster statistics table** grouped by type:
   - Columns: Cluster, #, Avg Wall(ms), Avg Sum(ms), MLA%, MoE%, GEMM%, NCCL%, MHC%, Hadam%
   - Identifies bottleneck layer type and likely next target
7. **Compute Flow Table** for selected representative layer(s):
   - Produced by `layer_kernel_breakdown.py --format compute-flow`
   - Columns: `# | Half | Category | Simplified Name | dur(us) | % | ts_rel(ms) | Input Dims`
   - Rows are sorted by top hot kernels (`dur(us)` descending) by default
   - Optional JSON export (`--format json`)
8. **Perfetto UI time ranges** when requested
9. **One-line summary**: bottleneck layer type and likely next target

### Read overlap and gaps together

In the per-layer tables, use the full span from the first start to the last end.
For four kernels at [0,10), [1,4), [8,12) and [15,18) ms the span is 18 ms,
the summed durations are 20 ms and the interval union is 15 ms. That leaves a
3 ms gap and 5 ms of extra summed duration. Subtracting wall time from the
sum alone hides the gap. Three kernels active for the same millisecond contribute
two extra milliseconds. This measures overlap with multiplicity. It does not measure wasted work.

A gap means no **selected layer kernel** covers that time. Check other streams,
copies, adjacent layers and CPU launches in Perfetto before attributing device idle
time or estimating a speedup. Layer spans may overlap across anchor boundaries.
