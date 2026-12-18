---
name: model-compute-simulation
description: "Build an operator-level compute template for an LLM and estimate FLOPs/MFU for a serving shape. Use when you need tensor shapes, per-op FLOPs, kernel-to-op MFU mapping, or parallelism what-if analysis."
---

# Model Compute Simulation

## Overview

Use this when the question is about operator order, tensor dimensions, FLOPs,
MFU, or parallelism checks. The simulator loads a model config, builds the
representative operator sequence, prints tensor shapes and FLOPs, and can
estimate MFU from measured latency.

## Inputs

Before running a simulation, collect or verify these inputs:

| Item | Why it matters | How to obtain | Default if user skips |
|---|---|---|---|
| Model name | Resolves to config in `model-config-index.json`; determines entire architecture | Ask user or infer from trace context | — (required) |
| Config accuracy | Indexed values may differ from actual serving config (e.g. `routed_expert_intermediate_size`, `compress_ratios`) | Ask user to provide `config.json` or verify key params against HuggingFace | Use indexed values with a caveat |
| GPU type | Determines peak FLOPS for MFU denominator | Ask user | — (required for MFU) |
| dtype (bf16 / fp8) | Select the actual GPU SKU and arithmetic peak; mixed precision needs per-op treatment | Ask user | bf16 |
| Batch size & seq len | Directly affects FLOPs and tensor shapes | Ask user | B=1, S=1 (decode) |
| TP / DP / EP | TP splits GEMM FLOPs across GPUs; EP splits expert FLOPs | Ask user | Read the run manifest; otherwise report assumptions explicitly |
| Measured latency (ms) | Required for MFU numerator; must be per-GPU forward-pass wall-clock | Ask user or extract from a profiler trace | — (optional, no MFU without it) |

If the model is not in `model-config-index.json`, ask the user for a
`config.json` path or add an indexed config before running estimates.
The 2026-10-05 index pins public HF config revisions for V4 Flash/Pro/V4.1,
K3, GLM-5.2/5.3/5.3-Flash, Qwen3.8-Flash-Next, Hy3/Hy4, Inkling, dots3,
Step-3.7, Nemotron-3/3.5, LongCat and Gemma4, and corrects older model dimensions.
`Qwen/Qwen3.8-A95B` returned HTTP 401 at this audit and is not indexed.
Use `--config /path/to/config.json` for a raw nested HF config; the local
normalizer expands text wrappers and expert/layer aliases.

The index also pins dense MiniCPM5-1B/2B, MiniCPM5-15B-A2.5B and dense
Granite 4.1 8B. The 1B checkpoint has 16 query heads of width 128, so its
query projection expands 1536 hidden channels to 2048. The 15B checkpoint
projects a separate gate for each query channel, packed with Q in the runtime.
Its first layer has a dense FFN. Each of the remaining 27 layers routes to
16 of 160 experts and also runs one shared expert. The template counts the
gate projection and final multiply. The router uses FP32 weights and returns
FP32 scores. Whole-model MFU uses the selected dtype's peak, so measure the
router separately for a precision-specific utilization figure. The NVIDIA
BF16/FP16 path multiplies the attention result by the sigmoid gate in a separate
`_attention_gate_kernel`. When that name appears in kernel detail, its
duration maps to `attention_gate_mul`. Aggregated timing can use the explicit
`attention_gate` category. A generic GEMM duration only covers the projection
portion of this gate. Sigmoid instruction cost and Granite's embedding, residual
and logits scaling are omitted from the estimate.
[MiniCPM5-1B configuration](https://huggingface.co/openbmb/MiniCPM5-1B/blob/ac83f813ba7da263c51a9f3ec37c2072597e54af/config.json),
[MiniCPM5-MoE implementation](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/models/minicpm5_moe/nvidia/model.py#L62),
[Granite implementation](https://github.com/vllm-project/vllm/blob/486a9b171d0e956e25d4883b3dcd9e4a6f92fa1e/vllm/model_executor/models/granite.py#L149).

For Qwen3.5-4B and Qwen3.5-35B-A3B, pass either the checkpoint ID or its
downloaded config. The same Qwen3.5 text architecture also underlies the
indexed Qwen3.6-35B-A3B-FP8 and Qwen3.8-27B. Follow the text layer schedule:
linear layers already include their gate in `linear_in_proj_qkvz`. On full
attention layers, Q and K are normalized, and a channelwise output gate adds a
projection as wide as Q plus a multiply before the output projection. On the
35B-A3B checkpoint each text layer runs eight routed experts and one shared
SwiGLU expert of width 512. Its scalar gate projects hidden size to one and
scales all 2,048 output channels. Count the shared branch once, including
when the runtime fuses it into routed execution. These estimates cover the
text decoder and omit sigmoid instruction cost, vision and MTP work.
[Dense checkpoint](https://huggingface.co/Qwen/Qwen3.5-4B/blob/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a/config.json),
[MoE checkpoint](https://huggingface.co/Qwen/Qwen3.5-35B-A3B/blob/2508b2437e382c605eb0fc52b83f5545960f6b4a/config.json),
[SGLang QKV construction](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/models/qwen3_5.py#L1306-L1333),
[attention gate](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/models/qwen3_5.py#L1629-L1641),
[shared-expert fusion](https://github.com/sgl-project/sglang/blob/995f4357f461b4cdb4f8c2b7668cd09849ed1174/python/sglang/srt/models/qwen2_moe.py#L413-L454)
and [reference MoE forward](https://github.com/huggingface/transformers/blob/e42188fddd16a63b62cf5c9b35aa1d3aa1f95f64/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L994-L1012).

## Qwen3 projection and routing checks

For a prefill or decode step with `T = batch × new_tokens`, compute the
unsharded widths first. Q has `num_attention_heads × head_dim` columns.
K and V each have `num_key_value_heads × head_dim`. Use the explicit head
dimension even when Q is wider than the residual stream.

| Checkpoint | Hidden | Q | K or V | Packed QKV | FFN width per branch |
| --- | ---: | ---: | ---: | ---: | --- |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json) | 1024 | 2048 | 1024 | 4096 | 3072 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) | 4096 | 4096 | 1024 | 6144 | 12288 |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/ad44e777bcd18fa416d9da3bd8f70d33ebb85d39/config.json) | 2048 | 4096 | 512 | 5120 | 768 per routed expert |

For the 8B model a packed gate/up weight has 24576 output rows. On the
30B-A3B model the router scores 128 experts and selects 8 per token. Estimate
the three routed linear projections at `6 × T × 8 × 2048 × 768` FLOPs.
Using the dense width 6144 here overcounts those projections by 8×.
Keep the original and Instruct-2507 snapshots separate even when their
per-token projection costs match. Their configured context limits differ.

Both [dense](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/srt/models/qwen3.py#L229-L245)
and [MoE](https://github.com/sgl-project/sglang/blob/c062b3f132ff57d21990a5b62f0f9f336ebe11a2/python/sglang/srt/models/qwen3_moe.py#L599-L600)
normalize Q and K. The simulator counts this work even when a runtime fuses
it into RoPE. A separate kernel is not required. For custom configurations
the simulator follows the [Transformers decoder schedule](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py#L322-L327).
With step 2, zero-based layers 1, 3, ... route unless listed in
`mlp_only_layers`. Verify runtime support separately. Both indexed 30B
checkpoints route in every layer.

## Shape and timing limits for speculative MoE

For DSV4.1, obtain actual target/draft row counts from the trace: request BS=1
can issue six target-verify rows with DSPARK block size 5. Do not substitute
acceptance length for the number of rows computed. Account for TP-sharded
shared-expert shapes separately from routed expert assignments and EP.
Do not divide an unverified model template by TP/EP and call it measured FLOPs.
The simulator applies uniform TP division outside routed experts and uniform
EP division inside routed experts. This is a what-if approximation: replicated
routers, norms, latent projections and backend-dependent shared-expert
ownership require a run-specific adjustment before interpreting MFU.
The pinned V4.1 entry is a static target-model template; DSPARK draft, vision,
Engram/PLE memory traffic and backend dispatch require separate evidence.

For DeepSeek V4.1 CSA2, an extend query at zero-based position `p` can see
`(p + 1) // ratio` completed groups alongside its local window. Each KV
source projects an index key for each newly completed group. Layer 20 also
publishes candidate blocks. Later index sources can score at most 2,048 blocks
of eight keys per query. The simulator counts valid attention pairs and uses
this upper bound for candidate scoring. Padding, masked lanes and speculative
replay can change the work a kernel executes.
[Window and compressed rows](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_sparse_decode.py#L77-L88)
· [Index key projection](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/attention/csa2_compressor.py#L307-L311)
· [Publisher and consumer roles](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/flash_nvfp4__sm_103__dep/attention.py#L562-L576).

For a partial V4.1 config, an omitted or negative candidate source disables
the candidate bound, following the DeepSeek reference. When a source is
enabled, supply both candidate block fields from the effective runtime config.
TensorRT-LLM supplies its own defaults of layer 20, 2,048 blocks and eight
keys per block.
[DeepSeek reference defaults](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/inference/model.py#L95-L101)
· [TensorRT-LLM config defaults](https://github.com/NVIDIA/TensorRT-LLM/blob/ac7dba0aa5d926856e19a5d4416b4c116486420f/tensorrt_llm/_torch/configs/deepseek_v41.py#L864-L870).

The 1017 checkpoint and both NVIDIA NVFP4 exports resolve to the V4.1 Flash
target geometry by their full Hugging Face names. Use the deployed weights
and kernels to determine arithmetic precision for MFU.
[1017 text config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/config.json)
· [NVFP4 text config](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-NVFP4/blob/c48dca0146b56d64c8116dbb6fcace8b7cc835f8/config.json)
· [1017 NVFP4 text config](https://huggingface.co/nvidia/DeepSeek-V4.1-Flash-1017-NVFP4/blob/3ae9c0d3fbbea5370bd06e679d22044db15883f1/config.json).

Current SGLang `detailed_annotations` can emit `c_` (context) and `g_`
(generation) aggregates: `sq=ΣNq`, `sk=ΣNkv`, `sqsq=ΣNq²`,
`sqsk=ΣNq·Nkv`. Verify/draft `Nq` includes speculative width. Mixed batches
emit both groups; replacing this distribution with average lengths loses
attention work. Use these values to audit shapes manually against
[source contracts](../../docs/upstream-source-contracts.md). The simulator
still accepts a homogeneous B/S shape and does not parse these suffixes or
model arbitrary sparse attention from their sums.

A dense `attention` row from the pipeline skill accounts for both
`attn_score` and `attn_v`. When multiple recorded kernels contribute to the
same operator, the flow table divides that operator’s FLOPs across their
durations. Generic GEMM attribution is proportional and needs dispatch
evidence for a kernel-specific performance claim.

Kernel-duration sums include overlap and possibly PDL dependency waits. Use
wall-clock time for a whole-pass MFU denominator, and measured GPU SKU/dtype
peaks rather than assuming every FP8 operation doubles useful FLOPs. Follow the
[dispatch and timing principles](../llm-torch-profiler-analysis/references/heuristics.md#establish-dispatch-and-numerical-contracts)
when assigning kernel names to attention, shared experts, routing or mHC.

## Workflow

### Step 1: Load model config

Resolve the model name and load its configuration parameters:

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py "<model name>" --list-models
```

The script resolves the model name against `references/model-config-index.json`, which stores public HuggingFace config parameters (hidden_size, num_experts, MLA ranks, etc.).

If the model is not indexed, tell the user to provide a `config.json` path or request an index update.

### Step 2: Generate execution flow and tensor dimensions

Run the simulator with batch size, sequence length, and parallelism configuration:

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py "Qwen3-235B-A22B" \
  --batch-size 1 --seq-len 1 \
  --tp 8 --dp 1 --ep 8 \
  --gpu b200 --dtype bf16
```

The simulator prints:
- Per-layer operator sequence with FLOPs and tensor shapes (shape_in → shape_out)
- Attention vs MoE/FFN FLOPs proportion per layer
- Total model FLOPs for a single forward pass

For **decode**: use `--seq-len 1 --context-len TOTAL_KV_LENGTH`.
For extend, `--context-len` is the prefix length, with causal work for the new
`--seq-len` tokens. Full/window attention includes KV context in QK and AV FLOPs.
The LM head computes last-token logits unless `--all-token-logits` is given.
Every run prints batch/shape/parallelism/GPU/dtype assumptions to stderr.
Sparse selection, KDA/Mamba scalar work, norm/Sinkhorn and zero-expert top-k
are architecture estimates, not measured instruction counts. LongCat routed
FLOPs assume all top-k are nonzero (an upper bound until routing is measured).
For **prefill**: use `--seq-len <prompt_length>`.

### Step 3: Estimate MFU with measured latency

Provide the measured forward-pass latency to compute MFU:

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py "Qwen3-235B-A22B" \
  --batch-size 1 --seq-len 1 \
  --tp 8 --dp 1 --ep 8 \
  --gpu b200 --dtype bf16 \
  --measured-ms 15.0
```

MFU = theoretical_min_time / measured_time × 100%

The simulator prints:
- Overall MFU
- Per-layer MFU (uniform layer-time assumption)
- Per-operator FLOPs proportion (for identifying which ops dominate)

GPU peak FLOPS are loaded from `references/gpu-specs.json`. The bundled
hardware table includes H100/H200/B200, B300, GB300, MI355X, RTX PRO 6000
and DGX Spark, each with official URLs. H20 is retained as an unverified
historical estimate. Unknown dense peaks are null and MFU for that dtype is
refused; RTX Server and Spark sparsity is unconfirmed. B300/GB300 memory
capacity is physical maximum, not usable allocation. `--dtype` accepts bf16,
fp8/mxfp8 and fp4/mxfp4/nvfp4; INT8 must use its separately published peak. Use aliases such as `--gpu h100`, `--gpu b2000`, or `--gpu b200` when
running on those local boxes.

### Step 4: Per-operator MFU with kernel-level latency

When you have per-kernel measured latency, compute per-operator MFU by mapping
kernel durations to the compute flow. Keep the zero-based
`metadata.layer_id` from the trace export when using `--kernel-detail` or
`--kernel-flow`. MiniCPM5-MoE layer 0 and layer 1 have different FFNs
even though both use full GQA.

#### Method A: `--kernel-flow` (kernel-level MFU, recommended)

Provide per-kernel detail as JSON, then feed it to the simulator for
kernel-level MFU analysis. This preserves every kernel row from the compute
flow and adds FLOPs/MFU columns.

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py "Qwen3-235B-A22B" \
  --batch-size 1 --seq-len 8192 \
  --tp 8 --dp 1 --ep 8 \
  --gpu b200 --dtype bf16 \
  --measured-ms 100 --kernel-flow @/tmp/layer3_detail.json
```

The `--kernel-flow` parameter accepts a JSON string or `@file` path. It produces
a **kernel-level MFU table** that preserves all kernel rows from the compute
flow and adds:
- `Mapped Op`: which operator this kernel maps to
- `FLOPs`: operator's total FLOPs
- `Theo(us)`: theoretical minimum time
- `MFU%`: measured FLOPs utilization
- `shape_in→shape_out`: operator tensor dimensions

When `--kernel-flow` is provided, the static per-operator template is omitted
because the kernel-level MFU table already carries per-kernel shape and FLOPs
information. The output keeps the model summary, serving configuration, total
FLOPs, overall MFU calculated from the measured layer duration, and the
kernel-level MFU table. In `--format json`, the raw evidence is stored under
`kernel_flow` and no text table is appended.

Mapping rules:
- **Direct-match kernels** (mla, moe, mhc, rmsnorm, hadamard, rope, quant, topk, etc.): time is assigned directly to the corresponding operators
- **Generic GEMM kernels** (gemm_fp8, gemm_bf16): time is distributed to remaining unassigned projection GEMM operators by FLOPs share
- **Overhead kernels** (allreduce, moe_align, moe_sort, other): rows preserved, FLOPs/MFU marked as N/A

**FP8 kernel MFU correction**: Only the `gemm_fp8` category automatically uses
the GPU's separately recorded FP8 peak when it is available, even when
`--dtype bf16` is specified. The resulting MFU is marked with a superscript
`⁸` (for example, `63.7%⁸`). Other categories, including `moe`, use the peak
selected by `--dtype`; a generic `fused_moe_kernel` name does not establish
FP8 arithmetic. Verify the actual dispatch and operand precision before
interpreting MFU. Do not assume every GPU's FP8 peak is twice its BF16 peak.

#### Method B: `--kernel-detail` (operator-level MFU, legacy)

Same input as `--kernel-flow` but outputs an **operator-level** summary table
(aggregated by operator, not per-kernel). Use when you want a compact view.

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py "Qwen3-235B-A22B" \
  --batch-size 1 --seq-len 8192 \
  --tp 8 --dp 1 --ep 8 \
  --gpu b200 --dtype bf16 \
  --measured-ms 100 --kernel-detail @/tmp/layer3_detail.json
```

#### Method C: `--kernel-ms` (category-level approximation)

Use a hand-aggregated category map only when per-kernel detail is unavailable:

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py "Qwen3-235B-A22B" \
  --batch-size 1 --seq-len 8192 \
  --tp 8 --dp 1 --ep 8 \
  --gpu b200 --dtype bf16 \
  --measured-ms 100 --kernel-ms '{
    "mla": 4.922, "moe": 1.644, "allreduce": 0.769,
    "hadamard": 0.348, "mhc": 1.388, "gemm_fp8": 1.692,
    "gemm_bf16": 0.125, "rmsnorm": 0.227, "quant": 0.311,
    "rope": 0.209, "topk": 0.122, "activation": 0.071,
    "other": 0.437
  }'
```

The `--kernel-ms` parameter accepts a JSON object mapping **kernel category** names
to their measured durations in **milliseconds**. It uses FLOPs-proportional
distribution across entire categories, which is less precise than `--kernel-detail`
because generic GEMM categories (gemm_fp8, gemm_bf16) span multiple operator categories.

Choose only one of `--per-layer-ms`, `--kernel-ms`, `--kernel-detail`, or
`--kernel-flow`. All measured durations must be positive. The three kernel
inputs also require `--measured-ms` from whole-pass wall-clock timing; the
100 ms in these examples is a placeholder to replace with the measurement.
Kernel-duration sums cannot establish elapsed time when streams overlap.

Output includes:
- Model architecture summary (layers, hidden_size, attention_type, MoE config)
- Per-layer compute flow: operator sequence with tensor dimensions, FLOPs, shape_in→shape_out
- Per-operator MFU table: each operator's FLOPs, theoretical time, measured time (from trace), MFU%
- Kernel → operator mapping explanation (direct-match vs FLOPs-proportional vs overhead)
- Overall and per-layer MFU

## When To Use It

- when you need compute-level detail for a known model or config
- when the user asks about execution flow, tensor dimensions, or FLOPs for a specific serving shape
- when the user asks about MFU and can provide measured forward-pass latency
- when comparing compute profiles across different parallelism configurations

## Useful Commands

List known model IDs:

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py --list-models
```

List known GPU types:

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py --list-gpus
```

Emit JSON for automation:

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py "GLM-5" --format json
```

## Hybrid decoder layers

Use `--layer N` to inspect a zero-based decoder layer. The template, kernel
mapping and per-operator estimates follow that layer. Whole-model FLOPs still
cover all target layers. A trace that supplies a different layer ID is rejected.

```bash
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py Qwen/Qwen4-35B-A3B --layer 3 --context-len 8195 --format json
python3 skills/model-compute-simulation/scripts/model_compute_simulator.py google/gemma-4-E2B-it --layer 15 --context-len 8192 --format json
```

Qwen4-35B-A3B, FP8 and NVFP4 share a 40-layer target architecture. L1 has
the n-gram per-layer embedding (PLE) projections and depthwise convolution.
Every fourth layer, starting at L3, uses a gated attention output and a QSA
indexer. Its query and key projection scores completed four-token groups.
Attention reads up to 512 selected groups plus the current partial group.
At both the attention and FFN boundaries, the HC reader projects all streams
down to rank 256 and back to their full width. Each writer projects all
streams to four injection gates. The final HC reader has no writer.
The reported score FLOPs are a logical upper bound. The CUDA fast top-k path
can skip scoring short rows. Target estimates exclude draft execution, vision
and quantization-specific overhead. [Checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/config.json)
· [SGLang PLE and layer dispatch](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/models/qwen4_exp.py)
· [HC reads and writes](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/layers/hyperconnection.py)
· [QSA indexer](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/layers/attention/qsa/qsa_indexer.py).

Gemma 4 E2B, E4B, 26B-A4B, 31B and unified 12B support both checkpoint IDs
and raw configs. The estimate follows the logical text decoder. Sliding layers
have distinct K and V projections; eligible full-attention layers tie them.
E2B and E4B reuse KV in the last 20 and 18 layers, respectively. E2B doubles
the MLP width in its reuse segment. The separate PLE input projection covers
the full stack once per input batch. 26B-A4B runs a dense gated-GELU branch
alongside its routed experts. Counts assume all supplied text rows traverse
the full stack. A serving backend can execute a wider fused projection: SGLang
packs QKV and can duplicate K into its V shard. Check the actual GEMM before
mapping architecture FLOPs to kernel MFU. [Gemma 4 text model](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/gemma4/modeling_gemma4.py)
· [Unified 12B text model](https://github.com/huggingface/transformers/blob/4d3c8dcf9064055d92f5ff36b6b5e25706cb79c0/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py)
· [SGLang packed projections](https://github.com/sgl-project/sglang/blob/1e14b05c174142c087e2c88ffc2545c8e673112c/python/sglang/srt/models/gemma4_causal.py).

## Reporting Checklist

Include:

JSON reports include `layer_template_id`. Use it to match the operator sequence
and per-op MFU rows to the trace's layer, particularly on hybrid decoders.

1. **Model architecture summary**: model name, config source, num_layers, hidden_size, attention_type, MoE config (num_experts, topk, shared_experts), MHC, head_dim
2. **Serving configuration**: batch_size, seq_len, TP, DP, EP, GPU, dtype
3. **Per-layer compute flow** (showing first representative layer in detail):
   - Operator sequence table: name, category, FLOPs, shape_in → shape_out
   - Attention vs MoE/FFN FLOPs proportion
4. **Total model FLOPs** for a single forward pass
5. **Kernel-level MFU table** (when `--kernel-flow` provided):
   - Preserves ALL kernel rows from the compute flow (never deleted)
   - Per-kernel columns: `# | Half | Category | Simplified Name | dur(us) | % | Mapped Op | FLOPs | Theo(us) | MFU% | shape_in→shape_out`
   - Direct-match kernels: show mapped operator FLOPs/MFU
   - Overhead kernels: show N/A for FLOPs/MFU, row preserved
6. **Operator-level MFU table** (when `--kernel-detail` or `--measured-ms` provided):
   - Each operator: name, category, total FLOPs, per-GPU FLOPs, theoretical time, measured time (from trace), MFU%
   - Kernel category → operator mapping explained
7. **Overall MFU** and **per-layer MFU**
8. **One-line summary**: dominant compute category, MFU status, key bottleneck

## Trace-Based Validation (extract_compute_flow_from_trace.py)

JSONL keeps each observed ATen invocation and its shape-derived `flops`.
When a linear or matmul wrapper calls a nested product on the same CPU thread,
the nested row carries `accounted_flops: 0`. The summary and template
comparison count the enclosing multiplication once.

Use `scripts/extract_compute_flow_from_trace.py` to extract the real operator sequence and tensor dimensions from a torch profiler trace, then compare against the static template as ground truth validation.

```bash
# Extract compute flow from a trace
python3 skills/model-compute-simulation/scripts/extract_compute_flow_from_trace.py \
  --input /path/to/trace.json.gz --format text

# Compare trace against static template
python3 skills/model-compute-simulation/scripts/extract_compute_flow_from_trace.py \
  --input /path/to/trace.json.gz \
  --compare qwen3-235b-a22b \
  --batch-size 1 --seq-len 1 --tp 8 --ep 8
```

Trace/template operation presence is compared through semantic families such
as `matmul`, `attention`, `norm`, and `router`; raw `aten::*` names are not
compared directly with semantic template names. A positive `--min-flops`
threshold removes operations whose FLOPs could not be determined.

### Compute Flow Confirmation Hierarchy

When the static template or trace extraction cannot fully confirm the compute process (e.g. ambiguous scope, missing shapes, new model architecture), follow this escalation hierarchy:

1. **Static template** (`model_compute_simulator.py` + `model-config-index.json`) — fast, covers known models
2. **Trace extraction** (`extract_compute_flow_from_trace.py`) — validates template against real execution
3. **Inference framework source code** — when trace is insufficient (missing `Input Dims`, CUDA Graph replay, compiled kernels without scope), read the model's forward flow directly from the serving framework source:
   - **SGLang**: `python/sglang/srt/models/<model_name>.py` — contains the `forward()` method and `declare_attn`/`declare_ffn` stage boundaries in `python/sglang/srt/layers/layer_boundary/factories.py`
   - **vLLM**: `vllm/models/<family>/{common,nvidia,amd}/` for migrated 2026 families; older models remain under `model_executor/models`
   - **TensorRT-LLM**: `tensorrt_llm/_torch/models/modeling_<family>.py` + model configs

   When consulting framework source, focus on:
   - The `forward()` method: operator call order and residual connections
   - QKV / O projection: whether LoRA-style down/up projections are used (`q_lora_rank`, `o_lora_rank`)
   - MoE routing: top-k selection, shared vs routed expert split
   - TP/EP slicing: which dimensions are split and how FLOPs divide across GPUs
   - Any model-specific ops not in the static template (e.g. MHC, Hadamard, indexer)

   **Action**: If the framework source reveals discrepancies with the static template, update `model-config-index.json` and/or `build_layer_ops()` accordingly.

### Limitations of Trace Extraction

| Limitation | Detail | Workaround |
|---|---|---|
| `record_shapes=True` required | Trace must be captured with shape recording enabled; without it, `Input Dims` fields are absent and FLOPs cannot be computed | Enable shape recording explicitly in the deployed profiler: stacks and shapes are distinct settings. SGLang defaults may be disabled by environment; TokenSpeed helper sends `record_shapes=false`. Inspect TensorRT-LLM `_torch/pyexecutor/profiling.py` for a recorded mapping build |
| CUDA Graph mode | During graph replay, `cpu_op` events may only appear once (at capture time); shape information for replayed iterations is not re-recorded | The script detects graph capture phases and annotates affected ops; use eager-mode traces for full coverage |
| TP-sliced dimensions | Trace shows post-TP-split dimensions (e.g. `H/TP`), not the full-model view | Use `--tp` in `--compare` mode to scale trace FLOPs back to full-model equivalents |
| Scope attribution quality | Python scope depends on `with_stack=True`; some frameworks or compiled paths may produce shallow or missing scope chains | Graceful degradation: ops with unresolved scope are categorized as "other" |
| Not a replacement for static templates | Trace extraction is a validation and discovery tool; static templates remain the primary fast-analysis path | Use trace extraction to verify templates for new models, then update `model-config-index.json` if discrepancies are found |

## References

- `references/model-config-index.json`: model configuration parameters (hidden_size, expert counts, MLA ranks, etc.).
- `references/gpu-specs.json`: GPU peak FLOPS specifications for MFU calculation.
- `scripts/extract_compute_flow_from_trace.py`: trace-based compute flow extraction and template validation tool.

Source audit: [SGLang V4](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/models/deepseek_v4.py),
[K3 latent experts](https://github.com/sgl-project/sglang/blob/b1bbd74f287f13ed1276b0403a01ebb55c597e93/python/sglang/srt/models/kimi_k3.py),
[NVIDIA HGX dense/sparse specs](https://www.nvidia.com/en-us/data-center/hgx/),
[AMD MI355X specs](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html).
HF field provenance is `hf_config_source` at `hf_config_revision`; construct
`https://huggingface.co/<repo>/blob/<revision>/config.json` for the exact source.
No GPU run is implied by a config refresh.
