# Open PR Watch

Generated: `2026-12-26`.

All open-PR pages were fetched before title/body term filtering.
This is keyword discovery, not complete changed-file relevance or diff review.
Read the linked PR diffs
before changing benchmark, profiler, or model-history guidance.

The scan found 14,422 matching open PRs. Each section shows up to 12, ordered by update date and then PR number, newest first.
Run `python3 tools/check_open_pr_watch.py --output /tmp/open-pr-watch.md` from the repository root for the full live inventory.

## NVIDIA/TensorRT-LLM (880 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#24696](https://github.com/NVIDIA/TensorRT-LLM/pull/24696) | 2026-12-26 | `fused` | [#24694][fix] Apply unfused RoPE in Cohere2 attention |
| [#24684](https://github.com/NVIDIA/TensorRT-LLM/pull/24684) | 2026-12-26 | `CUDA graph` | [None][fix] Stabilize CPU unit tests against FD churn and uninitialized embeddings |
| [#24386](https://github.com/NVIDIA/TensorRT-LLM/pull/24386) | 2026-12-26 | `DSpark`, `FP4`, `Muse Spark`, `PDL`, `fused`, `overlap` | [TRTLLM-18914][feat] Ergo perf optimization |
| [#24316](https://github.com/NVIDIA/TensorRT-LLM/pull/24316) | 2026-12-26 | `fused` | [#24315][fix] Pass the Phi-3 sliding window to the PyTorch attention backend |
| [#23421](https://github.com/NVIDIA/TensorRT-LLM/pull/23421) | 2026-12-26 | `GDN`, `Mistral Large 4`, `Qwen3.5`, `Qwen4`, `fused` | [None][fix] Use int64 offsets in the FLA Triton kernels |
| [#23316](https://github.com/NVIDIA/TensorRT-LLM/pull/23316) | 2026-12-26 | `FP4`, `MLA`, `NVFP4`, `Qwen3.8`, `fused` | [#9253][fix] Fix SM89 FP8 paged context FMHA for head size 128 |
| [#19081](https://github.com/NVIDIA/TensorRT-LLM/pull/19081) | 2026-12-26 | `GLM-5`, `GLM-5.2` | [None][perf] DSA: vectorized convertReqIndexToGlobal remap kernel (2x at prefill, decode-safe launch) |
| [#15934](https://github.com/NVIDIA/TensorRT-LLM/pull/15934) | 2026-12-26 | `FP4`, `MoE` | [None][fix] Use the CUDA intrinsic for MoE BF16 to FP8 conversion |
| [#24693](https://github.com/NVIDIA/TensorRT-LLM/pull/24693) | 2026-12-25 | `DeepSeek V4`, `Kimi K2.5`, `MoE` | [#24692][fix] Do not force a second <think> when the template opened the reasoning block |
| [#24691](https://github.com/NVIDIA/TensorRT-LLM/pull/24691) | 2026-12-25 | `FP4`, `KDA`, `Kimi K3`, `MiniMax M3`, `NVFP4` | [None][perf] Keep the JIT kernels of model code in the JIT caches |
| [#24687](https://github.com/NVIDIA/TensorRT-LLM/pull/24687) | 2026-12-25 | `fused` | [None][feat] VisualGen: joint camera + LiDAR generation for the Cosmos3-Nano-Sim-Auto pipeline |
| [#24686](https://github.com/NVIDIA/TensorRT-LLM/pull/24686) | 2026-12-25 | `GLM-5`, `GLM-5.3`, `Kimi K3` | [None][refactor] Give each checkpoint I/O policy one load method |

## flashinfer-ai/flashinfer (1,049 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#11311](https://github.com/flashinfer-ai/flashinfer/pull/11311) | 2026-12-26 | `FP4`, `Muse Glimmer`, `NVFP4` | fix(xqa): compute page offsets in 64 bits |
| [#11295](https://github.com/flashinfer-ai/flashinfer/pull/11295) | 2026-12-26 | `FP4`, `NVFP4`, `overlap` | fix(gemm): accept only prepared SM100 cute-dsl block scales |
| [#11037](https://github.com/flashinfer-ai/flashinfer/pull/11037) | 2026-12-26 | `fused` | fix(triton/norm): preserve FP32 residual sums during single-tile fused RMSNorm |
| [#10997](https://github.com/flashinfer-ai/flashinfer/pull/10997) | 2026-12-26 | `CUDA graph` | [Perf] Specialize aligned Philox offsets in sampling_from_logits |
| [#8076](https://github.com/flashinfer-ai/flashinfer/pull/8076) | 2026-12-26 | `CUDA graph`, `MoE` | fix(moe_ep): evict L2 by reading in cold-L2 MegaMoE tuning |
| [#11309](https://github.com/flashinfer-ai/flashinfer/pull/11309) | 2026-12-25 | `CUDA graph`, `MLA`, `MoE` | fix(trace_apply): keep the original API when a GPU-kernel solution would get host tensors |
| [#11308](https://github.com/flashinfer-ai/flashinfer/pull/11308) | 2026-12-25 | `CUDA graph` | fix(prefill,sparse): convert mask_indptr to byte offsets for pre-packed masks |
| [#11306](https://github.com/flashinfer-ai/flashinfer/pull/11306) | 2026-12-25 | `MoE` | fix(moe_ep): recheck routing rows when reusing a MegaMoE workspace |
| [#11305](https://github.com/flashinfer-ai/flashinfer/pull/11305) | 2026-12-25 | `CUDA graph`, `GDN` | feat(cake_gdp): add GDP decode / MTP kernel for SM8x |
| [#11304](https://github.com/flashinfer-ai/flashinfer/pull/11304) | 2026-12-25 | `CUDA graph`, `FP4`, `NVFP4` | fix(prims_ts): handle GEMM constants in CUDA graph capture and refuse unsafe NVFP4 prepares |
| [#11302](https://github.com/flashinfer-ai/flashinfer/pull/11302) | 2026-12-25 | `FP4`, `MLA`, `NVFP4` | Fix WAR data race on owner word in QuantizeAppendWinnerKernel |
| [#11301](https://github.com/flashinfer-ai/flashinfer/pull/11301) | 2026-12-25 | `Kimi K3` | feat(gemm): FP32 output for the BF16 warp split-K GEMM |

## lightseekorg/tokenspeed (140 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#5240](https://github.com/lightseekorg/tokenspeed/pull/5240) | 2026-12-26 | `GLM-5`, `GLM-5.3`, `Kimi K2.5`, `Kimi K3`, `MoE`, `fused` | perf(glm-5.4): fold and quantize inside the decode step's fused launches on gfx950 |
| [#5235](https://github.com/lightseekorg/tokenspeed/pull/5235) | 2026-12-26 | `GLM-5`, `GLM-5.3`, `Kimi K3` | perf(dcp): exchange and merge a decode's partials in one launch on gfx950 |
| [#5234](https://github.com/lightseekorg/tokenspeed/pull/5234) | 2026-12-26 | `LongCat` | perf(cache): converge remaining GDS subtree counters to OR reachability and direct-child counts |
| [#5233](https://github.com/lightseekorg/tokenspeed/pull/5233) | 2026-12-26 | `CUDA graph`, `MoE`, `Muse Spark`, `fused` | perf(amd): fuse TP4 routed RMSNorm sum with Lamport two-shot on gfx950 |
| [#5239](https://github.com/lightseekorg/tokenspeed/pull/5239) | 2026-12-25 | `CUDA graph`, `Kimi K3`, `MLA` | perf(dsa): select the owned KVP decode top-k over every tile and size its workspaces before the first forward |
| [#5237](https://github.com/lightseekorg/tokenspeed/pull/5237) | 2026-12-25 | `DeepSeek V4`, `DeepSeek V4.1`, `GLM-5`, `GLM-5.3`, `Inkling`, `MoE`, `fused` | fix(glm53-flash): launch plain decode steps as one-token requests |
| [#5236](https://github.com/lightseekorg/tokenspeed/pull/5236) | 2026-12-25 | `GLM-5`, `GLM-5.3`, `Inkling`, `KDA`, `Kimi K3` | fix(glm53-flash): allocate the KDA retained workspace when the pool binds |
| [#5232](https://github.com/lightseekorg/tokenspeed/pull/5232) | 2026-12-25 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `GLM-5`, `GLM-5.3`, `MoE`, `fused` | perf(glm53-flash): reduce TP decode all-reduces through the Lamport two-shot on gfx950 |
| [#5231](https://github.com/lightseekorg/tokenspeed/pull/5231) | 2026-12-25 | `FP4`, `GLM-5`, `GLM-5.3` | perf(kpool): score gfx950 decode runs within a request, queries cached |
| [#5229](https://github.com/lightseekorg/tokenspeed/pull/5229) | 2026-12-25 | `FP4`, `GLM-5`, `GLM-5.3`, `KDA` | perf(monokernel): build the GLM-5.3-Flash pick table in three LDS passes; shorten its passes and flag puts |
| [#5228](https://github.com/lightseekorg/tokenspeed/pull/5228) | 2026-12-25 | `FP4`, `GLM-5`, `GLM-5.3`, `MoE`, `fused` | perf(monokernel): GLM-5.3-Flash dense layers' FFN halves as monokernel launches |
| [#5226](https://github.com/lightseekorg/tokenspeed/pull/5226) | 2026-12-25 | `FP4`, `GLM-5`, `GLM-5.3`, `KDA`, `fused` | perf(glm53-flash): project the KDA output gate inside the gated norm's launch |

## sgl-project/sglang (5,754 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#61691](https://github.com/sgl-project/sglang/pull/61691) | 2026-12-26 | `CUDA graph`, `MoE`, `fused` | [Fix] quantization: Avoid Marlin atomic reductions in batch-invariant mode |
| [#61690](https://github.com/sgl-project/sglang/pull/61690) | 2026-12-26 | `overlap` | [Fix] parser: Recognize alternate K2 Horizon reasoning end tags |
| [#61686](https://github.com/sgl-project/sglang/pull/61686) | 2026-12-26 | `DeepSeek V4`, `DeepSeek V4.1` | [Fix] parser: Accept any K2 Horizon reasoning end tag regardless of reasoning_effort |
| [#61685](https://github.com/sgl-project/sglang/pull/61685) | 2026-12-26 | `CUDA graph`, `fusion` | [Perf] diffusion/quant: Eliminate redundant output copy on single-shard bitsandbytes 4-bit linear |
| [#61684](https://github.com/sgl-project/sglang/pull/61684) | 2026-12-26 | `fused`, `fusion` | [Perf] diffusion/kandinsky6-sr: Optimize Kandinsky6 SR with NDHWC KVAE fusions, DiT cross-block kernels, and CUDA stitching |
| [#61682](https://github.com/sgl-project/sglang/pull/61682) | 2026-12-26 | `fused`, `fusion` | [Perf] diffusion/wan-animate2: Fuse QK RMSNorm+RoPE, FFN residual chaining, and lazy BlockMask |
| [#61681](https://github.com/sgl-project/sglang/pull/61681) | 2026-12-26 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `MoE`, `fused`, `fusion` | [Feat] [NPU] moe: Add optional DeepGEMM MegaGate and shared-expert MegaMoE to AscendOps |
| [#61678](https://github.com/sgl-project/sglang/pull/61678) | 2026-12-26 | `MoE` | [Fix] models: Honor config.logits_scaling and pooling_type=MEAN in Transformers backend |
| [#61672](https://github.com/sgl-project/sglang/pull/61672) | 2026-12-26 | `CUDA graph`, `DFlash`, `DSpark`, `Qwen3.5`, `fused` | [Feat] dflash: Support MRoPE in DFlashDraftModel and DFlashWorkerV2 |
| [#61647](https://github.com/sgl-project/sglang/pull/61647) | 2026-12-26 | `CUDA graph`, `fused`, `fusion` | [Perf] diffusion/ltx2: Fast Gemma3 text encoding via bit-exact CUDA norm+RoPE, left-pad compaction, and batched CFG |
| [#61641](https://github.com/sgl-project/sglang/pull/61641) | 2026-12-26 | `LFM2` | [Fix] function_call: Ignore <\|tool_call_end\|> inside quoted strings in Lfm2Detector |
| [#61626](https://github.com/sgl-project/sglang/pull/61626) | 2026-12-26 | `MoE` | [Fix] function_call: Keep literal </tool_call> inside GLM argument values |

## vllm-project/vllm (6,599 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#77948](https://github.com/vllm-project/vllm/pull/77948) | 2026-12-26 | `DFlash`, `DSpark` | [Bugfix] Resolve sample_from_anchor for DSpark from dflash_config |
| [#77944](https://github.com/vllm-project/vllm/pull/77944) | 2026-12-26 | `DFlash`, `DSpark` | [Bugfix][Spec Decode] Resolve sample_from_anchor from dflash_config in DSparkSpeculatorConfig |
| [#77939](https://github.com/vllm-project/vllm/pull/77939) | 2026-12-26 | `fused` | [ROCm][Bugfix][Kernel] Saturate FP8 KV cache writes instead of storing NaN |
| [#77923](https://github.com/vllm-project/vllm/pull/77923) | 2026-12-26 | `LFM2` | [Bugfix][ToolParser] Ignore quoted <\|tool_call_end\|> inside LFM2 string arguments |
| [#77526](https://github.com/vllm-project/vllm/pull/77526) | 2026-12-26 | `Qwen3.5` | [KV Offload] Preserve decode checkpoints after preemption recovery |
| [#77366](https://github.com/vllm-project/vllm/pull/77366) | 2026-12-26 | `fused` | [Bugfix][KV Offload] Search only the boundaries every group can load |
| [#77286](https://github.com/vllm-project/vllm/pull/77286) | 2026-12-26 | `DeepSeek V4`, `DeepSeek V4.1`, `Inkling`, `Kimi K3`, `MiniMax M3`, `Qwen3.5`, `Qwen4`, `Unlimited OCR` | [Refactor][Multimodal] Reuse the renderer's multi-modal processor |
| [#73883](https://github.com/vllm-project/vllm/pull/73883) | 2026-12-26 | `overlap` | [Perf][Multimodal] Stop rescanning prompts for every placeholder |
| [#73863](https://github.com/vllm-project/vllm/pull/73863) | 2026-12-26 | `overlap` | [Perf][Core] Snapshot block-hash extra keys and unpack token ids in get_request_block_hasher |
| [#73026](https://github.com/vllm-project/vllm/pull/73026) | 2026-12-26 | `fused` | [KV Offload] Add NIXL backend for FSOffloadingSpec |
| [#71401](https://github.com/vllm-project/vllm/pull/71401) | 2026-12-26 | `CUDA graph`, `DSpark`, `DeepSeek V4`, `GLM-5`, `GLM-5.3` | [Bugfix][Kernel] Order NaN logits in the per-row top-k insertion sort |
| [#70556](https://github.com/vllm-project/vllm/pull/70556) | 2026-12-26 | `CUDA graph`, `FP4`, `MoE` | [Kernel] Skip padded rows in SM120 DeepGEMM FP4 MoE activation and requantization |
