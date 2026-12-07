# Open PR Watch

Generated: `2026-12-07`.

All open-PR pages were fetched before title/body term filtering.
This is keyword discovery, not complete changed-file relevance or diff review.
Read the linked PR diffs
before changing benchmark, profiler, or model-history guidance.

The scan found 12,049 matching open PRs. Each section shows up to 12, ordered by update date and then PR number, newest first.
Run `python3 tools/check_open_pr_watch.py --output /tmp/open-pr-watch.md` from the repository root for the full live inventory.

## NVIDIA/TensorRT-LLM (836 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#23474](https://github.com/NVIDIA/TensorRT-LLM/pull/23474) | 2026-12-07 | `CUDA graph` | [https://nvbugs/7208253][fix] Drop eager workspace references from CUDA graph attention metadata |
| [#23473](https://github.com/NVIDIA/TensorRT-LLM/pull/23473) | 2026-12-07 | `CUDA graph`, `MoE`, `Qwen3.8` | [None][perf] Default one-model speculation to breakable prefill CUDA graphs |
| [#23472](https://github.com/NVIDIA/TensorRT-LLM/pull/23472) | 2026-12-07 | `fusion` | [TRTLLM-18552][fix] Wait for the VisualGen shutdown thread to exit |
| [#23471](https://github.com/NVIDIA/TensorRT-LLM/pull/23471) | 2026-12-07 | `FP4`, `MLA`, `NVFP4` | [None][test] Refresh the Cosmos3 NVFP4 LPIPS golden for PyTorch 26.11 |
| [#23470](https://github.com/NVIDIA/TensorRT-LLM/pull/23470) | 2026-12-07 | `CUDA graph`, `FP4`, `MLA`, `NVFP4`, `fused` | [None][test] Refresh Wan feature LPIPS goldens for the two-pass AdaLN kernel and PyTorch 26.11 |
| [#23468](https://github.com/NVIDIA/TensorRT-LLM/pull/23468) | 2026-12-07 | `CUDA graph` | [None][doc] trtllm_modeling_v2: clarify same-family sibling adaptation and unit-test boundaries |
| [#23467](https://github.com/NVIDIA/TensorRT-LLM/pull/23467) | 2026-12-07 | `Qwen4` | [None][fix] trtllm_modeling_v2: fix single-process serve frontends, symbolic entry checks, family derivation and planner scope |
| [#23466](https://github.com/NVIDIA/TensorRT-LLM/pull/23466) | 2026-12-07 | `MoE`, `fused` | [None][fix] Acquire and release at cluster scope on the scheduler slot of the MXFP8 fused FC1+FC2 Blackwell kernel |
| [#23455](https://github.com/NVIDIA/TensorRT-LLM/pull/23455) | 2026-12-07 | `CUDA graph`, `FP4`, `MoE`, `NVFP4`, `fusion` | [None][perf] Optimize the Nemotron3 Ultra NVFP4 on GB200 platform for WCE |
| [#23454](https://github.com/NVIDIA/TensorRT-LLM/pull/23454) | 2026-12-07 | `Kimi K3` | [TRTLLM-17588][fix] Re-enable the CPU EPLB autotune routing test |
| [#23452](https://github.com/NVIDIA/TensorRT-LLM/pull/23452) | 2026-12-07 | `CUDA graph`, `fusion` | [None][perf] Compile TorchSampler fusions off the executor thread |
| [#23450](https://github.com/NVIDIA/TensorRT-LLM/pull/23450) | 2026-12-07 | `GLM-5`, `GLM-5.3` | [None][feat] kv_pool: single-copy KV block pool for disaggregated serving |

## flashinfer-ai/flashinfer (897 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#10473](https://github.com/flashinfer-ai/flashinfer/pull/10473) | 2026-12-07 | `MLA` | feat(benchmark): support --sinks and --sparse_mla_top_k for MLA wrapper |
| [#10472](https://github.com/flashinfer-ai/flashinfer/pull/10472) | 2026-12-07 | `CUDA graph` | perf(cake_gdp): probe every head's gates for whole-sequence dual tables on sm_100a and sm_103a prefill |
| [#10467](https://github.com/flashinfer-ai/flashinfer/pull/10467) | 2026-12-07 | `CUDA graph`, `KDA`, `fused` | perf(kda): accept strided beta logits in CuTe prefill |
| [#10465](https://github.com/flashinfer-ai/flashinfer/pull/10465) | 2026-12-07 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `MoE` | perf(moe_ep): scale skew pull warps and optimize warp-store combine in NVLinkOneSided MegaMoE |
| [#10464](https://github.com/flashinfer-ai/flashinfer/pull/10464) | 2026-12-07 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `MoE` | perf(moe_ep): ring-buffer FC1 token pool and token-block pipeline scheduling in NVLinkOneSided MegaMoE |
| [#10462](https://github.com/flashinfer-ai/flashinfer/pull/10462) | 2026-12-07 | `CUDA graph`, `MLA`, `PDL` | feat(mla): prepared launch-only TRTLLM-GEN dense MLA decode (experimental) |
| [#10460](https://github.com/flashinfer-ai/flashinfer/pull/10460) | 2026-12-07 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `GLM-5`, `GLM-5.3`, `MoE`, `Muse Spark`, `NVFP4`, `PDL`, `Qwen3.6`, `Qwen3.8`, `fused` | perf(moe): firefly: locality domains on SM100 / SM103; long-batch PDL and K-256 gate/up by die on SM107 |
| [#10458](https://github.com/flashinfer-ai/flashinfer/pull/10458) | 2026-12-07 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `Kimi K3`, `MoE`, `NVFP4`, `PDL`, `fused`, `overlap` | perf(moe): optimize Blackwell Swap-AB CuTe DSL MoE |
| [#10457](https://github.com/flashinfer-ai/flashinfer/pull/10457) | 2026-12-07 | `CUDA graph`, `KDA`, `fused` | feat(cake_kda): route unbounded-gate and FP32-pool KDA prefill to the prepared launch |
| [#10418](https://github.com/flashinfer-ai/flashinfer/pull/10418) | 2026-12-07 | `FP4`, `NVFP4` | Fix silent corruption in FA2 prefill for 1-byte KV with odd-64 head dims |
| [#10414](https://github.com/flashinfer-ai/flashinfer/pull/10414) | 2026-12-07 | `CUDA graph`, `MoE`, `fused` | perf(moe): add cooperative block kernel for small-batch large-expert trtllm-gen routing |
| [#10408](https://github.com/flashinfer-ai/flashinfer/pull/10408) | 2026-12-07 | `CUDA graph` | fix(autotuner): use canonical cuBLASLt config identity for FP8 TP sync |

## lightseekorg/tokenspeed (92 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#4306](https://github.com/lightseekorg/tokenspeed/pull/4306) | 2026-12-07 | `FP4`, `MiniMax M3`, `MoE`, `NVFP4`, `fused` | feat(minimax): support MiniMax-M3.1-Flash on AMD gfx950 |
| [#4304](https://github.com/lightseekorg/tokenspeed/pull/4304) | 2026-12-07 | `MiniMax M3`, `overlap` | feat(minimax): add AMD support and validation workflow |
| [#4303](https://github.com/lightseekorg/tokenspeed/pull/4303) | 2026-12-07 | `CUDA graph`, `FP4`, `MoE`, `Muse Spark`, `NVFP4`, `fused` | feat(moe): add an opt-in SM107 NVFP4 CuTe FC1 |
| [#4302](https://github.com/lightseekorg/tokenspeed/pull/4302) | 2026-12-07 | `CUDA graph`, `DSpark`, `Kimi K3`, `PDL` | perf(comm): broadcast the sampler's verify outputs in one NVLink hop |
| [#4300](https://github.com/lightseekorg/tokenspeed/pull/4300) | 2026-12-07 | `CUDA graph` | fix(sampling): build full-vocabulary kernels automatically |
| [#4289](https://github.com/lightseekorg/tokenspeed/pull/4289) | 2026-12-07 | `CUDA graph`, `FP4`, `MoE`, `PDL` | feat(sampling): use GVR for vocab shard top-k and drop legacy radix top-k |
| [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) | 2026-12-07 | `CUDA graph`, `DSpark`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4` | perf(dsv41): gfx950 full decode monokernel |
| [#4222](https://github.com/lightseekorg/tokenspeed/pull/4222) | 2026-12-07 | `DSpark`, `DeepSeek V4`, `DeepSeek V4.1`, `MoE`, `fused` | fix(amd): compile every Gluon Petit kernel variant during startup warmup |
| [#4216](https://github.com/lightseekorg/tokenspeed/pull/4216) | 2026-12-07 | `FP4`, `GDN`, `KDA`, `Qwen3.5`, `Qwen3.8`, `Qwen3.8 Flash Next`, `Qwen4` | feat(kernel): add gfx950 GDN replay commit and causal conv1d update kernels |
| [#4215](https://github.com/lightseekorg/tokenspeed/pull/4215) | 2026-12-07 | `FP4`, `GDN`, `KDA`, `Qwen3.5`, `Qwen4`, `fused`, `overlap` | feat(kernel): add gfx950 QSA sparse attention kernels for prefill and verify rows |
| [#4212](https://github.com/lightseekorg/tokenspeed/pull/4212) | 2026-12-07 | `FP4`, `MoE`, `Muse Spark`, `Qwen3.5`, `Qwen4`, `fused` | feat(kernel): fuse softmax top-k routing into the gfx950 MXFP4 A4W4 MoE |
| [#4111](https://github.com/lightseekorg/tokenspeed/pull/4111) | 2026-12-07 | `DFlash` | fix(disk): isolate row faults and fence storage retirement |

## sgl-project/sglang (4,726 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#55911](https://github.com/sgl-project/sglang/pull/55911) | 2026-12-07 | `Inkling`, `MoE`, `Muse Spark`, `fused`, `overlap` | [Feat] [AMD] Quick reduce: row-block reduce-scatter and all-gather (JIT) |
| [#55909](https://github.com/sgl-project/sglang/pull/55909) | 2026-12-07 | `fused`, `overlap` | [Perf] [Apple] mlx: :zap: Implement native Metal paged decode attention over MlxAttentionKVPool |
| [#55908](https://github.com/sgl-project/sglang/pull/55908) | 2026-12-07 | `Qwen3.5` | [Perf] mem_cache: Skip unified allocator profiler ranges when no profiler is active |
| [#55907](https://github.com/sgl-project/sglang/pull/55907) | 2026-12-07 | `Inkling`, `MoE`, `fused` | [Perf] [AMD] Inkling-2-Small: tuned BF16 GEMM rows for gfx950 TP8 |
| [#55906](https://github.com/sgl-project/sglang/pull/55906) | 2026-12-07 | `CUDA graph`, `Inkling` | [Perf] [AMD] inkling2: split-KV decode attention |
| [#55905](https://github.com/sgl-project/sglang/pull/55905) | 2026-12-07 | `Inkling` | [Perf] [AMD] inkling2: single-read attention residual, stacked norm weights read as a view |
| [#55904](https://github.com/sgl-project/sglang/pull/55904) | 2026-12-07 | `Inkling`, `LFM2`, `PDL`, `fused` | [Perf] [AMD] inkling2: tiled extend short convolution with the residual update fused on ROCm |
| [#55903](https://github.com/sgl-project/sglang/pull/55903) | 2026-12-07 | `FP4`, `Inkling`, `MoE`, `Muse Spark`, `NVFP4`, `overlap` | [Perf] [AMD] inkling2: Expert placement that follows the traffic (--enable-eplb) |
| [#55902](https://github.com/sgl-project/sglang/pull/55902) | 2026-12-07 | `CUDA graph`, `Inkling`, `MoE`, `fused` | [Perf] [AMD] inkling2: prefill attention on a Gluon unified-attention kernel on gfx950 |
| [#55901](https://github.com/sgl-project/sglang/pull/55901) | 2026-12-07 | `CUDA graph`, `FP4`, `Inkling`, `MoE`, `NVFP4`, `fused` | [Perf] [AMD] inkling2: Run NVFP4 and MXFP8 experts on AITER's fused MoE, with a fused decode front |
| [#55900](https://github.com/sgl-project/sglang/pull/55900) | 2026-12-07 | `CUDA graph`, `Inkling`, `MoE`, `fused` | [Fix] [AMD] inkling2: Keep router ids in range on non-finite rows |
| [#55898](https://github.com/sgl-project/sglang/pull/55898) | 2026-12-07 | `DeepSeek V4`, `DeepSeek V4.1`, `MLA` | [Test] [NPU] Add CPU unit tests for hybrid linear attention, DSV4.1 A3 kwargs, and DSV4 pool/mHC helpers |

## vllm-project/vllm (5,498 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#72373](https://github.com/vllm-project/vllm/pull/72373) | 2026-12-07 | `MoE`, `overlap` | [ROCm][Step5] Use AITER paged_mqa_logits for the CSA prefill indexer on gfx942 |
| [#72372](https://github.com/vllm-project/vllm/pull/72372) | 2026-12-07 | `CUDA graph`, `DeepSeek V4`, `Hy4`, `overlap` | [Perf][HY4-Flash] Overlap host-offloaded Engram lookups with decoder layers |
| [#72371](https://github.com/vllm-project/vllm/pull/72371) | 2026-12-07 | `FP4`, `NVFP4`, `overlap` | [Offloader] Skip online-quantized meta weights in the prefetch offloader too |
| [#72370](https://github.com/vllm-project/vllm/pull/72370) | 2026-12-07 | `FP4`, `MoE`, `Muse Spark`, `fused` | [Perf][Model] Ergo: fuse QK-norm, RoPE and KV insert |
| [#72366](https://github.com/vllm-project/vllm/pull/72366) | 2026-12-07 | `MoE`, `Qwen4` | [Rust Frontend] Take tiktoken options from the effective model config |
| [#72365](https://github.com/vllm-project/vllm/pull/72365) | 2026-12-07 | `overlap` | [Docs] Refresh Rust workspace and benchmark architecture notes |
| [#72364](https://github.com/vllm-project/vllm/pull/72364) | 2026-12-07 | `DFlash`, `DSpark`, `Qwen3.5`, `Qwen4` | [Model][SpecDecode] Enable auxiliary hidden states and DSpark/DFlash speculative decoding for Qwen4Exp |
| [#72362](https://github.com/vllm-project/vllm/pull/72362) | 2026-12-07 | `CUDA graph` | [Bugfix][Quantization] Keep AutoGPTQ qzeros reloadable |
| [#72358](https://github.com/vllm-project/vllm/pull/72358) | 2026-12-07 | `CUDA graph` | [MM] Add `mm_device_do_resize` for Qwen2.5-VL |
| [#72356](https://github.com/vllm-project/vllm/pull/72356) | 2026-12-07 | `CUDA graph`, `fused` | [Bugfix][Model] Load quantized mistral-format Voxtral Realtime checkpoints |
| [#72355](https://github.com/vllm-project/vllm/pull/72355) | 2026-12-07 | `CUDA graph`, `DSpark`, `DeepSeek V4`, `DeepSeek V4.1` | [Feature][DSpark] Enable adaptive verification with PCP for DeepSeek-V4.1 |
| [#72354](https://github.com/vllm-project/vllm/pull/72354) | 2026-12-07 | `FP4`, `NVFP4`, `Unlimited OCR` | [Bugfix][Model] Voxtral Realtime: fall back to Triton for block-pooled encoder attention |
