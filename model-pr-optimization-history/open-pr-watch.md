# Open PR Watch

Generated: `2026-12-08`.

All open-PR pages were fetched before title/body term filtering.
This is keyword discovery, not complete changed-file relevance or diff review.
Read the linked PR diffs
before changing benchmark, profiler, or model-history guidance.

The scan found 12,137 matching open PRs. Each section shows up to 12, ordered by update date and then PR number, newest first.
Run `python3 tools/check_open_pr_watch.py --output /tmp/open-pr-watch.md` from the repository root for the full live inventory.

## NVIDIA/TensorRT-LLM (849 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#23544](https://github.com/NVIDIA/TensorRT-LLM/pull/23544) | 2026-12-08 | `CUDA graph`, `DFlash`, `FP4`, `Muse Spark`, `NVFP4`, `fused` | [TRTLLM-17994][fix] Muse Spark Open: pass the drafter's inputs through the multimodal wrapper and opt into breakable prefill graphs |
| [#23543](https://github.com/NVIDIA/TensorRT-LLM/pull/23543) | 2026-12-08 | `MoE`, `Muse Spark`, `Qwen3.5` | [None][test] Trim cross-GPU duplicate pre-merge entries on Blackwell |
| [#23542](https://github.com/NVIDIA/TensorRT-LLM/pull/23542) | 2026-12-08 | `CUDA graph`, `MoE` | [None][test] Waive 4 failed cases for main in QA CI |
| [#23541](https://github.com/NVIDIA/TensorRT-LLM/pull/23541) | 2026-12-08 | `CUDA graph`, `DeepSeek V4`, `FP4`, `Kimi K3`, `MoE`, `NVFP4`, `overlap` | [None][test] Waive 13 failed cases for main in QA CI |
| [#23540](https://github.com/NVIDIA/TensorRT-LLM/pull/23540) | 2026-12-08 | `MiniMax M3` | [None][feat] MiniMax-M3.1-Flash: sm_103 TP16 low-latency decode ModelCore |
| [#23538](https://github.com/NVIDIA/TensorRT-LLM/pull/23538) | 2026-12-08 | `CUDA graph`, `fused`, `fusion` | [None][feat] SM90 FP8 rowwise GEMM + all-reduce: per-token x per-channel scales, fused bias, shape-based default tile |
| [#23537](https://github.com/NVIDIA/TensorRT-LLM/pull/23537) | 2026-12-08 | `DeepSeek V4`, `FP4`, `MoE` | [https://nvbugs/7149686][fix] Reduce Python host dispatch overhead in DeepSeek V4 sparse attention, FMHA, and small-M GEMM paths |
| [#23536](https://github.com/NVIDIA/TensorRT-LLM/pull/23536) | 2026-12-08 | `Qwen3.8` | [None][perf] Group FP8 Qwen3.8 verify rows in mixed prefill and verify steps |
| [#23535](https://github.com/NVIDIA/TensorRT-LLM/pull/23535) | 2026-12-08 | `CUDA graph` | [None][perf] Batch M-RoPE position writes for MTP verify groups |
| [#23534](https://github.com/NVIDIA/TensorRT-LLM/pull/23534) | 2026-12-08 | `Qwen3.8`, `Qwen4`, `fused` | [None][perf] Split large-batch QSA decode over FP8 KV caches across two partitions |
| [#23533](https://github.com/NVIDIA/TensorRT-LLM/pull/23533) | 2026-12-08 | `CUDA graph`, `Qwen3.8` | [None][perf] Store paged K/V rows sixteen per program in the Qwen3.8 QSA cache |
| [#23532](https://github.com/NVIDIA/TensorRT-LLM/pull/23532) | 2026-12-08 | `FP4`, `NVFP4`, `Qwen3.8` | [None][perf] Cache Qwen3.8 vision rotary tables per image grid |

## flashinfer-ai/flashinfer (898 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#10524](https://github.com/flashinfer-ai/flashinfer/pull/10524) | 2026-12-08 | `MLA`, `PDL`, `overlap` | fix(xqa): read device-tensor scales after the PDL acquire in the SM90 kernel |
| [#10523](https://github.com/flashinfer-ai/flashinfer/pull/10523) | 2026-12-08 | `CUDA graph`, `FP4`, `NVFP4`, `Qwen3.8`, `overlap` | perf(gemm): small-M NVFP4 tiles for the SM120 b12x dense GEMM |
| [#10522](https://github.com/flashinfer-ai/flashinfer/pull/10522) | 2026-12-08 | `CUDA graph`, `FP4`, `MoE` | test: release captured MoE graphs between profiling cases |
| [#10520](https://github.com/flashinfer-ai/flashinfer/pull/10520) | 2026-12-08 | `FP4`, `MoE`, `NVFP4` | test: preflight SM120 MegaMoE integration prerequisites |
| [#10519](https://github.com/flashinfer-ai/flashinfer/pull/10519) | 2026-12-08 | `CUDA graph`, `FP4`, `MoE` | test: reset CUDA graphs before green-context teardown |
| [#10518](https://github.com/flashinfer-ai/flashinfer/pull/10518) | 2026-12-08 | `FP4`, `MoE`, `NVFP4` | test: qualify SM107 Prims-TS multi-rank cases |
| [#10514](https://github.com/flashinfer-ai/flashinfer/pull/10514) | 2026-12-08 | `FP4`, `MoE`, `NVFP4` | test(moe_ep): hide every GPU from the CPU-only subprocesses |
| [#10505](https://github.com/flashinfer-ai/flashinfer/pull/10505) | 2026-12-08 | `CUDA graph`, `FP4`, `MoE` | fix(autotuner): keep the shared profiling graph pool referenced |
| [#10503](https://github.com/flashinfer-ai/flashinfer/pull/10503) | 2026-12-08 | `MoE`, `fused`, `fusion` | fix(moe): refuse strided x, x_sf or token_final_scales on the default cute_dsl_fused_moe path instead of misreading them |
| [#10502](https://github.com/flashinfer-ai/flashinfer/pull/10502) | 2026-12-08 | `FP4` | fix(gemm): refuse a non-contiguous out in mm_fp4(backend="cute-dsl") instead of writing past the view |
| [#10496](https://github.com/flashinfer-ai/flashinfer/pull/10496) | 2026-12-08 | `CUDA graph`, `KDA` | perf(cake_kda): extend and retune the prepared KDA prefill launch |
| [#10462](https://github.com/flashinfer-ai/flashinfer/pull/10462) | 2026-12-08 | `CUDA graph`, `MLA`, `PDL` | feat(mla): prepared launch-only TRTLLM-GEN dense MLA decode (experimental) |

## lightseekorg/tokenspeed (104 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#4347](https://github.com/lightseekorg/tokenspeed/pull/4347) | 2026-12-08 | `CUDA graph`, `DSpark`, `FP4`, `KDA`, `Kimi K3`, `MoE`, `fused` | perf(kimi-k3): give padded decode rows no routed experts |
| [#4346](https://github.com/lightseekorg/tokenspeed/pull/4346) | 2026-12-08 | `CUDA graph`, `KDA` | perf(kda): optimize retained-history ended-request and overflow fold kernels |
| [#4344](https://github.com/lightseekorg/tokenspeed/pull/4344) | 2026-12-08 | `FP4`, `MLA`, `overlap` | refactor(attention): fold the index-K launch's MLA write through the shared entry |
| [#4343](https://github.com/lightseekorg/tokenspeed/pull/4343) | 2026-12-08 | `CUDA graph`, `DSpark`, `KDA`, `Kimi K3`, `MoE`, `fusion` | perf(k3.1): pad eager prefill to whole Iris row tiles and raise the row caps to 16384 on gfx950 |
| [#4318](https://github.com/lightseekorg/tokenspeed/pull/4318) | 2026-12-08 | `CUDA graph`, `FP4`, `GDN`, `NVFP4`, `Qwen3.8`, `Qwen3.8 Flash Next` | perf(gdn): retain ReplaySSM history and accelerate state folding |
| [#4302](https://github.com/lightseekorg/tokenspeed/pull/4302) | 2026-12-08 | `CUDA graph`, `DSpark`, `Kimi K3`, `PDL` | perf(comm): broadcast the sampler's verify outputs in one NVLink hop |
| [#4275](https://github.com/lightseekorg/tokenspeed/pull/4275) | 2026-12-08 | `CUDA graph`, `DSpark`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `MoE` | perf(dsv41): gfx950 full decode monokernel |
| [#3909](https://github.com/lightseekorg/tokenspeed/pull/3909) | 2026-12-08 | `fused` | feat(scheduler): add wait-round aging for short-prefill-first |
| [#3886](https://github.com/lightseekorg/tokenspeed/pull/3886) | 2026-12-08 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `GLM-5`, `GLM-5.3`, `Kimi K3`, `MLA`, `fused`, `overlap` | feat(kv-cache): MXFP4 MLA latent KV cache for Kimi-K3.1 DSA sparse MLA on gfx950 |
| [#4339](https://github.com/lightseekorg/tokenspeed/pull/4339) | 2026-12-07 | `DeepSeek V4`, `MoE`, `fused` | feat(dsv41): admit attention DP over MoE TP |
| [#4335](https://github.com/lightseekorg/tokenspeed/pull/4335) | 2026-12-07 | `CUDA graph`, `DFlash`, `DSpark`, `Inkling`, `Kimi K3`, `MLA` | perf(dflash): replay an MHA draft's prefill-round block draft from graphs |
| [#4333](https://github.com/lightseekorg/tokenspeed/pull/4333) | 2026-12-07 | `GDN`, `Qwen3.8` | perf(amd): tune hipBLASLt for the Qwen3.8-27B TP1/TP2 GEMMs on gfx950 |

## sgl-project/sglang (4,753 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#56157](https://github.com/sgl-project/sglang/pull/56157) | 2026-12-08 | `CUDA graph`, `DFlash`, `GDN`, `KDA`, `KimiLinear`, `fused` | [Fix] linear-attn: Key KDA fused-accept scratch by request row |
| [#56156](https://github.com/sgl-project/sglang/pull/56156) | 2026-12-08 | `CUDA graph`, `DeepSeek V4`, `GLM-5`, `GLM-5.3`, `MoE` | [Fix] cp: Drop prefill-graph bucket padding in cp_interleave_input_ids |
| [#56152](https://github.com/sgl-project/sglang/pull/56152) | 2026-12-08 | `fused` | [Feat] disaggregation: Allow prefill_complete decode KV allocation for MiniMax sparse pools |
| [#56151](https://github.com/sgl-project/sglang/pull/56151) | 2026-12-08 | `DeepSeek V4`, `GLM-5`, `GLM-5.3`, `Kimi K3` | [CI][NPU] Fix GLM-5.3-Flash router policy and Kimi-K3 32P warmup timeout |
| [#56150](https://github.com/sgl-project/sglang/pull/56150) | 2026-12-08 | `DSpark`, `MiniMax M3`, `fused`, `fusion` | [Perf] [NVIDIA] dspark: Build the top-p accept target probs with a tie-preserving softmax in one kernel call |
| [#56149](https://github.com/sgl-project/sglang/pull/56149) | 2026-12-08 | `DSpark`, `FP4`, `Kimi K3`, `MiniMax M3`, `MoE`, `NVFP4`, `fused` | [Feat] minimax_m3: Support online EPLB on the NVFP4 MegaMoE path |
| [#56146](https://github.com/sgl-project/sglang/pull/56146) | 2026-12-08 | `DSpark`, `MiniMax M3`, `MoE` | [Fix] dspark: Forward the target verify's expert distribution metrics |
| [#56144](https://github.com/sgl-project/sglang/pull/56144) | 2026-12-08 | `CUDA graph`, `DeepSeek V4`, `FP4`, `MoE` | [Deps] deepep: Bump sgl-deep-ep to 0.1.3.post2 |
| [#56142](https://github.com/sgl-project/sglang/pull/56142) | 2026-12-08 | `DSpark`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4` | [Doc] cookbook: Fix DeepSeek-V4.1-Flash recipe selection |
| [#56134](https://github.com/sgl-project/sglang/pull/56134) | 2026-12-08 | `FP4`, `MoE`, `NVFP4`, `fused` | [Fix] quantization: apply routed_scaling_factor in compressed-tensors NVFP4 MoE when not fused in topk |
| [#56132](https://github.com/sgl-project/sglang/pull/56132) | 2026-12-08 | `DSpark`, `overlap` | [Feat] scheduler: Let platforms adopt the FutureMap after graph capture |
| [#56127](https://github.com/sgl-project/sglang/pull/56127) | 2026-12-08 | `fused` | [Fix] hicache: clear the storage backend when a weight update flushes the cache |

## vllm-project/vllm (5,533 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#72616](https://github.com/vllm-project/vllm/pull/72616) | 2026-12-08 | `CUDA graph` | [WIP][Perf][Multimodal] Add encoder CUDA graph support for GLM-ASR |
| [#72615](https://github.com/vllm-project/vllm/pull/72615) | 2026-12-08 | `CUDA graph`, `GDN`, `MLA`, `Qwen3.5`, `Qwen4` | [Model][PCP] Add experimental eager PCP for dense Qwen3.5 |
| [#72614](https://github.com/vllm-project/vllm/pull/72614) | 2026-12-08 | `Qwen3.5` | [Bugfix][DCP] Reuse completed prefill checkpoints in hybrid prefix caching |
| [#72613](https://github.com/vllm-project/vllm/pull/72613) | 2026-12-08 | `FP4`, `MoE`, `Qwen4`, `fused` | [ROCm][Kernel] Add W4A4 MXFP4 MoE decode kernel for RDNA4 |
| [#72611](https://github.com/vllm-project/vllm/pull/72611) | 2026-12-08 | `overlap` | [CI] Mark the Nemotron VL vision LayerNorm tests core_model |
| [#72609](https://github.com/vllm-project/vllm/pull/72609) | 2026-12-08 | `CUDA graph` | [ROCm][Mamba] Fix read-after write hazard in convert_rs_fp16x2 causing test_replayssm_standard_decode_stochastic_rounding to fail in Triton 3.9 for ROCm 10.2 |
| [#72607](https://github.com/vllm-project/vllm/pull/72607) | 2026-12-08 | `DeepSeek V4`, `DeepSeek V4.1`, `GLM-5`, `GLM-5.2`, `GLM-5.3`, `KDA`, `Kimi K3`, `MLA`, `MoE`, `fusion` | [ROCm][Disagg][CI] Add GLM-5.3 and Kimi-K3.1-Pro to MoRIIO model catalog |
| [#72606](https://github.com/vllm-project/vllm/pull/72606) | 2026-12-08 | `CUDA graph`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `MoE`, `NVFP4`, `PDL`, `Qwen3.8`, `Qwen3.8 Flash Next`, `Qwen4`, `fused`, `fusion`, `overlap` | [Perf][MoE] qwen4_mega_moe: fused CuTeDSL MoE backend for Qwen3.8-Flash-Next NVFP4 on DEP2/4/8, on by default |
| [#72605](https://github.com/vllm-project/vllm/pull/72605) | 2026-12-08 | `DSpark`, `FP4`, `MiniMax M3`, `MoE`, `fused`, `fusion` | [ROCm][Perf][MiniMax-M3] Native Triton router GEMM for FP32 router weights on gfx1250 |
| [#72604](https://github.com/vllm-project/vllm/pull/72604) | 2026-12-08 | `DeepSeek V4`, `MoE`, `Qwen4` | [XPU] Make the torch.cuda.Event shim a class so Event annotations evaluate |
| [#72601](https://github.com/vllm-project/vllm/pull/72601) | 2026-12-08 | `DeepSeek V4`, `Inkling` | [Bugfix][Structured Output] K2 Horizon: report <ifm\|tool_calls> as an implicit reasoning end |
| [#72600](https://github.com/vllm-project/vllm/pull/72600) | 2026-12-08 | `MoE` | [CI] Add optional p5en EFA jobs for DeepEP v2 and NIXL |
