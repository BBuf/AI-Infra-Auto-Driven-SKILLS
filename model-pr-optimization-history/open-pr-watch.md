# Open PR Watch

Generated: `2026-12-12`.

All open-PR pages were fetched before title/body term filtering.
This is keyword discovery, not complete changed-file relevance or diff review.
Read the linked PR diffs
before changing benchmark, profiler, or model-history guidance.

The scan found 12,584 matching open PRs. Each section shows up to 12, ordered by update date and then PR number, newest first.
Run `python3 tools/check_open_pr_watch.py --output /tmp/open-pr-watch.md` from the repository root for the full live inventory.

## NVIDIA/TensorRT-LLM (843 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#23855](https://github.com/NVIDIA/TensorRT-LLM/pull/23855) | 2026-12-12 | `DFlash`, `Kimi K3`, `MoE`, `overlap` | [#23712][perf] Kimi K3.1: map adaptive slots across 1..2048 rows in Rubin routing and prime adaptive variants |
| [#23854](https://github.com/NVIDIA/TensorRT-LLM/pull/23854) | 2026-12-12 | `DeepSeek V4`, `Kimi K3`, `MoE` | [#23712][fix] Adaptive EPLB: unify decode calibration, cancelable stats rendezvous, and per-forward window pricing |
| [#23851](https://github.com/NVIDIA/TensorRT-LLM/pull/23851) | 2026-12-12 | `CUDA graph`, `MLA`, `MiniMax M3`, `PDL` | [None][feat] Integrate PrimTS unified workspace and per-run K/V APIs (flashinfer#10597) |
| [#23850](https://github.com/NVIDIA/TensorRT-LLM/pull/23850) | 2026-12-12 | `FP4`, `GLM-5`, `GLM-5.2`, `MLA` | [https://nvbugs/7216063][fix] Suppress trtllm-gen FMHA GenLog info stdout on precompiled cubin paths |
| [#23849](https://github.com/NVIDIA/TensorRT-LLM/pull/23849) | 2026-12-12 | `MiniMax-H3` | [None][feat] DeCo-Attention: MoT shared attention enablement via key tile ordering |
| [#23847](https://github.com/NVIDIA/TensorRT-LLM/pull/23847) | 2026-12-12 | `Qwen3.5` | [TRTLLM-18698][feat] Qwen3.5 fp8 sm120 TP4 default for Modeling V2 |
| [#23846](https://github.com/NVIDIA/TensorRT-LLM/pull/23846) | 2026-12-12 | `overlap` | [None][perf] VisualGen: start ffmpeg first and feed it frames group by group |
| [#23845](https://github.com/NVIDIA/TensorRT-LLM/pull/23845) | 2026-12-12 | `MiniMax-H3`, `fused`, `fusion` | [None][perf] MiniMax-H3: FA4 tail split, gate_up work slots, per-request row-timestep plan |
| [#23843](https://github.com/NVIDIA/TensorRT-LLM/pull/23843) | 2026-12-12 | `KDA`, `Kimi K3` | [https://nvbugs/7169034][fix] Test the Kimi K3.1 KDA metadata against values worked out from the batch |
| [#23839](https://github.com/NVIDIA/TensorRT-LLM/pull/23839) | 2026-12-12 | `DFlash`, `fused` | [TRTLLM-18391][fix] Follow-up to spec-dec logprobs |
| [#23836](https://github.com/NVIDIA/TensorRT-LLM/pull/23836) | 2026-12-12 | `CUDA graph`, `FP4`, `NVFP4`, `fused`, `overlap` | [None][feat] VisualGen Modeling V2: FLUX.3-klein NVFP4 sm_107 tp1 target with fused kernels and Klein Base mode |
| [#23835](https://github.com/NVIDIA/TensorRT-LLM/pull/23835) | 2026-12-12 | `MiniMax-H3` | [None][test] Reduce VisualGen pre-merge CI time via worker-pool reuse, 2-GPU sharding, and right-sizing |

## flashinfer-ai/flashinfer (944 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#10778](https://github.com/flashinfer-ai/flashinfer/pull/10778) | 2026-12-12 | `CUDA graph` | perf(attention): route small-page (1/2/4/8) paged prefill to cuDNN on B200/B300 |
| [#10777](https://github.com/flashinfer-ai/flashinfer/pull/10777) | 2026-12-12 | `GDN` | fix(gdn): return a zero final state for zero-length sequences in cake_gdn non-CP prefill |
| [#10776](https://github.com/flashinfer-ai/flashinfer/pull/10776) | 2026-12-12 | `CUDA graph`, `MLA`, `overlap` | fix(attention): double-buffer pinned workspace in POD, block-sparse, BatchAttention, and MLA planners |
| [#10775](https://github.com/flashinfer-ai/flashinfer/pull/10775) | 2026-12-12 | `MoE` | fix(autotuner): load the cold-L2 flush kernel before the delay kernel |
| [#10773](https://github.com/flashinfer-ai/flashinfer/pull/10773) | 2026-12-12 | `MoE` | test(comm): check the BF16 TRT-LLM baseline norm against its own residual in the Cake finalize test |
| [#10769](https://github.com/flashinfer-ai/flashinfer/pull/10769) | 2026-12-12 | `CUDA graph`, `FP4`, `MLA`, `MoE`, `PDL`, `fused` | feat(attn_scores): PrimsTS selective MQA TopK backend for prefill and paged decode |
| [#10767](https://github.com/flashinfer-ai/flashinfer/pull/10767) | 2026-12-12 | `CUDA graph` | auto: take cuDNN for paged decode at pages 2/4 on SM100/SM103; harden plan recovery |
| [#10765](https://github.com/flashinfer-ai/flashinfer/pull/10765) | 2026-12-12 | `MoE` | test(comm): collect comm tests on a host without an NVIDIA driver |
| [#10764](https://github.com/flashinfer-ai/flashinfer/pull/10764) | 2026-12-12 | `FP4`, `MoE` | perf(moe_ep): bound shared expert work for Rubin Decode |
| [#10763](https://github.com/flashinfer-ai/flashinfer/pull/10763) | 2026-12-12 | `FP4`, `MoE`, `NVFP4`, `fused`, `fusion` | feat(moe_ep): wire Blackwell GenPhase shared experts |
| [#10762](https://github.com/flashinfer-ai/flashinfer/pull/10762) | 2026-12-12 | `FP4`, `NVFP4`, `fused` | fix(norm): fused_rmsnorm_silu NVFP4 divides by the stored block scale |
| [#10761](https://github.com/flashinfer-ai/flashinfer/pull/10761) | 2026-12-12 | `FP4`, `MoE`, `NVFP4` | perf(moe_ep): stage Rubin prefill combine |

## lightseekorg/tokenspeed (121 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#4583](https://github.com/lightseekorg/tokenspeed/pull/4583) | 2026-12-12 | `MLA` | fix(model_loader): barrier on Gloo after checkpoint reads |
| [#4581](https://github.com/lightseekorg/tokenspeed/pull/4581) | 2026-12-12 | `DSpark`, `FP4`, `MoE`, `fused` | perf(dsv41): accelerate Ascend 950DT decode indexing, RoPE scatter an… |
| [#4579](https://github.com/lightseekorg/tokenspeed/pull/4579) | 2026-12-12 | `CUDA graph`, `FP4`, `MoE`, `NVFP4`, `fused` | feat(moe): serve NVFP4 experts across two GPU locality domains |
| [#4578](https://github.com/lightseekorg/tokenspeed/pull/4578) | 2026-12-12 | `CUDA graph`, `DSpark`, `DeepSeek V4`, `DeepSeek V4.1`, `FP4`, `Kimi K3`, `MoE` | perf(dsv41): fuse the gfx950 decode MoE preparation, shared expert and wo_a launches |
| [#4577](https://github.com/lightseekorg/tokenspeed/pull/4577) | 2026-12-12 | `DFlash`, `FP4`, `GLM-5`, `GLM-5.2`, `Kimi K2.5`, `MoE`, `NVFP4`, `fused` | refactor(models): build the DeepSeek-V3 backbone on BaseTransformerModel |
| [#4576](https://github.com/lightseekorg/tokenspeed/pull/4576) | 2026-12-12 | `GDN` | perf(gdn): add opt-in FlashInfer retained-state verification |
| [#4575](https://github.com/lightseekorg/tokenspeed/pull/4575) | 2026-12-12 | `FP4`, `GDN`, `MoE`, `PDL` | fix(flashinfer): fail loud where the FlashInfer adapters would silently degrade |
| [#4574](https://github.com/lightseekorg/tokenspeed/pull/4574) | 2026-12-12 | `GLM-5`, `GLM-5.3`, `MoE` | perf(moe): pick the A4W4 decode stage 1 from GLM-5.3-Flash routing |
| [#4573](https://github.com/lightseekorg/tokenspeed/pull/4573) | 2026-12-12 | `CUDA graph`, `DSpark`, `DeepSeek V4`, `DeepSeek V4.1`, `MoE`, `fused`, `fusion`, `overlap` | perf(dsv41): fuse the gfx950 decode all-reduces with the mHC post through an Iris Lamport two-shot |
| [#4572](https://github.com/lightseekorg/tokenspeed/pull/4572) | 2026-12-12 | `CUDA graph`, `GDN` | perf: prefetch seeded convolution history during GDN verify |
| [#4571](https://github.com/lightseekorg/tokenspeed/pull/4571) | 2026-12-12 | `MLA`, `overlap` | refactor(kernel-test): clean up Python lint, typing, and logging in tokenspeed-kernel tests |
| [#4570](https://github.com/lightseekorg/tokenspeed/pull/4570) | 2026-12-12 | `MLA`, `MoE`, `overlap` | refactor(test): clean up Python lint, typing, and logging in repository and runtime tests |

## sgl-project/sglang (5,038 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#57497](https://github.com/sgl-project/sglang/pull/57497) | 2026-12-12 | `Inkling` | [Fix] serving_chat: Neutralize literal native mm placeholders in message text |
| [#57496](https://github.com/sgl-project/sglang/pull/57496) | 2026-12-12 | `CUDA graph`, `MoE`, `fusion` | [Feat] zaya: Add Zaya1.5 AR support, zyphra_xml parser, and cookbook |
| [#57494](https://github.com/sgl-project/sglang/pull/57494) | 2026-12-12 | `MoE` | [feat] [NPU] new megamoe kernel attached in NPU |
| [#57493](https://github.com/sgl-project/sglang/pull/57493) | 2026-12-12 | `CUDA graph`, `FP4`, `MoE`, `NVFP4`, `fused` | [Fix] moe: Allow hybrid EP and TP for FlashInfer CuTe DSL with standard dispatch |
| [#57492](https://github.com/sgl-project/sglang/pull/57492) | 2026-12-12 | `Qwen3.8` | [Perf] pd: Batch deferred KV destination D2H readback and reuse admission stats in DecodePreallocQueue |
| [#57491](https://github.com/sgl-project/sglang/pull/57491) | 2026-12-12 | `Qwen3.8`, `overlap` | [Perf] pd: Make decode KV offload token bookkeeping incremental and use batched native hashing |
| [#57490](https://github.com/sgl-project/sglang/pull/57490) | 2026-12-12 | `overlap` | [Feat] radix-tree: Build an rlib so other crates can link the tree core |
| [#57488](https://github.com/sgl-project/sglang/pull/57488) | 2026-12-12 | `Inkling`, `KDA`, `MoE`, `fused` | [Test] [AMD] inkling2: Work around hipBLASLt summation order in the wo_ud test on ROCm 7.2 |
| [#57483](https://github.com/sgl-project/sglang/pull/57483) | 2026-12-12 | `MiniMax-H3`, `fusion` | [Perf] diffusion/registry: Import only the native pipeline a server serves |
| [#57480](https://github.com/sgl-project/sglang/pull/57480) | 2026-12-12 | `CUDA graph`, `FP4`, `Kimi K3`, `MoE`, `fused` | [Perf] [AMD] moe/k3-a8w4: Speed up gate/up loads and use non-temporal last-use weight loads on gfx950 |
| [#57479](https://github.com/sgl-project/sglang/pull/57479) | 2026-12-12 | `DFlash`, `FP4`, `NVFP4`, `Qwen3.8`, `Qwen4` | [Doc] cookbook: Prefetch the Qwen4-35B-A3B and Qwen3.8-27B checkpoints on RTX PRO 6000 |
| [#57478](https://github.com/sgl-project/sglang/pull/57478) | 2026-12-12 | `CUDA graph`, `MoE`, `Qwen3.5` | [Fix] qwen: Accept embedding overrides on Qwen3-VL/Qwen3.5 and load trained classifier score.bias |

## vllm-project/vllm (5,638 matches)

| PR | Updated | Matched terms | Title |
| --- | --- | --- | --- |
| [#73837](https://github.com/vllm-project/vllm/pull/73837) | 2026-12-12 | `overlap` | [Bugfix][Frontend][LoRA] Release per-name LoRA locks once unused |
| [#73831](https://github.com/vllm-project/vllm/pull/73831) | 2026-12-12 | `CUDA graph`, `DFlash`, `DSpark`, `Inkling`, `fused` | [Bugfix][SpecDecode] Fix DFlash 1M wrap-around overwrite, unzeroed block_table tail, and missing replay_start |
| [#73830](https://github.com/vllm-project/vllm/pull/73830) | 2026-12-12 | `DSpark`, `DeepSeek V4`, `DeepSeek V4.1`, `MLA`, `fused`, `overlap` | [Bugfix][DeepSeek-V4.1] Cap prefill KV workspace below 2 GiB and harden 1M sparse/indexer bounds |
| [#73829](https://github.com/vllm-project/vllm/pull/73829) | 2026-12-12 | `overlap` | [Bugfix] Reject binary frames in realtime speech WebSocket instead of crashing |
| [#73825](https://github.com/vllm-project/vllm/pull/73825) | 2026-12-12 | `MoE`, `Qwen3.5`, `Qwen4` | [Quantization] Auto-disable DeepGEMM for Qwen4 block-FP8 MoE on SM120 |
| [#73824](https://github.com/vllm-project/vllm/pull/73824) | 2026-12-12 | `overlap` | [Bugfix][Audio] Reject non-positive audio chunk sizes |
| [#73822](https://github.com/vllm-project/vllm/pull/73822) | 2026-12-12 | `CUDA graph`, `DFlash` | [Attention][FA3] Only cap num_splits for FULL CUDA graph batches |
| [#73821](https://github.com/vllm-project/vllm/pull/73821) | 2026-12-12 | `overlap` | [Bugfix][KV Connector][Mooncake] Avoid unnecessary read leases during save deduplication |
| [#73819](https://github.com/vllm-project/vllm/pull/73819) | 2026-12-12 | `MoE`, `fused` | [Bugfix][Distributed] Fail fast when nixl_ep backend is selected without the nixl_ep package |
| [#73818](https://github.com/vllm-project/vllm/pull/73818) | 2026-12-12 | `DSpark`, `Qwen3.8`, `fused` | [Spec Decode] Add use_confidence_head to opt out of the confidence head |
| [#73815](https://github.com/vllm-project/vllm/pull/73815) | 2026-12-12 | `MoE` | [Bugfix][Model] Construct audio and FOPE layers under no_init_weights |
| [#73813](https://github.com/vllm-project/vllm/pull/73813) | 2026-12-12 | `Inkling` | [Bugfix][Parser] Record quotes as the argument scan's last character |
