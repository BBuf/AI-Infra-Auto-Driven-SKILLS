# SGLang Gemma 4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Google/Gemma4.mdx` | [#44851](https://github.com/sgl-project/sglang/pull/44851), [#46816](https://github.com/sgl-project/sglang/pull/46816), [#49511](https://github.com/sgl-project/sglang/pull/49511) |
| `docs/src/snippets/configs/google/gemma4.jsx` | no retained PR matched this path |
| `python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp` | [#53022](https://github.com/sgl-project/sglang/pull/53022) |
| `python/sglang/kernels/ops/layernorm/gemma4_fused_ops.py` | no retained PR matched this path |
| `python/sglang/kernels/ops/moe/gemma4_routing.py` | no retained PR matched this path |
| `python/sglang/srt/arg_groups/model_overrides/gemma4.py` | [#41293](https://github.com/sgl-project/sglang/pull/41293) |
| `python/sglang/srt/dllm/algorithm/gemma4_renoise.py` | [#49782](https://github.com/sgl-project/sglang/pull/49782), [#58734](https://github.com/sgl-project/sglang/pull/58734) |
| `python/sglang/srt/function_call/gemma4_detector.py` | [#21952](https://github.com/sgl-project/sglang/pull/21952), [#48034](https://github.com/sgl-project/sglang/pull/48034), [#51592](https://github.com/sgl-project/sglang/pull/51592), [#51616](https://github.com/sgl-project/sglang/pull/51616), [#52648](https://github.com/sgl-project/sglang/pull/52648), [#55284](https://github.com/sgl-project/sglang/pull/55284), [#56534](https://github.com/sgl-project/sglang/pull/56534), [#57523](https://github.com/sgl-project/sglang/pull/57523) |
| `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` | [#48563](https://github.com/sgl-project/sglang/pull/48563), [#50002](https://github.com/sgl-project/sglang/pull/50002), [#50228](https://github.com/sgl-project/sglang/pull/50228) |
| `python/sglang/srt/models/gemma4_causal.py` | [#21952](https://github.com/sgl-project/sglang/pull/21952), [#22498](https://github.com/sgl-project/sglang/pull/22498), [#23280](https://github.com/sgl-project/sglang/pull/23280), [#24048](https://github.com/sgl-project/sglang/pull/24048), [#24436](https://github.com/sgl-project/sglang/pull/24436), [#24696](https://github.com/sgl-project/sglang/pull/24696), [#25054](https://github.com/sgl-project/sglang/pull/25054), [#25284](https://github.com/sgl-project/sglang/pull/25284), [#26026](https://github.com/sgl-project/sglang/pull/26026), [#26147](https://github.com/sgl-project/sglang/pull/26147), [#26502](https://github.com/sgl-project/sglang/pull/26502), [#27471](https://github.com/sgl-project/sglang/pull/27471), ... (23 total) |
| `python/sglang/srt/models/gemma4_mm.py` | [#21952](https://github.com/sgl-project/sglang/pull/21952), [#22498](https://github.com/sgl-project/sglang/pull/22498), [#24048](https://github.com/sgl-project/sglang/pull/24048), [#24436](https://github.com/sgl-project/sglang/pull/24436), [#24696](https://github.com/sgl-project/sglang/pull/24696), [#25054](https://github.com/sgl-project/sglang/pull/25054), [#25284](https://github.com/sgl-project/sglang/pull/25284), [#26147](https://github.com/sgl-project/sglang/pull/26147), [#27471](https://github.com/sgl-project/sglang/pull/27471), [#31672](https://github.com/sgl-project/sglang/pull/31672), [#42019](https://github.com/sgl-project/sglang/pull/42019), [#44399](https://github.com/sgl-project/sglang/pull/44399), ... (19 total) |
| `python/sglang/srt/models/gemma4_mtp.py` | [#24436](https://github.com/sgl-project/sglang/pull/24436), [#26026](https://github.com/sgl-project/sglang/pull/26026), [#32440](https://github.com/sgl-project/sglang/pull/32440) |
| `python/sglang/srt/models/gemma4_unified.py` | [#35809](https://github.com/sgl-project/sglang/pull/35809), [#51829](https://github.com/sgl-project/sglang/pull/51829) |
| `python/sglang/srt/models/gemma_common/gemma4_audio.py` | no retained PR matched this path |
| `python/sglang/srt/models/gemma_common/gemma4_vision.py` | no retained PR matched this path |
| `python/sglang/srt/multimodal/processors/gemma4.py` | [#21952](https://github.com/sgl-project/sglang/pull/21952), [#26320](https://github.com/sgl-project/sglang/pull/26320), [#51717](https://github.com/sgl-project/sglang/pull/51717) |
| `python/sglang/srt/multimodal/processors/gemma4_unified.py` | no retained PR matched this path |
| `python/sglang/srt/multimodal/processors/gemma4_validation.py` | [#51829](https://github.com/sgl-project/sglang/pull/51829) |
| `test/registered/attention/test_gemma4_swa_triton_oob_regression.py` | no retained PR matched this path |
| `test/registered/attention/test_gemma4_unified_swa_virtual_ids.py` | no retained PR matched this path |
| `test/registered/cpu/test_gemma4_26b.py` | no retained PR matched this path |
| `test/registered/e2e/models/test_gemma4_fp8_per_expert_loading.py` | no retained PR matched this path |
| `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` | [#48563](https://github.com/sgl-project/sglang/pull/48563), [#50228](https://github.com/sgl-project/sglang/pull/50228), [#52126](https://github.com/sgl-project/sglang/pull/52126) |
| `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` | [#48563](https://github.com/sgl-project/sglang/pull/48563), [#49160](https://github.com/sgl-project/sglang/pull/49160), [#49346](https://github.com/sgl-project/sglang/pull/49346), [#50002](https://github.com/sgl-project/sglang/pull/50002), [#50228](https://github.com/sgl-project/sglang/pull/50228), [#50941](https://github.com/sgl-project/sglang/pull/50941), [#55519](https://github.com/sgl-project/sglang/pull/55519) |
| `test/registered/kernels/ops/layernorm/test_gemma4_qkv_norm.py` | no retained PR matched this path |
| `test/registered/kernels/ops/moe/test_gemma4_expert_activation.py` | no retained PR matched this path |
| `test/registered/kernels/ops/moe/test_gemma4_fused_routing.py` | no retained PR matched this path |
| `test/registered/pp/test_pp_gemma4.py` | no retained PR matched this path |
| `test/registered/spec/test_gemma4_dflash_31b_extra.py` | [#27471](https://github.com/sgl-project/sglang/pull/27471) |
| `test/registered/spec/test_gemma4_mtp_31b_extra.py` | [#24552](https://github.com/sgl-project/sglang/pull/24552), [#27101](https://github.com/sgl-project/sglang/pull/27101) |
| `test/registered/unit/dllm/algorithm/test_gemma4_sampling_cuda.py` | no retained PR matched this path |
| `test/registered/unit/dllm/test_gemma4_renoise.py` | [#58734](https://github.com/sgl-project/sglang/pull/58734) |
| `test/registered/unit/models/test_gemma4_language_model_only.py` | [#49511](https://github.com/sgl-project/sglang/pull/49511) |
| `test/registered/unit/models/test_gemma4_vision_pooling.py` | [#51615](https://github.com/sgl-project/sglang/pull/51615) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 54
- Extra PRs preserved from existing docs: 23
- Total PRs in this document: 77
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-04-07 | [#21952](https://github.com/sgl-project/sglang/pull/21952) | merged | [New Model] Gemma 4 | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_audio.py` |
| 2026-04-10 | [#22079](https://github.com/sgl-project/sglang/pull/22079) | merged | [nvidia] Gemma4 nvfp4 fix | `python/sglang/srt/layers/attention/triton_ops/extend_attention.py` |
| 2026-04-16 | [#21569](https://github.com/sgl-project/sglang/pull/21569) | merged | Upgrade transformers to 5.5.3 and refactor hf_transformers_utils into subpackage | `python/sglang/srt/utils/hf_transformers/tokenizer.py`, `python/sglang/srt/configs/qwen3_5.py`, `python/sglang/srt/configs/step3p5.py` |
| 2026-04-17 | [#22408](https://github.com/sgl-project/sglang/pull/22408) | merged | [CI] Adding Gemma 4 to Nightly CI | `test/registered/eval/test_vlms_mmmu_eval.py` |
| 2026-05-04 | [#24048](https://github.com/sgl-project/sglang/pull/24048) | merged | [VLM] Optimize Gemma4 VLM with PCG and fuse RMSNorm + residual add + scalar | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py` |
| 2026-05-05 | [#24433](https://github.com/sgl-project/sglang/pull/24433) | merged | Gemma4-mtp cookbook | `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`, `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` |
| 2026-05-07 | [#24436](https://github.com/sgl-project/sglang/pull/24436) | merged | [Gemma 4] Adding MTP support | `python/sglang/srt/models/gemma4_mtp.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py` |
| 2026-05-10 | [#24696](https://github.com/sgl-project/sglang/pull/24696) | merged | [Gemma4] Optimize Gemm4 with fused Q/K/V RMSNorm + per-expert FP8 ckpt loader | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py` |
| 2026-05-17 | [#25006](https://github.com/sgl-project/sglang/pull/25006) | merged | Enable trtllm_mha as gemma4 default attn backend. | `python/sglang/srt/server_args.py` |
| 2026-05-18 | [#25547](https://github.com/sgl-project/sglang/pull/25547) | merged | Respect user override for Gemma4 attention backend | `python/sglang/srt/server_args.py` |
| 2026-05-19 | [#25284](https://github.com/sgl-project/sglang/pull/25284) | merged | Support Gemma4 Pipeline Parallelism | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py` |
| 2026-05-21 | [#25054](https://github.com/sgl-project/sglang/pull/25054) | merged | Support Gemma4 MoE NVFP4 | `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py` |
| 2026-05-21 | [#25983](https://github.com/sgl-project/sglang/pull/25983) | merged | feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext | `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/model_executor/cuda_graph_runner.py`, `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` |
| 2026-05-22 | [#24751](https://github.com/sgl-project/sglang/pull/24751) | merged | fix(mm): make multimodal data loading non-blocking to prevent health check stalls | `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/processors/internvl.py`, `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-05-23 | [#26026](https://github.com/sgl-project/sglang/pull/26026) | merged | [bug fix] Fix 3 issues when using Gemma4 MTP | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mtp.py` |
| 2026-05-28 | [#24552](https://github.com/sgl-project/sglang/pull/24552) | merged | [Gemma4] Add test for MTP models | `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`, `test/registered/spec/test_gemma4_mtp_31b_extra.py` |
| 2026-05-29 | [#26653](https://github.com/sgl-project/sglang/pull/26653) | merged | test: stabilize Gemma4 26B-A4B MTP GSM8K test with deterministic inference + tuned threshold | `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` |
| 2026-05-31 | [#26799](https://github.com/sgl-project/sglang/pull/26799) | merged | Apply gemma's position offset out-of-place instead of in-place | `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/environ.py` |
| 2026-06-02 | [#26502](https://github.com/sgl-project/sglang/pull/26502) | merged | perf(gemma4): single-launch fused router (topk + softmax + scale) | `python/sglang/srt/models/gemma4_causal.py` |
| 2026-06-02 | [#27082](https://github.com/sgl-project/sglang/pull/27082) | merged | test: disable test_gemma4_mtp_26b_a4b_extra from CI | `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` |
| 2026-06-03 | [#27101](https://github.com/sgl-project/sglang/pull/27101) | merged | [Gemma4] Use hard GSM8K accuracy floor for 31B MTP test | `test/registered/spec/test_gemma4_mtp_31b_extra.py` |
| 2026-06-03 | [#27167](https://github.com/sgl-project/sglang/pull/27167) | merged | [Model] Support encoder-free unified Text/Vision/Audio model | `python/sglang/srt/models/gemma4_unified.py`, `python/sglang/srt/multimodal/processors/gemma4_unified.py`, `python/sglang/srt/models/gemma4_mtp.py` |
| 2026-06-03 | [#27171](https://github.com/sgl-project/sglang/pull/27171) | merged | [Docs] Update unified Text/Vision/Audio model cookbook: install + sgl-eval accuracy | `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-06-04 | [#27287](https://github.com/sgl-project/sglang/pull/27287) | merged | docs(cookbook): add Docker install option for Gemma 4 | `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-06-05 | [#23280](https://github.com/sgl-project/sglang/pull/23280) | merged | [XPU] Enable Gemma 4 E2B / E4B / 31B/ 26B-A4B on Intel XPU | `python/sglang/srt/models/gemma4_causal.py` |
| 2026-06-05 | [#27321](https://github.com/sgl-project/sglang/pull/27321) | merged | docs(cookbook): restore Gemma 4 transformers commit pin | `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-06-05 | [#27396](https://github.com/sgl-project/sglang/pull/27396) | merged | Cookbook for QAT | `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`, `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-06-06 | [#26588](https://github.com/sgl-project/sglang/pull/26588) | merged | Optimize Gemma4 H200 MoE and extend attention | `python/sglang/srt/layers/gemma4_fused_ops.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200_down.json` |
| 2026-06-09 | [#26320](https://github.com/sgl-project/sglang/pull/26320) | merged | fix(gemma4): register image/video/audio token_regex for HF-expanded prompts | `python/sglang/srt/multimodal/processors/gemma4.py` |
| 2026-06-12 | [#26147](https://github.com/sgl-project/sglang/pull/26147) | merged | [NPU] Add Gemma4 Sliding Window Attention support on Ascend backend | `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py` |
| 2026-06-17 | [#27471](https://github.com/sgl-project/sglang/pull/27471) | merged | add dflash gemma4 support | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `test/registered/spec/test_gemma4_dflash_31b_extra.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py` |
| 2026-06-19 | [#28697](https://github.com/sgl-project/sglang/pull/28697) | merged | [docs] Add B300 cookbook deployment options | `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` |
| 2026-06-25 | [#29252](https://github.com/sgl-project/sglang/pull/29252) | merged | Tune Gemma4 26B-A4B B200 memory recipe | `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`, `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-06-25 | [#29266](https://github.com/sgl-project/sglang/pull/29266) | merged | Sync Gemma4 hardware table with Blackwell recipes | `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-07-19 | [#31672](https://github.com/sgl-project/sglang/pull/31672) | merged | fix(gemma4): prevent attention mask offset overflow | `python/sglang/srt/models/gemma4_mm.py` |
| 2026-08-17 | [#22498](https://github.com/sgl-project/sglang/pull/22498) | merged | [CPU] Add support for Gemma4 on Xeon | `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_vision.py` |
| 2026-08-19 | [#32440](https://github.com/sgl-project/sglang/pull/32440) | merged | fix(gemma4): quantize MTP bridge projections | `python/sglang/srt/models/gemma4_mtp.py` |
| 2026-09-15 | [#35809](https://github.com/sgl-project/sglang/pull/35809) | merged | fix(gemma4): set lm_head_is_tied for Gemma4UnifiedForConditionalGeneration | `python/sglang/srt/models/gemma4_unified.py` |
| 2026-10-03 | [#42311](https://github.com/sgl-project/sglang/pull/42311) | merged | [Refactor] Build the ZAYA1, IQuest-Q1 and Gemma 4 decoders from stage boundaries | `python/sglang/srt/models/gemma4_causal.py` |
| 2026-10-10 | [#42019](https://github.com/sgl-project/sglang/pull/42019) | merged | [Gemma4][Attention] Enable Gemma4 FA4 on SM90 with head-dim 512 support | `python/sglang/srt/models/gemma4_mm.py` |
| 2026-11-02 | [#46816](https://github.com/sgl-project/sglang/pull/46816) | merged | [Fix] [Intel] gemma4: Bidirectional image attention on the intel_xpu backend | `python/sglang/srt/models/gemma4_mm.py`, `docs/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-11-06 | [#44399](https://github.com/sgl-project/sglang/pull/44399) | merged | [Feat] gemma4: per-layer attention backend | `python/sglang/srt/models/gemma4_mm.py` |
| 2026-11-06 | [#41635](https://github.com/sgl-project/sglang/pull/41635) | merged | [Feat] gemma4: Add out-of-tree MoE expert executor selection | `python/sglang/srt/models/gemma4_causal.py` |
| 2026-11-07 | [#48563](https://github.com/sgl-project/sglang/pull/48563) | merged | [Perf] [NVIDIA] gemma4: fuse the TP all-reduce with the layer epilogue and FP8 quant on NVLink multicast | `python/sglang/srt/layers/communication/gemma4_ar_fusion.py`, `python/sglang/srt/models/gemma4_causal.py`, `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` |
| 2026-11-09 | [#49160](https://github.com/sgl-project/sglang/pull/49160) | merged | [Test] gemma4: Stop the AR fusion test from deadlocking on a tolerance miss | `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` |
| 2026-11-09 | [#46663](https://github.com/sgl-project/sglang/pull/46663) | merged | [Fix] gemma4: Fix Bolt E4B and Gemma4 prefill CUDA graphs | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py` |
| 2026-11-10 | [#49346](https://github.com/sgl-project/sglang/pull/49346) | merged | [Test] gemma4: Cover the multimem.ld_reduce rounding in the AR fusion residual check | `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` |
| 2026-11-10 | [#41293](https://github.com/sgl-project/sglang/pull/41293) | merged | [Fix] gemma4: Honor OOT attention defaults | `python/sglang/srt/arg_groups/model_overrides/gemma4.py` |
| 2026-11-15 | [#50002](https://github.com/sgl-project/sglang/pull/50002) | merged | [Perf] [NVIDIA] gemma4: write o_proj/down_proj partials straight into the AR-fusion symmetric buffer | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/layers/communication/gemma4_ar_fusion.py`, `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` |
| 2026-11-16 | [#49511](https://github.com/sgl-project/sglang/pull/49511) | merged | [Feat] gemma4: Support --language-model-only | `test/registered/unit/models/test_gemma4_language_model_only.py`, `python/sglang/srt/models/gemma4_mm.py`, `docs/cookbook/autoregressive/Google/Gemma4.mdx` |
| 2026-11-17 | [#50941](https://github.com/sgl-project/sglang/pull/50941) | merged | [Fix] gemma4: Feed the AR fusion test's DeepGEMM UE8M0 weight scales on Blackwell | `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` |
| 2026-11-19 | [#50228](https://github.com/sgl-project/sglang/pull/50228) | merged | [Perf] [NVIDIA] gemma4: run the fused all-reduce sites for decode batches inside the decode CUDA graphs | `python/sglang/srt/layers/communication/gemma4_ar_fusion.py`, `python/sglang/srt/models/gemma4_causal.py`, `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` |
| 2026-11-20 | [#47824](https://github.com/sgl-project/sglang/pull/47824) | merged | [Fix] [Intel] gemma4: Enable GPTQ INT4 inference on CPU | `python/sglang/srt/models/gemma4_causal.py` |
| 2026-11-20 | [#51615](https://github.com/sgl-project/sglang/pull/51615) | merged | [Fix] gemma4: Exclude padding and preserve range during vision pooling | `test/registered/unit/models/test_gemma4_vision_pooling.py`, `python/sglang/srt/models/gemma4_vision.py` |
| 2026-11-20 | [#51718](https://github.com/sgl-project/sglang/pull/51718) | merged | [Fix] gemma4: Keep valid vision patches when pooling is skipped | `python/sglang/srt/models/gemma4_vision.py` |
| 2026-11-20 | [#51616](https://github.com/sgl-project/sglang/pull/51616) | merged | [Fix] function_call: Preserve text between and after Gemma 4 tool calls | `python/sglang/srt/function_call/gemma4_detector.py` |
| 2026-11-20 | [#51592](https://github.com/sgl-project/sglang/pull/51592) | merged | [Fix] function_call: Use call order for Gemma4 streaming tool indices | `python/sglang/srt/function_call/gemma4_detector.py` |
| 2026-11-21 | [#52126](https://github.com/sgl-project/sglang/pull/52126) | merged | [Fix] jit: Import the rotation helper from marker.timing in the Gemma4 AR fusion benchmark | `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` |
| 2026-11-28 | [#51778](https://github.com/sgl-project/sglang/pull/51778) | merged | [Fix] gemma4: Scope Triton image masks to sliding layers | `python/sglang/srt/models/gemma4_mm.py` |
| 2026-12-01 | [#48034](https://github.com/sgl-project/sglang/pull/48034) | merged | [Fix] function_call: Parse null and exponent numbers in Gemma4 tool calls | `python/sglang/srt/function_call/gemma4_detector.py` |
| 2026-12-02 | [#49782](https://github.com/sgl-project/sglang/pull/49782) | merged | [Fix] [Intel] gemma4-diffusion: Serve DiffusionGemma on Intel XPU | `python/sglang/srt/dllm/algorithm/gemma4_renoise.py` |
| 2026-12-02 | [#51829](https://github.com/sgl-project/sglang/pull/51829) | merged | [Fix] gemma4: Reject malformed vision features before scheduling | `python/sglang/srt/multimodal/processors/gemma4_validation.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_unified.py` |
| 2026-12-02 | [#51717](https://github.com/sgl-project/sglang/pull/51717) | merged | [Fix] gemma4: Keep source timestamps for sampled video frames | `python/sglang/srt/multimodal/processors/gemma4.py` |
| 2026-12-03 | [#44851](https://github.com/sgl-project/sglang/pull/44851) | merged | [Feat] gemma4: Support encoder-free text serving | `docs/cookbook/autoregressive/Google/Gemma4.mdx`, `docs/src/snippets/autoregressive/gemma4-deployment.jsx`, `python/sglang/srt/managers/tokenizer_manager.py` |
| 2026-12-03 | [#53022](https://github.com/sgl-project/sglang/pull/53022) | merged | [Perf] [CPU] gemma4: Fuse attention, FFN, and MoE routing operators | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp` |
| 2026-12-03 | [#52081](https://github.com/sgl-project/sglang/pull/52081) | merged | [Fix] gemma4: Make DFlash drafts work on a Gemma-4 target | `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py` |
| 2026-12-05 | [#55519](https://github.com/sgl-project/sglang/pull/55519) | merged | [Test] gemma4: Give the AR fusion final-site check the ld_reduce rounding bound | `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` |
| 2026-12-10 | [#56377](https://github.com/sgl-project/sglang/pull/56377) | merged | [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for Llama-3.1, Gemma-4, EmbeddingGemma2, and Ornith-1.0 | `docs/src/snippets/autoregressive/gemma4-deployment.jsx` |
| 2026-12-11 | [#55284](https://github.com/sgl-project/sglang/pull/55284) | merged | [Fix] function_call: Flush Gemma 4 text held for a partial tool marker | `python/sglang/srt/function_call/gemma4_detector.py` |
| 2026-12-11 | [#52648](https://github.com/sgl-project/sglang/pull/52648) | merged | [Fix] function_call: Drop Gemma 4 tool calls cut off by max_tokens | `python/sglang/srt/function_call/gemma4_detector.py` |
| 2026-12-13 | [#51884](https://github.com/sgl-project/sglang/pull/51884) | merged | [Fix] gemma4: Scope FA4 image masks to sliding-window layers | `python/sglang/srt/models/gemma4_mm.py` |
| 2026-12-16 | [#56534](https://github.com/sgl-project/sglang/pull/56534) | merged | [Fix] gemma4: Preserve tool strings with a missing opening delimiter | `python/sglang/srt/function_call/gemma4_detector.py` |
| 2026-12-18 | [#55186](https://github.com/sgl-project/sglang/pull/55186) | merged | [Fix] [Intel] gemma4: Fix router RMSNorm scaling on CPU | `python/sglang/srt/models/gemma4_causal.py` |
| 2026-12-19 | [#58734](https://github.com/sgl-project/sglang/pull/58734) | merged | [Perf] dllm: Generalize CPU-GPU overlap scheduling to LowConfidence, JointThreshold, Gemma4Renoise and new dllm algorithms | `python/sglang/srt/dllm/algorithm/gemma4_renoise.py`, `test/registered/unit/dllm/test_gemma4_renoise.py` |
| 2026-12-22 | [#57523](https://github.com/sgl-project/sglang/pull/57523) | merged | [Fix] function_call: Keep literal mentions in Gemma4 prose | `python/sglang/srt/function_call/gemma4_detector.py` |
| 2026-12-24 | [#52981](https://github.com/sgl-project/sglang/pull/52981) | merged | [Perf] [NVIDIA] kv-cache: fuse the fp8 K/V cast into the pool store and write fp8 q from the RoPE kernel (Gemma-4) | `python/sglang/srt/models/gemma4_causal.py` |

## Per-PR Diff Audit Cards

### PR #21952 - [New Model] Gemma 4

- Link: https://github.com/sgl-project/sglang/pull/21952
- Status/date: merged / 2026-04-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`, `python/sglang/srt/models/gemma4_audio.py`, `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_vision.py` and 6 files; associated commits `2813cb6d9a5b`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 35 files, +6007/-70, 6694 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[New Model] Gemma 4"; model line: Gemma 4; category: model implementation change; main diff: `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_audio.py`; technical summary: Covers "[New Model] Gemma 4"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_audio.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` added +1009/-0 (1009 lines); hunks: -0,0 +1,1009; symbols: get_attention_sliding_window_size, Gemma4Router, __init__, fuse_scale, touching `get_attention_sliding_window_size, Gemma4Router, __init__`; `python/sglang/srt/models/gemma4_mm.py` added +878/-0 (878 lines); hunks: -0,0 +1,878; symbols: Gemma4ImagePixelInputs, Gemma4AudioInputs, Gemma4MultimodalEmbedder, __init__, touching `Gemma4ImagePixelInputs, Gemma4AudioInputs, Gemma4MultimodalEmbedder`; `python/sglang/srt/models/gemma4_audio.py` added +873/-0 (873 lines); hunks: -0,0 +1,873; symbols: Gemma4AudioRelativePositionEmbedding, __init__, _get_timing_signal_1d_pos, _relative_shift, touching `Gemma4AudioRelativePositionEmbedding, __init__, _get_timing_signal_1d_pos`; `python/sglang/srt/models/gemma4_vision.py` added +599/-0 (599 lines); hunks: -0,0 +1,599; symbols: _rotate_half, _apply_rotary, Gemma4VisionRotaryEmbedding, __init__, touching `_rotate_half, _apply_rotary, Gemma4VisionRotaryEmbedding`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` added +1009/-0 (1009 lines); hunks: -0,0 +1,1009; symbols: get_attention_sliding_window_size, Gemma4Router, __init__, fuse_scale
  - `python/sglang/srt/models/gemma4_mm.py` added +878/-0 (878 lines); hunks: -0,0 +1,878; symbols: Gemma4ImagePixelInputs, Gemma4AudioInputs, Gemma4MultimodalEmbedder, __init__
  - `python/sglang/srt/models/gemma4_audio.py` added +873/-0 (873 lines); hunks: -0,0 +1,873; symbols: Gemma4AudioRelativePositionEmbedding, __init__, _get_timing_signal_1d_pos, _relative_shift
  - `python/sglang/srt/models/gemma4_vision.py` added +599/-0 (599 lines); hunks: -0,0 +1,599; symbols: _rotate_half, _apply_rotary, Gemma4VisionRotaryEmbedding, __init__
  - `python/sglang/srt/function_call/gemma4_detector.py` added +445/-0 (445 lines); hunks: -0,0 +1,445; symbols: _parse_gemma4_value, _parse_gemma4_array, _parse_gemma4_args, _find_matching_brace
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -0,0 +1,1009 @@
+# Copyright 2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -0,0 +1,878 @@
+# Copyright 2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/gemma4_audio.py
@@ -0,0 +1,873 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` added +1009/-0; `python/sglang/srt/models/gemma4_mm.py` added +878/-0; `python/sglang/srt/models/gemma4_audio.py` added +873/-0; `python/sglang/srt/models/gemma4_vision.py` added +599/-0; `python/sglang/srt/function_call/gemma4_detector.py` added +445/-0; `python/sglang/srt/multimodal/processors/gemma4.py` added +145/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/function_call/test_function_call_parser.py`, `test/registered/unit/parser/test_reasoning_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22079 - [nvidia] Gemma4 nvfp4 fix

- Link: https://github.com/sgl-project/sglang/pull/22079
- Status/date: merged / 2026-04-10
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +8/-0, 15 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[nvidia] Gemma4 nvfp4 fix"; model line: Gemma 4; category: bug fix; main diff: `python/sglang/srt/layers/attention/triton_ops/extend_attention.py`; technical summary: Covers "[nvidia] Gemma4 nvfp4 fix"; the main implementation surface is `python/sglang/srt/layers/attention/triton_ops/extend_attention.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/attention/triton_ops/extend_attention.py` modified +8/-0 (8 lines); hunks: -72,6 +72,14 @@ def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):; symbols: _get_block_sizes_for_extend_attention, touching `_get_block_sizes_for_extend_attention`.
- Code diff details:
  - `python/sglang/srt/layers/attention/triton_ops/extend_attention.py` modified +8/-0 (8 lines); hunks: -72,6 +72,14 @@ def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):; symbols: _get_block_sizes_for_extend_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/triton_ops/extend_attention.py
@@ -72,6 +72,14 @@ def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):
+        elif _is_cuda and CUDA_CAPABILITY[0] == 10:
+            # Blackwell data-center architecture (GB200, B200, sm_100a)
+            # sm_100a has different register constraints from Hopper; Hopper block sizes
+            # cause PTX register exhaustion (>255 regs) for large head dims (Lq=512).
+            if Lq <= 256:
+                BLOCK_M, BLOCK_N = (64, 64)
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/attention/triton_ops/extend_attention.py` modified +8/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/triton_ops/extend_attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21569 - Upgrade transformers to 5.5.3 and refactor hf_transformers_utils into subpackage

- Link: https://github.com/sgl-project/sglang/pull/21569
- Status/date: merged / 2026-04-16
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 18 files, +2838/-1515, 4528 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Upgrade transformers to 5.5.3 and refactor hf_transformers_utils into subpackage"; model line: Gemma 4; category: model implementation change; main diff: `python/sglang/srt/utils/hf_transformers/tokenizer.py`, `python/sglang/srt/configs/qwen3_5.py`, `python/sglang/srt/configs/step3p5.py`; technical summary: Covers "Upgrade transformers to 5.5.3 and refactor hf_transformers_utils into subpackage"; the main implementation surface is `python/sglang/srt/utils/hf_transformers/tokenizer.py`, `python/sglang/srt/configs/qwen3_5.py`, `python/sglang/srt/configs/step3p5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/utils/hf_transformers/tokenizer.py` added +551/-0 (551 lines); hunks: -0,0 +1,551; symbols: _load_tokenizer_by_declared_class, declared, mapping, like, touching `_load_tokenizer_by_declared_class, declared, mapping`; `python/sglang/srt/configs/qwen3_5.py` modified +16/-0 (16 lines); hunks: -8,6 +8,9 @@ class Qwen3_5VisionConfig(Qwen3VLVisionConfig):; -109,14 +112,27 @@ def __init__(; symbols: Qwen3_5VisionConfig, __init__, Qwen3_5TextConfig, Qwen3_5MoeVisionConfig, touching `Qwen3_5VisionConfig, __init__, Qwen3_5TextConfig`; `python/sglang/srt/configs/step3p5.py` modified +9/-0 (9 lines); hunks: -94,4 +94,13 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/qwen3_vl.py` modified +7/-1 (8 lines); hunks: -1091,9 +1091,15 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/utils/hf_transformers/tokenizer.py` added +551/-0 (551 lines); hunks: -0,0 +1,551; symbols: _load_tokenizer_by_declared_class, declared, mapping, like
  - `python/sglang/srt/configs/qwen3_5.py` modified +16/-0 (16 lines); hunks: -8,6 +8,9 @@ class Qwen3_5VisionConfig(Qwen3VLVisionConfig):; -109,14 +112,27 @@ def __init__(; symbols: Qwen3_5VisionConfig, __init__, Qwen3_5TextConfig, Qwen3_5MoeVisionConfig
  - `python/sglang/srt/configs/step3p5.py` modified +9/-0 (9 lines); hunks: -94,4 +94,13 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/qwen3_vl.py` modified +7/-1 (8 lines); hunks: -1091,9 +1091,15 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/utils/hf_transformers_utils.py` modified +3/-1480 (1483 lines); hunks: -11,1484 +11,7; symbols: download_from_hf, get_rope_config, _patch_text_config, get_hf_text_config
- Key code excerpts:

```diff
diff -- python/sglang/srt/utils/hf_transformers/tokenizer.py
@@ -0,0 +1,551 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/configs/qwen3_5.py
@@ -8,6 +8,9 @@ class Qwen3_5VisionConfig(Qwen3VLVisionConfig):
+    def __init__(self, **kwargs):
+        super().__init__(**kwargs)
@@ -109,14 +112,27 @@ def __init__(
+    def __init__(self, **kwargs):
+        super().__init__(**kwargs)
+    def __init__(self, **kwargs):
diff -- python/sglang/srt/configs/step3p5.py
@@ -94,4 +94,13 @@ def __init__(
```

- Reviewed files:
  - runtime: `python/sglang/srt/utils/hf_transformers/tokenizer.py` added +551/-0; `python/sglang/srt/configs/qwen3_5.py` modified +16/-0; `python/sglang/srt/configs/step3p5.py` modified +9/-0; `python/sglang/srt/models/qwen3_vl.py` modified +7/-1; `python/sglang/srt/utils/hf_transformers_utils.py` modified +3/-1480; `python/sglang/srt/utils/hf_transformers/compat.py` added +458/-0
  - tests: `test/registered/unit/utils/test_hf_transformers.py` added +586/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/utils/test_hf_transformers.py`, `test/registered/vlm/test_vlm_input_format.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22408 - [CI] Adding Gemma 4 to Nightly CI

- Link: https://github.com/sgl-project/sglang/pull/22408
- Status/date: merged / 2026-04-17
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +6/-3, 17 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CI] Adding Gemma 4 to Nightly CI"; model line: Gemma 4; category: docs/tests/CI; main diff: `test/registered/eval/test_vlms_mmmu_eval.py`; technical summary: Covers "[CI] Adding Gemma 4 to Nightly CI"; the main implementation surface is `test/registered/eval/test_vlms_mmmu_eval.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/eval/test_vlms_mmmu_eval.py` modified +6/-3 (9 lines); hunks: -33,10 +33,13.
- Code diff details:
  - `test/registered/eval/test_vlms_mmmu_eval.py` modified +6/-3 (9 lines); hunks: -33,10 +33,13
- Key code excerpts:

```diff
diff -- test/registered/eval/test_vlms_mmmu_eval.py
@@ -33,10 +33,13 @@
-    ModelLaunchSettings("google/gemma-3-4b-it"): ModelEvalMetrics(0.360, 10.9),
+    ModelLaunchSettings("google/gemma-4-E4B-it"): ModelEvalMetrics(0.26, 15.0),
-        "google/gemma-3n-E4B-it", extra_args=["--tp=2"]
-    ): ModelEvalMetrics(0.270, 17.7),
+        "google/gemma-4-26B-A4B-it", extra_args=["--tp=2"]
+    ): ModelEvalMetrics(0.27, 22.3),
```

- Reviewed files:
  - tests: `test/registered/eval/test_vlms_mmmu_eval.py` modified +6/-3
- Risk and verification: The diff ships test coverage in `test/registered/eval/test_vlms_mmmu_eval.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #24048 - [VLM] Optimize Gemma4 VLM with PCG and fuse RMSNorm + residual add + scalar

- Link: https://github.com/sgl-project/sglang/pull/24048
- Status/date: merged / 2026-05-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `e5c58eb9d627`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +158/-6, 223 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[VLM] Optimize Gemma4 VLM with PCG and fuse RMSNorm + residual add + scalar"; model line: Gemma 4; category: performance/backend optimization; main diff: `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; technical summary: Covers "[VLM] Optimize Gemma4 VLM with PCG and fuse RMSNorm + residual add + scalar"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` modified +29/-2 (31 lines); hunks: -27,7 +27,10; -545,12 +548,36 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/gemma4_mm.py` modified +20/-0 (20 lines); hunks: -224,6 +224,26 @@ def __init__(; symbols: __init__, model, satisfies, __setattr__, touching `__init__, model, satisfies`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +29/-2 (31 lines); hunks: -27,7 +27,10; -545,12 +548,36 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gemma4_mm.py` modified +20/-0 (20 lines); hunks: -224,6 +224,26 @@ def __init__(; symbols: __init__, model, satisfies, __setattr__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -27,7 +27,10 @@
-from sglang.srt.layers.gemma4_fused_ops import gemma_rmsnorm_residual_scalar
+from sglang.srt.layers.gemma4_fused_ops import (
+    gemma_dual_rmsnorm_residual_scalar,
+    gemma_rmsnorm_residual_scalar,
+)
@@ -545,12 +548,36 @@ def forward(
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -224,6 +224,26 @@ def __init__(
+    @property
+    def model(self):
+        # Alias .model to .language_model so this class satisfies the piecewise
+        # CUDA graph gate (which checks `hasattr(model, "model")`). Implemented
+        # as a property to avoid registering a duplicate submodule in
+        # `_modules`, which would double state_dict keys and disturb
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +29/-2; `python/sglang/srt/models/gemma4_mm.py` modified +20/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/gemma4_fused_ops.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24433 - Gemma4-mtp cookbook

- Link: https://github.com/sgl-project/sglang/pull/24433
- Status/date: merged / 2026-05-05
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +84/-7, 166 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Gemma4-mtp cookbook"; model line: Gemma 4; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`, `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`; technical summary: Covers "Gemma4-mtp cookbook"; the main implementation surface is `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`, `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +61/-6 (67 lines); hunks: -94,6 +94,7 @@ For the full Docker setup and other installation methods, plea...; -159,6 +160,60 @@ sglang serve --model-path google/gemma-4-26B-A4B-it \; `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +23/-1 (24 lines); hunks: -41,6 +41,15 @@ export const Gemma4Deployment = () => {; -68,7 +77,7 @@ export const Gemma4Deployment = () => {.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +61/-6 (67 lines); hunks: -94,6 +94,7 @@ For the full Docker setup and other installation methods, plea...; -159,6 +160,60 @@ sglang serve --model-path google/gemma-4-26B-A4B-it \
  - `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +23/-1 (24 lines); hunks: -41,6 +41,15 @@ export const Gemma4Deployment = () => {; -68,7 +77,7 @@ export const Gemma4Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Google/Gemma4.mdx
@@ -94,6 +94,7 @@ For the full Docker setup and other installation methods, please refer to the [o
+- **Speculative Decoding (MTP)**: Each Gemma 4 variant ships with a paired `*-assistant` draft model that enables NEXTN multi-token prediction. Enable it via the selector above, o
@@ -159,6 +160,60 @@ sglang serve --model-path google/gemma-4-26B-A4B-it \
+#### Speculative Decoding (MTP) Server Commands
+Each Gemma 4 variant ships with a paired `*-assistant` draft model for NEXTN multi-token prediction. Use the commands below to enable MTP for the corresponding target model. These
+'''bash Command
+# Gemma 4 E2B + MTP
diff -- docs_new/src/snippets/autoregressive/gemma4-deployment.jsx
@@ -41,6 +41,15 @@ export const Gemma4Deployment = () => {
+    speculative: {
+      name: 'speculative',
+      title: 'Speculative Decoding (MTP)',
+      condition: (values) => !['mi300x'].includes(values.hardware),
+      items: [
+        { id: 'disabled', label: 'Disabled', subtitle: 'Baseline', default: true },
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +61/-6; `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +23/-1
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`, `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #24436 - [Gemma 4] Adding MTP support

- Link: https://github.com/sgl-project/sglang/pull/24436
- Status/date: merged / 2026-05-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_mtp.py`; associated commits `d2c1034163cd`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +1949/-7, 2060 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Gemma 4] Adding MTP support"; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/gemma4_mtp.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`; technical summary: Covers "[Gemma 4] Adding MTP support"; the main implementation surface is `python/sglang/srt/models/gemma4_mtp.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_mtp.py` added +398/-0 (398 lines); hunks: -0,0 +1,398; symbols: _get_text_config, _resolve_target_text_model, Gemma4AssistantForCausalLM, __init__, touching `_get_text_config, _resolve_target_text_model, Gemma4AssistantForCausalLM`; `python/sglang/srt/models/gemma4_mm.py` modified +5/-0 (5 lines); hunks: -256,6 +256,11 @@ def pad_input_ids(; symbols: pad_input_ids, get_input_embeddings, get_embed_and_head, get_attention_sliding_window_size, touching `pad_input_ids, get_input_embeddings, get_embed_and_head`; `python/sglang/srt/models/gemma4_causal.py` modified +3/-0 (3 lines); hunks: -878,6 +878,9 @@ def __init__(; symbols: __init__, get_input_embeddings, get_embed_and_head, get_attention_sliding_window_size, touching `__init__, get_input_embeddings, get_embed_and_head`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mtp.py` added +398/-0 (398 lines); hunks: -0,0 +1,398; symbols: _get_text_config, _resolve_target_text_model, Gemma4AssistantForCausalLM, __init__
  - `python/sglang/srt/models/gemma4_mm.py` modified +5/-0 (5 lines); hunks: -256,6 +256,11 @@ def pad_input_ids(; symbols: pad_input_ids, get_input_embeddings, get_embed_and_head, get_attention_sliding_window_size
  - `python/sglang/srt/models/gemma4_causal.py` modified +3/-0 (3 lines); hunks: -878,6 +878,9 @@ def __init__(; symbols: __init__, get_input_embeddings, get_embed_and_head, get_attention_sliding_window_size
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mtp.py
@@ -0,0 +1,398 @@
+# Copyright 2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -256,6 +256,11 @@ def pad_input_ids(
+    def get_embed_and_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
+        # Gemma 4 multimodal ties its LM head to the text embed_tokens
+        embed = self.language_model.embed_tokens.weight
+        return embed, embed
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -878,6 +878,9 @@ def __init__(
+    def get_embed_and_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
+        return self.model.embed_tokens.weight, self.lm_head.weight
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_mtp.py` added +398/-0; `python/sglang/srt/models/gemma4_mm.py` modified +5/-0; `python/sglang/srt/models/gemma4_causal.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24696 - [Gemma4] Optimize Gemm4 with fused Q/K/V RMSNorm + per-expert FP8 ckpt loader

- Link: https://github.com/sgl-project/sglang/pull/24696
- Status/date: merged / 2026-05-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `d3fd91ed9726`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +317/-15, 369 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Gemma4] Optimize Gemm4 with fused Q/K/V RMSNorm + per-expert FP8 ckpt loader"; model line: Gemma 4; category: performance/backend optimization; main diff: `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; technical summary: Covers "[Gemma4] Optimize Gemm4 with fused Q/K/V RMSNorm + per-expert FP8 ckpt loader"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` modified +58/-15 (73 lines); hunks: -29,6 +29,7; -339,22 +340,64 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/gemma4_mm.py` modified +35/-0 (35 lines); hunks: -787,6 +787,41 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +58/-15 (73 lines); hunks: -29,6 +29,7; -339,22 +340,64 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gemma4_mm.py` modified +35/-0 (35 lines); hunks: -787,6 +787,41 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: load_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -29,6 +29,7 @@
+    gemma_qkv_rmsnorm,
@@ -339,22 +340,64 @@ def forward(
-        q = q.unflatten(-1, (self.num_heads, self.head_dim))
-        q = self.q_norm(q)
-        q = q.flatten(-2, -1)
-        # Check if we should use shared KV cache
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -787,6 +787,41 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            # Per-expert checkpoint format used by compressed-tensors / FP8
+            # (e.g. RedHatAI/*-FP8-Dynamic). Each expert is stored as a
+            # separate key with shape (out, in):
+            #   experts.<id>.gate_proj.{weight,weight_scale}
+            #   experts.<id>.up_proj.{weight,weight_scale}
+            #   experts.<id>.down_proj.{weight,weight_scale}
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +58/-15; `python/sglang/srt/models/gemma4_mm.py` modified +35/-0
- Risk and verification: The diff ships test coverage in `test/registered/models/test_gemma4_fp8_per_expert_loading.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25006 - Enable trtllm_mha as gemma4 default attn backend.

- Link: https://github.com/sgl-project/sglang/pull/25006
- Status/date: merged / 2026-05-17
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +6/-2, 16 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Enable trtllm_mha as gemma4 default attn backend."; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/server_args.py`; technical summary: Covers "Enable trtllm_mha as gemma4 default attn backend."; the main implementation surface is `python/sglang/srt/server_args.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/server_args.py` modified +6/-2 (8 lines); hunks: -2192,9 +2192,13 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments, touching `_handle_model_specific_adjustments`.
- Code diff details:
  - `python/sglang/srt/server_args.py` modified +6/-2 (8 lines); hunks: -2192,9 +2192,13 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments
- Key code excerpts:

```diff
diff -- python/sglang/srt/server_args.py
@@ -2192,9 +2192,13 @@ def _handle_model_specific_adjustments(self):
-            if self.is_attention_backend_not_set():
+            if is_sm100_supported():
+                self.attention_backend = "trtllm_mha"
+            else:
-                logger.info("Use triton as default attention backend for Gemma4")
+            logger.info(
```

- Reviewed files:
  - runtime: `python/sglang/srt/server_args.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/server_args.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25547 - Respect user override for Gemma4 attention backend

- Link: https://github.com/sgl-project/sglang/pull/25547
- Status/date: merged / 2026-05-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +22/-5, 35 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Respect user override for Gemma4 attention backend"; model line: Gemma 4; category: model implementation change; main diff: `python/sglang/srt/server_args.py`; technical summary: Covers "Respect user override for Gemma4 attention backend"; the main implementation surface is `python/sglang/srt/server_args.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/server_args.py` modified +22/-5 (27 lines); hunks: -2192,12 +2192,29 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments, touching `_handle_model_specific_adjustments`.
- Code diff details:
  - `python/sglang/srt/server_args.py` modified +22/-5 (27 lines); hunks: -2192,12 +2192,29 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments
- Key code excerpts:

```diff
diff -- python/sglang/srt/server_args.py
@@ -2192,12 +2192,29 @@ def _handle_model_specific_adjustments(self):
-            if is_sm100_supported():
-                self.attention_backend = "trtllm_mha"
+            default_attention_backend = (
+                "trtllm_mha" if is_sm100_supported() else "triton"
+            )
+            if self.is_attention_backend_not_set():
```

- Reviewed files:
  - runtime: `python/sglang/srt/server_args.py` modified +22/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/server_args.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25284 - Support Gemma4 Pipeline Parallelism

- Link: https://github.com/sgl-project/sglang/pull/25284
- Status/date: merged / 2026-05-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `4c0ce0345d0d`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +487/-68, 867 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support Gemma4 Pipeline Parallelism"; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; technical summary: Covers "Support Gemma4 Pipeline Parallelism"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` modified +212/-34 (246 lines); hunks: -14,7 +14,7; -25,6 +25,7; symbols: get_attention_sliding_window_size, pp_filter_load_weight, Gemma4Router, __init__, touching `get_attention_sliding_window_size, pp_filter_load_weight, Gemma4Router`; `python/sglang/srt/models/gemma4_mm.py` modified +133/-33 (166 lines); hunks: -28,11 +28,14; -43,13 +46,17; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +212/-34 (246 lines); hunks: -14,7 +14,7; -25,6 +25,7; symbols: get_attention_sliding_window_size, pp_filter_load_weight, Gemma4Router, __init__
  - `python/sglang/srt/models/gemma4_mm.py` modified +133/-33 (166 lines); hunks: -28,11 +28,14; -43,13 +46,17; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -14,7 +14,7 @@
-from typing import Iterable, List, Optional, Set, Tuple
+from typing import Iterable, List, Optional, Set, Tuple, Union
@@ -25,6 +25,7 @@
+    get_pp_group,
@@ -45,8 +46,9 @@
+from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -28,11 +28,14 @@
+from sglang.srt.distributed import get_pp_group
+from sglang.srt.layers.utils import PPMissingLayer
+from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
@@ -43,13 +46,17 @@
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
+from sglang.srt.model_executor.forward_batch_info import (
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +212/-34; `python/sglang/srt/models/gemma4_mm.py` modified +133/-33
- Risk and verification: The diff ships test coverage in `python/sglang/test/test_utils.py`, `test/registered/distributed/test_pp_single_node.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25054 - Support Gemma4 MoE NVFP4

- Link: https://github.com/sgl-project/sglang/pull/25054
- Status/date: merged / 2026-05-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `847cbada9c42`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +271/-118, 605 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support Gemma4 MoE NVFP4"; model line: Gemma 4; category: performance/backend optimization; main diff: `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`; technical summary: Covers "Support Gemma4 MoE NVFP4"; the main implementation surface is `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_mm.py` modified +88/-61 (149 lines); hunks: -33,6 +33,7; -817,6 +818,27 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: load_weights, touching `load_weights`; `python/sglang/srt/models/gemma4_causal.py` modified +81/-27 (108 lines); hunks: -42,6 +42,7; -1140,14 +1141,31 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights, touching `load_weights`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +88/-61 (149 lines); hunks: -33,6 +33,7; -817,6 +818,27 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: load_weights
  - `python/sglang/srt/models/gemma4_causal.py` modified +81/-27 (108 lines); hunks: -42,6 +42,7; -1140,14 +1141,31 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -33,6 +33,7 @@
+from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
@@ -817,6 +818,27 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+        # Per-expert checkpoint format used by compressed-tensors / FP8
+        # (e.g. RedHatAI/*-FP8-Dynamic) and by ModelOpt NVFP4
+        # (e.g. nvidia/Gemma-4-*-NVFP4). Each expert is stored as a
+        # separate key with shape (out, in):
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -42,6 +42,7 @@
+from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
@@ -1140,14 +1141,31 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
-        expert_params_mapping = [
+        fused_expert_params_mapping = [
+        # Per-expert checkpoint format used by compressed-tensors / FP8
+        # (e.g. RedHatAI/*-FP8-Dynamic) and by ModelOpt NVFP4
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +88/-61; `python/sglang/srt/models/gemma4_causal.py` modified +81/-27
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/moe/cutlass_moe.py`, `python/sglang/srt/layers/moe/moe_runner/flashinfer_trtllm.py`, `python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a8_fp8_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25983 - feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext

- Link: https://github.com/sgl-project/sglang/pull/25983
- Status/date: merged / 2026-05-21
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 77 files, +1227/-905, 5236 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext"; model line: Gemma 4; category: performance/backend optimization; main diff: `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/model_executor/cuda_graph_runner.py`, `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`; technical summary: Covers "feat(model_runner): remove pool/backend refs from ForwardBatch via ForwardContext"; the main implementation surface is `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/model_executor/cuda_graph_runner.py`, `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/model_executor/model_runner.py` modified +107/-84 (191 lines); hunks: -146,6 +146,11; -2638,9 +2643,6 @@ def get_spec_info():; symbols: get_spec_info, run_once, maybe_init_ngram_embedding, forward_decode, touching `get_spec_info, run_once, maybe_init_ngram_embedding`; `python/sglang/srt/model_executor/cuda_graph_runner.py` modified +70/-67 (137 lines); hunks: -65,6 +65,7; -1016,9 +1017,6 @@ def capture_one_batch_size(; symbols: capture_one_batch_size, run_once, touching `capture_one_batch_size, run_once`; `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` modified +60/-58 (118 lines); hunks: -58,6 +58,7; -387,9 +388,6 @@ def warmup_compile(self, num_tokens: int):; symbols: warmup_compile, _cache_loc_dtype, capture_one_batch_size, touching `warmup_compile, _cache_loc_dtype, capture_one_batch_size`; `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +43/-44 (87 lines); hunks: -80,6 +80,11; -449,9 +454,9 @@ def _get_topk_paged(; symbols: _get_topk_paged, _get_topk_ragged, _get_topk_ragged_with_cp, touching `_get_topk_paged, _get_topk_ragged, _get_topk_ragged_with_cp`.
- Code diff details:
  - `python/sglang/srt/model_executor/model_runner.py` modified +107/-84 (191 lines); hunks: -146,6 +146,11; -2638,9 +2643,6 @@ def get_spec_info():; symbols: get_spec_info, run_once, maybe_init_ngram_embedding, forward_decode
  - `python/sglang/srt/model_executor/cuda_graph_runner.py` modified +70/-67 (137 lines); hunks: -65,6 +65,7; -1016,9 +1017,6 @@ def capture_one_batch_size(; symbols: capture_one_batch_size, run_once
  - `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` modified +60/-58 (118 lines); hunks: -58,6 +58,7; -387,9 +388,6 @@ def warmup_compile(self, num_tokens: int):; symbols: warmup_compile, _cache_loc_dtype, capture_one_batch_size
  - `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +43/-44 (87 lines); hunks: -80,6 +80,11; -449,9 +454,9 @@ def _get_topk_paged(; symbols: _get_topk_paged, _get_topk_ragged, _get_topk_ragged_with_cp
  - `python/sglang/srt/model_executor/forward_context.py` added +84/-0 (84 lines); hunks: -0,0 +1,84; symbols: ForwardContext, set_forward_context, has_forward_context, get_forward_context
- Key code excerpts:

```diff
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -146,6 +146,11 @@
+from sglang.srt.model_executor.forward_context import (
+    ForwardContext,
+    forward_context,
+    has_forward_context,
+)
@@ -2638,9 +2643,6 @@ def get_spec_info():
diff -- python/sglang/srt/model_executor/cuda_graph_runner.py
@@ -65,6 +65,7 @@
+from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
@@ -1016,9 +1017,6 @@ def capture_one_batch_size(
-            req_to_token_pool=self.model_runner.req_to_token_pool,
-            token_to_kv_pool=self.model_runner.token_to_kv_pool,
-            attn_backend=attn_backend,
@@ -1040,85 +1038,90 @@ def capture_one_batch_size(
diff -- python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py
@@ -58,6 +58,7 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/model_executor/model_runner.py` modified +107/-84; `python/sglang/srt/model_executor/cuda_graph_runner.py` modified +70/-67; `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` modified +60/-58; `python/sglang/srt/layers/attention/dsa/dsa_indexer.py` modified +43/-44; `python/sglang/srt/model_executor/forward_context.py` added +84/-0; `python/sglang/srt/model_executor/cpu_graph_runner.py` modified +39/-38
- Risk and verification: The diff ships test coverage in `test/manual/attention/test_flashattn_backend.py`, `test/manual/attention/test_flashattn_mla_backend.py`, `test/manual/attention/test_prefix_chunk_info.py`, `test/manual/attention/test_trtllm_mla_backend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #24751 - fix(mm): make multimodal data loading non-blocking to prevent health check stalls

- Link: https://github.com/sgl-project/sglang/pull/24751
- Status/date: merged / 2026-05-22
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 35 files, +45/-44, 401 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(mm): make multimodal data loading non-blocking to prevent health check stalls"; model line: Gemma 4; category: bug fix; main diff: `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/processors/internvl.py`, `python/sglang/srt/multimodal/processors/minicpm.py`; technical summary: Covers "fix(mm): make multimodal data loading non-blocking to prevent health check stalls"; the main implementation surface is `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/processors/internvl.py`, `python/sglang/srt/multimodal/processors/minicpm.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/base_processor.py` modified +8/-7 (15 lines); hunks: -1,3 +1,4; -729,7 +730,7 @@ def _process_loaded_mm_data(self, modality, raw_data, result):; symbols: _process_loaded_mm_data, load_mm_data, touching `_process_loaded_mm_data, load_mm_data`; `python/sglang/srt/multimodal/processors/internvl.py` modified +3/-3 (6 lines); hunks: -310,7 +310,7 @@ async def _process_special_format(; -423,7 +423,7 @@ async def process_qwen_mm_data_async(; symbols: _process_special_format, process_qwen_mm_data_async, process_internlm2_mm_data_async, touching `_process_special_format, process_qwen_mm_data_async, process_internlm2_mm_data_async`; `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2 (4 lines); hunks: -118,7 +118,7 @@ async def _process_special_format(; -190,7 +190,7 @@ async def process_mm_data_async(; symbols: _process_special_format, process_mm_data_async, touching `_process_special_format, process_mm_data_async`; `python/sglang/srt/multimodal/processors/clip.py` modified +1/-1 (2 lines); hunks: -20,7 +20,7 @@ def __init__(self, hf_config, server_args, _processor, *args,...; symbols: __init__, process_mm_data_async, touching `__init__, process_mm_data_async`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/base_processor.py` modified +8/-7 (15 lines); hunks: -1,3 +1,4; -729,7 +730,7 @@ def _process_loaded_mm_data(self, modality, raw_data, result):; symbols: _process_loaded_mm_data, load_mm_data
  - `python/sglang/srt/multimodal/processors/internvl.py` modified +3/-3 (6 lines); hunks: -310,7 +310,7 @@ async def _process_special_format(; -423,7 +423,7 @@ async def process_qwen_mm_data_async(; symbols: _process_special_format, process_qwen_mm_data_async, process_internlm2_mm_data_async
  - `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2 (4 lines); hunks: -118,7 +118,7 @@ async def _process_special_format(; -190,7 +190,7 @@ async def process_mm_data_async(; symbols: _process_special_format, process_mm_data_async
  - `python/sglang/srt/multimodal/processors/clip.py` modified +1/-1 (2 lines); hunks: -20,7 +20,7 @@ def __init__(self, hf_config, server_args, _processor, *args,...; symbols: __init__, process_mm_data_async
  - `python/sglang/srt/multimodal/processors/deepseek_ocr.py` modified +1/-1 (2 lines); hunks: -29,7 +29,7 @@ def __init__(self, hf_config, server_args, _processor, *args,...; symbols: __init__, process_mm_data_async
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/base_processor.py
@@ -1,3 +1,4 @@
+import asyncio
@@ -729,7 +730,7 @@ def _process_loaded_mm_data(self, modality, raw_data, result):
-    def load_mm_data(
+    async def load_mm_data(
@@ -772,7 +773,7 @@ def load_mm_data(
-            return self.legacy_load_mm_data(
diff -- python/sglang/srt/multimodal/processors/internvl.py
@@ -310,7 +310,7 @@ async def _process_special_format(
-            base_output = self.load_mm_data(
+            base_output = await self.load_mm_data(
@@ -423,7 +423,7 @@ async def process_qwen_mm_data_async(
-        base_output = self.load_mm_data(
+        base_output = await self.load_mm_data(
@@ -644,7 +644,7 @@ async def process_internlm2_mm_data_async(
diff -- python/sglang/srt/multimodal/processors/minicpm.py
@@ -118,7 +118,7 @@ async def _process_special_format(
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/base_processor.py` modified +8/-7; `python/sglang/srt/multimodal/processors/internvl.py` modified +3/-3; `python/sglang/srt/multimodal/processors/minicpm.py` modified +2/-2; `python/sglang/srt/multimodal/processors/clip.py` modified +1/-1; `python/sglang/srt/multimodal/processors/deepseek_ocr.py` modified +1/-1; `python/sglang/srt/multimodal/processors/deepseek_vl_v2.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/processors/clip.py`, `python/sglang/srt/multimodal/processors/deepseek_ocr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26026 - [bug fix] Fix 3 issues when using Gemma4 MTP

- Link: https://github.com/sgl-project/sglang/pull/26026
- Status/date: merged / 2026-05-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mtp.py`; associated commits `89ff2bc1115c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +20/-11, 66 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[bug fix] Fix 3 issues when using Gemma4 MTP"; model line: Gemma 4; category: bug fix; main diff: `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mtp.py`; technical summary: Covers "[bug fix] Fix 3 issues when using Gemma4 MTP"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` modified +11/-6 (17 lines); hunks: -1147,7 +1147,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; -1159,11 +1160,15 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights, touching `load_weights`; `python/sglang/srt/models/gemma4_mtp.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -72,6 +73,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +11/-6 (17 lines); hunks: -1147,7 +1147,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; -1159,11 +1160,15 @@ def load_weights(self, weights: Iterable[Tuple[str, torc...; symbols: load_weights
  - `python/sglang/srt/models/gemma4_mtp.py` modified +2/-0 (2 lines); hunks: -21,6 +21,7; -72,6 +73,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -1147,7 +1147,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
-        num_experts = self.config.num_experts
+        # Dense subclasses (e.g. the Gemma4 MTP assistant) reuse this.
+        num_experts = getattr(self.config, "num_experts", None) or 0
@@ -1159,11 +1160,15 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
-        per_expert_params_mapping = FusedMoE.make_expert_params_mapping(
-            ckpt_gate_proj_name="gate_proj",
diff -- python/sglang/srt/models/gemma4_mtp.py
@@ -21,6 +21,7 @@
+from sglang.srt.distributed import get_pp_group
@@ -72,6 +73,7 @@ def __init__(
+        self.pp_group = get_pp_group()
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +11/-6; `python/sglang/srt/models/gemma4_mtp.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mtp.py`, `python/sglang/srt/server_args.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24552 - [Gemma4] Add test for MTP models

- Link: https://github.com/sgl-project/sglang/pull/24552
- Status/date: merged / 2026-05-28
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`, `test/registered/spec/test_gemma4_mtp_31b_extra.py`; associated commits `9040feebd854`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +535/-0, 538 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Gemma4] Add test for MTP models"; model line: Gemma 4; category: docs/tests/CI; main diff: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`, `test/registered/spec/test_gemma4_mtp_31b_extra.py`; technical summary: Covers "[Gemma4] Add test for MTP models"; the main implementation surface is `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`, `test/registered/spec/test_gemma4_mtp_31b_extra.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` added +185/-0 (185 lines); hunks: -0,0 +1,185; symbols: get_server_info, get_avg_spec_accept_length, TestGemma4MTP26BA4B, _server_env, touching `get_server_info, get_avg_spec_accept_length, TestGemma4MTP26BA4B`; `test/registered/spec/test_gemma4_mtp_31b_extra.py` added +185/-0 (185 lines); hunks: -0,0 +1,185; symbols: get_server_info, get_avg_spec_accept_length, TestGemma4MTP31B, _server_env, touching `get_server_info, get_avg_spec_accept_length, TestGemma4MTP31B`.
- Code diff details:
  - `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` added +185/-0 (185 lines); hunks: -0,0 +1,185; symbols: get_server_info, get_avg_spec_accept_length, TestGemma4MTP26BA4B, _server_env
  - `test/registered/spec/test_gemma4_mtp_31b_extra.py` added +185/-0 (185 lines); hunks: -0,0 +1,185; symbols: get_server_info, get_avg_spec_accept_length, TestGemma4MTP31B, _server_env
- Key code excerpts:

```diff
diff -- test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py
@@ -0,0 +1,185 @@
+import os
+import unittest
+from types import SimpleNamespace
+from typing import Optional
+import requests
+from sglang.srt.utils import kill_process_tree
diff -- test/registered/spec/test_gemma4_mtp_31b_extra.py
@@ -0,0 +1,185 @@
+import os
+import unittest
+from types import SimpleNamespace
+from typing import Optional
+import requests
+from sglang.srt.utils import kill_process_tree
```

- Reviewed files:
  - tests: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` added +185/-0; `test/registered/spec/test_gemma4_mtp_31b_extra.py` added +185/-0
- Risk and verification: The diff ships test coverage in `test/registered/spec/test_frozen_kv_mtp.py`, `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`, `test/registered/spec/test_gemma4_mtp_31b_extra.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26653 - test: stabilize Gemma4 26B-A4B MTP GSM8K test with deterministic inference + tuned threshold

- Link: https://github.com/sgl-project/sglang/pull/26653
- Status/date: merged / 2026-05-29
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`; associated commits `621a79728c40`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +8/-4, 26 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "test: stabilize Gemma4 26B-A4B MTP GSM8K test with deterministic inference + tuned threshold"; model line: Gemma 4; category: docs/tests/CI; main diff: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`; technical summary: Covers "test: stabilize Gemma4 26B-A4B MTP GSM8K test with deterministic inference + tuned threshold"; the main implementation surface is `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` modified +8/-4 (12 lines); hunks: -31,10 +31,11; -84,6 +85,9 @@ def _common_server_args(cls) -> list[str]:; symbols: _common_server_args, touching `_common_server_args`.
- Code diff details:
  - `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` modified +8/-4 (12 lines); hunks: -31,10 +31,11; -84,6 +85,9 @@ def _common_server_args(cls) -> list[str]:; symbols: _common_server_args
- Key code excerpts:

```diff
diff -- test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py
@@ -31,10 +31,11 @@
-# Initial values are seeded from current Gemma4 GSM8K observations in the
-# cookbook. Replace each top-k entry with exact MTP first-200-sample scores as
-# CI calibration data becomes available.
-OBSERVED_GSM8K_SCORES = {1: 0.450, 3: 0.450}
+# Calibrated from deterministic-inference GSM8K runs (200 examples, 5-shot,
+# greedy, triton, TP=2). With --enable-deterministic-inference the per-topk
```

- Reviewed files:
  - tests: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` modified +8/-4
- Risk and verification: The diff ships test coverage in `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26799 - Apply gemma's position offset out-of-place instead of in-place

- Link: https://github.com/sgl-project/sglang/pull/26799
- Status/date: merged / 2026-05-31
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +7/-1, 29 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Apply gemma's position offset out-of-place instead of in-place"; model line: Gemma 4; category: model implementation change; main diff: `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/environ.py`; technical summary: Covers "Apply gemma's position offset out-of-place instead of in-place"; the main implementation surface is `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/environ.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_mm.py` modified +6/-1 (7 lines); hunks: -29,6 +29,7; -595,7 +596,11 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/environ.py` modified +1/-0 (1 lines); hunks: -199,6 +199,7 @@ class Envs:; symbols: Envs, touching `Envs`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +6/-1 (7 lines); hunks: -29,6 +29,7; -595,7 +596,11 @@ def forward(; symbols: forward
  - `python/sglang/srt/environ.py` modified +1/-0 (1 lines); hunks: -199,6 +199,7 @@ class Envs:; symbols: Envs
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -29,6 +29,7 @@
+from sglang.srt.environ import envs
@@ -595,7 +596,11 @@ def forward(
-        positions += 1
+        if envs.SGLANG_GEMMA_OUT_OF_PLACE_POSITION_MUTATION.get():
+            positions = positions + 1
+        else:
diff -- python/sglang/srt/environ.py
@@ -199,6 +199,7 @@ class Envs:
+    SGLANG_GEMMA_OUT_OF_PLACE_POSITION_MUTATION = EnvBool(False)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +6/-1; `python/sglang/srt/environ.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/environ.py`, `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26502 - perf(gemma4): single-launch fused router (topk + softmax + scale)

- Link: https://github.com/sgl-project/sglang/pull/26502
- Status/date: merged / 2026-06-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`; associated commits `5ae8d286d2b8`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +229/-0, 248 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "perf(gemma4): single-launch fused router (topk + softmax + scale)"; model line: Gemma 4; category: performance/backend optimization; main diff: `python/sglang/srt/models/gemma4_causal.py`; technical summary: Covers "perf(gemma4): single-launch fused router (topk + softmax + scale)"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` modified +9/-0 (9 lines); hunks: -30,6 +30,7; -220,6 +221,14 @@ def routing_function(; symbols: routing_function, touching `routing_function`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +9/-0 (9 lines); hunks: -30,6 +30,7; -220,6 +221,14 @@ def routing_function(; symbols: routing_function
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -30,6 +30,7 @@
+    gemma4_fused_routing,
@@ -220,6 +221,14 @@ def routing_function(
+            if (
+                gating_output.is_cuda
+                and gating_output.dim() == 2
+                and gating_output.dtype
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +9/-0
- Risk and verification: The diff ships test coverage in `test/registered/kernels/test_gemma4_fused_routing.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27082 - test: disable test_gemma4_mtp_26b_a4b_extra from CI

- Link: https://github.com/sgl-project/sglang/pull/27082
- Status/date: merged / 2026-06-02
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`; associated commits `22bb9a6421e8`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +6/-1, 14 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "test: disable test_gemma4_mtp_26b_a4b_extra from CI"; model line: Gemma 4; category: docs/tests/CI; main diff: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`; technical summary: Covers "test: disable test_gemma4_mtp_26b_a4b_extra from CI"; the main implementation surface is `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` modified +6/-1 (7 lines); hunks: -17,7 +17,12.
- Code diff details:
  - `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` modified +6/-1 (7 lines); hunks: -17,7 +17,12
- Key code excerpts:

```diff
diff -- test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py
@@ -17,7 +17,12 @@
-register_cuda_ci(est_time=720, stage="extra-a", runner_config="2-gpu-large")
+register_cuda_ci(
+    est_time=720,
+    stage="extra-a",
+    runner_config="2-gpu-large",
+    disabled="FIXME(kpham-sgl): temporary drop due to accuracies issue",
```

- Reviewed files:
  - tests: `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py` modified +6/-1
- Risk and verification: The diff ships test coverage in `test/registered/spec/test_gemma4_mtp_26b_a4b_extra.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27101 - [Gemma4] Use hard GSM8K accuracy floor for 31B MTP test

- Link: https://github.com/sgl-project/sglang/pull/27101
- Status/date: merged / 2026-06-03
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/spec/test_gemma4_mtp_31b_extra.py`; associated commits `6d5361569988`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +2/-6, 17 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Gemma4] Use hard GSM8K accuracy floor for 31B MTP test"; model line: Gemma 4; category: docs/tests/CI; main diff: `test/registered/spec/test_gemma4_mtp_31b_extra.py`; technical summary: Covers "[Gemma4] Use hard GSM8K accuracy floor for 31B MTP test"; the main implementation surface is `test/registered/spec/test_gemma4_mtp_31b_extra.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/spec/test_gemma4_mtp_31b_extra.py` modified +2/-6 (8 lines); hunks: -28,14 +28,10.
- Code diff details:
  - `test/registered/spec/test_gemma4_mtp_31b_extra.py` modified +2/-6 (8 lines); hunks: -28,14 +28,10
- Key code excerpts:

```diff
diff -- test/registered/spec/test_gemma4_mtp_31b_extra.py
@@ -28,14 +28,10 @@
-GSM8K_SCORE_MARGIN = 0.03
-# Initial values are seeded from current Gemma4 GSM8K observations in the
-# cookbook. Replace each top-k entry with exact MTP first-200-sample scores as
-# CI calibration data becomes available.
-OBSERVED_GSM8K_SCORES = {1: 0.805, 3: 0.805}
-GSM8K_SCORE_THRESHOLD = min(OBSERVED_GSM8K_SCORES.values()) - GSM8K_SCORE_MARGIN
```

- Reviewed files:
  - tests: `test/registered/spec/test_gemma4_mtp_31b_extra.py` modified +2/-6
- Risk and verification: The diff ships test coverage in `test/registered/spec/test_gemma4_mtp_31b_extra.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27167 - [Model] Support encoder-free unified Text/Vision/Audio model

- Link: https://github.com/sgl-project/sglang/pull/27167
- Status/date: merged / 2026-06-03
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +816/-5, 1022 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Support encoder-free unified Text/Vision/Audio model"; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/gemma4_unified.py`, `python/sglang/srt/multimodal/processors/gemma4_unified.py`, `python/sglang/srt/models/gemma4_mtp.py`; technical summary: Covers "[Model] Support encoder-free unified Text/Vision/Audio model"; the main implementation surface is `python/sglang/srt/models/gemma4_unified.py`, `python/sglang/srt/multimodal/processors/gemma4_unified.py`, `python/sglang/srt/models/gemma4_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_unified.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: Gemma4UnifiedVisionEmbedder, __init__, forward, Gemma4UnifiedMultimodalEmbedder, touching `Gemma4UnifiedVisionEmbedder, __init__, forward`; `python/sglang/srt/multimodal/processors/gemma4_unified.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: Gemma4UnifiedSGLangProcessor, _get_audio_pad_multiple, touching `Gemma4UnifiedSGLangProcessor, _get_audio_pad_multiple`; `python/sglang/srt/models/gemma4_mtp.py` modified +5/-1 (6 lines); hunks: -397,4 +397,8 @@ def _reorder_embedding_to_centroid_order(self) -> None:; symbols: _reorder_embedding_to_centroid_order, Gemma4UnifiedAssistantForCausalLM, touching `_reorder_embedding_to_centroid_order, Gemma4UnifiedAssistantForCausalLM`; `python/sglang/srt/configs/model_config.py` modified +4/-0 (4 lines); hunks: -531,6 +531,7 @@ def _derive_hybrid_model(self):; -1515,6 +1516,7 @@ def is_generation_model(model_architectures: List[str], is...; symbols: _derive_hybrid_model, _detect_attention_sinks, is_generation_model, is_hybrid_swa_model, touching `_derive_hybrid_model, _detect_attention_sinks, is_generation_model`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_unified.py` added +438/-0 (438 lines); hunks: -0,0 +1,438; symbols: Gemma4UnifiedVisionEmbedder, __init__, forward, Gemma4UnifiedMultimodalEmbedder
  - `python/sglang/srt/multimodal/processors/gemma4_unified.py` added +33/-0 (33 lines); hunks: -0,0 +1,33; symbols: Gemma4UnifiedSGLangProcessor, _get_audio_pad_multiple
  - `python/sglang/srt/models/gemma4_mtp.py` modified +5/-1 (6 lines); hunks: -397,4 +397,8 @@ def _reorder_embedding_to_centroid_order(self) -> None:; symbols: _reorder_embedding_to_centroid_order, Gemma4UnifiedAssistantForCausalLM
  - `python/sglang/srt/configs/model_config.py` modified +4/-0 (4 lines); hunks: -531,6 +531,7 @@ def _derive_hybrid_model(self):; -1515,6 +1516,7 @@ def is_generation_model(model_architectures: List[str], is...; symbols: _derive_hybrid_model, _detect_attention_sinks, is_generation_model, is_hybrid_swa_model
  - `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +2/-1 (3 lines); hunks: -174,7 +174,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_unified.py
@@ -0,0 +1,438 @@
+# Copyright 2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/multimodal/processors/gemma4_unified.py
@@ -0,0 +1,33 @@
+# Copyright 2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/gemma4_mtp.py
@@ -397,4 +397,8 @@ def _reorder_embedding_to_centroid_order(self) -> None:
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_unified.py` added +438/-0; `python/sglang/srt/multimodal/processors/gemma4_unified.py` added +33/-0; `python/sglang/srt/models/gemma4_mtp.py` modified +5/-1; `python/sglang/srt/configs/model_config.py` modified +4/-0; `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +2/-1; `python/sglang/srt/multimodal/processors/base_processor.py` modified +1/-0
  - docs: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +311/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/speculative_hook.py`, `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/entrypoints/openai/serving_chat.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27171 - [Docs] Update unified Text/Vision/Audio model cookbook: install + sgl-eval accuracy

- Link: https://github.com/sgl-project/sglang/pull/27171
- Status/date: merged / 2026-06-03
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +27/-15, 62 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Docs] Update unified Text/Vision/Audio model cookbook: install + sgl-eval accuracy"; model line: Gemma 4; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; technical summary: Covers "[Docs] Update unified Text/Vision/Audio model cookbook: install + sgl-eval accuracy"; the main implementation surface is `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +27/-15 (42 lines); hunks: -67,27 +67,17 @@ Gemma 4 is Google's next-generation family of open models, b...; -1437,6 +1427,28 @@ Median ITL (ms): 15.11.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +27/-15 (42 lines); hunks: -67,27 +67,17 @@ Gemma 4 is Google's next-generation family of open models, b...; -1437,6 +1427,28 @@ Median ITL (ms): 15.11
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Google/Gemma4.mdx
@@ -67,27 +67,17 @@ Gemma 4 is Google's next-generation family of open models, building on the Gemma
-Gemma 4 support requires [sgl-project/sglang#21952](https://github.com/sgl-project/sglang/pull/21952) and a specific transformers commit:
+Gemma 4 (including the encoder-free unified 12B, [sgl-project/sglang#27167](https://github.com/sgl-project/sglang/pull/27167)) is supported on SGLang main. Install it together wit
-# Install SGLang from main branch (after sglang#21952 is merged)
+# Install SGLang from main
-# Install transformers with Gemma 4 support
-pip install 'git+https://github.com/huggingface/transformers.git@91b1ab1fdfa81a552644a92fbe3e8d88de40e167'
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +27/-15
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #27287 - docs(cookbook): add Docker install option for Gemma 4

- Link: https://github.com/sgl-project/sglang/pull/27287
- Status/date: merged / 2026-06-04
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +20/-3, 35 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs(cookbook): add Docker install option for Gemma 4"; model line: Gemma 4; category: performance/backend optimization; main diff: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; technical summary: Covers "docs(cookbook): add Docker install option for Gemma 4"; the main implementation surface is `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +20/-3 (23 lines); hunks: -67,14 +67,31 @@ Gemma 4 is Google's next-generation family of open models, b....
- Code diff details:
  - `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +20/-3 (23 lines); hunks: -67,14 +67,31 @@ Gemma 4 is Google's next-generation family of open models, b...
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Google/Gemma4.mdx
@@ -67,14 +67,31 @@ Gemma 4 is Google's next-generation family of open models, building on the Gemma
-Gemma 4 (including the encoder-free unified 12B, [sgl-project/sglang#27167](https://github.com/sgl-project/sglang/pull/27167)) is supported on SGLang main. Install it together wit
+Gemma 4 (including the encoder-free unified 12B, [sgl-project/sglang#27167](https://github.com/sgl-project/sglang/pull/27167)) is supported on SGLang main:
+'''
+### Docker (prebuilt dev image)
+Prebuilt development images bundle SGLang together with the matching transformers commit preinstalled, so no manual install is needed. All tags are multi-arch (`amd64` + `arm64`):
-# Install transformers with Gemma 4 support (encoder-free unified family included)
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +20/-3
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #23280 - [XPU] Enable Gemma 4 E2B / E4B / 31B/ 26B-A4B on Intel XPU

- Link: https://github.com/sgl-project/sglang/pull/23280
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`; associated commits `2c8357f79471`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +348/-34, 641 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[XPU] Enable Gemma 4 E2B / E4B / 31B/ 26B-A4B on Intel XPU"; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/gemma4_causal.py`; technical summary: Covers "[XPU] Enable Gemma 4 E2B / E4B / 31B/ 26B-A4B on Intel XPU"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` modified +44/-17 (61 lines); hunks: -34,6 +34,7; -56,6 +57,9; symbols: __init__, fuse_scale, forward, routing_function, touching `__init__, fuse_scale, forward`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +44/-17 (61 lines); hunks: -34,6 +34,7; -56,6 +57,9; symbols: __init__, fuse_scale, forward, routing_function
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -34,6 +34,7 @@
+    gemma_routing_post_topk,
@@ -56,6 +57,9 @@
+from sglang.srt.models.utils import (
+    create_fused_set_kv_buffer_arg,
+)
@@ -145,7 +149,8 @@ def __init__(
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +44/-17
- Risk and verification: The diff ships test coverage in `test/registered/xpu/test_gemma_4_e2b.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27321 - docs(cookbook): restore Gemma 4 transformers commit pin

- Link: https://github.com/sgl-project/sglang/pull/27321
- Status/date: merged / 2026-06-05
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +4/-1, 16 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs(cookbook): restore Gemma 4 transformers commit pin"; model line: Gemma 4; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; technical summary: Covers "docs(cookbook): restore Gemma 4 transformers commit pin"; the main implementation surface is `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +4/-1 (5 lines); hunks: -67,11 +67,14 @@ Gemma 4 is Google's next-generation family of open models, b....
- Code diff details:
  - `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +4/-1 (5 lines); hunks: -67,11 +67,14 @@ Gemma 4 is Google's next-generation family of open models, b...
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Google/Gemma4.mdx
@@ -67,11 +67,14 @@ Gemma 4 is Google's next-generation family of open models, building on the Gemma
-Gemma 4 (including the encoder-free unified 12B, [sgl-project/sglang#27167](https://github.com/sgl-project/sglang/pull/27167)) is supported on SGLang main:
+Gemma 4 (including the encoder-free unified 12B, [sgl-project/sglang#27167](https://github.com/sgl-project/sglang/pull/27167)) is supported on SGLang main. Install it together wit
+# Install transformers with Gemma 4 support (encoder-free unified family included)
+pip install 'git+https://github.com/huggingface/transformers.git@1423d22f7a3b62e8c70ad67b58ec25cd9b675897'
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +4/-1
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #27396 - Cookbook for QAT

- Link: https://github.com/sgl-project/sglang/pull/27396
- Status/date: merged / 2026-06-05
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +16/-2, 51 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Cookbook for QAT"; model line: Gemma 4; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`, `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; technical summary: Covers "Cookbook for QAT"; the main implementation surface is `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`, `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +15/-2 (17 lines); hunks: -11,6 +11,14 @@ export const Gemma4Deployment = () => {; -90,12 +98,17 @@ export const Gemma4Deployment = () => {; `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -113,6 +113,7 @@ For other installation methods, please refer to the [officia....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +15/-2 (17 lines); hunks: -11,6 +11,14 @@ export const Gemma4Deployment = () => {; -90,12 +98,17 @@ export const Gemma4Deployment = () => {
  - `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -113,6 +113,7 @@ For other installation methods, please refer to the [officia...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/gemma4-deployment.jsx
@@ -11,6 +11,14 @@ export const Gemma4Deployment = () => {
+    checkpoint: {
+      name: 'checkpoint',
+      title: 'Checkpoint',
+      items: [
+        { id: 'standard', label: 'Standard', subtitle: 'BF16', default: true },
+        { id: 'qat', label: 'QAT', subtitle: 'q4_0-unquantized', default: false },
diff -- docs_new/cookbook/autoregressive/Google/Gemma4.mdx
@@ -113,6 +113,7 @@ For other installation methods, please refer to the [official SGLang installatio
+- **QAT checkpoints**: Toggle **Checkpoint → QAT** in the selector to target the `qat-q4_0-unquantized` releases. These keep bf16 weights, so memory and TP requirements match the
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +15/-2; `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`, `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #26588 - Optimize Gemma4 H200 MoE and extend attention

- Link: https://github.com/sgl-project/sglang/pull/26588
- Status/date: merged / 2026-06-06
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +337/-35, 418 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Optimize Gemma4 H200 MoE and extend attention"; model line: Gemma 4; category: performance/backend optimization; main diff: `python/sglang/srt/layers/gemma4_fused_ops.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200_down.json`; technical summary: Covers "Optimize Gemma4 H200 MoE and extend attention"; the main implementation surface is `python/sglang/srt/layers/gemma4_fused_ops.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200_down.json`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/gemma4_fused_ops.py` modified +106/-34 (140 lines); hunks: -132,6 +132,29 @@ def _gemma_dual_rmsnorm_residual_kernel(; -147,48 +170,75 @@ def _gemma_qkv_rmsnorm_kernel(; symbols: _gemma_dual_rmsnorm_residual_kernel, _gemma_qkv_rmsnorm_store, _gemma_qkv_rmsnorm_kernel, gemma_qkv_rmsnorm, touching `_gemma_dual_rmsnorm_residual_kernel, _gemma_qkv_rmsnorm_store, _gemma_qkv_rmsnorm_kernel`; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json` added +114/-0 (114 lines); hunks: -0,0 +1,114; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200_down.json` added +114/-0 (114 lines); hunks: -0,0 +1,114; `python/sglang/srt/layers/attention/triton_ops/extend_attention.py` modified +3/-1 (4 lines); hunks: -82,8 +82,10 @@ def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):; symbols: _get_block_sizes_for_extend_attention, touching `_get_block_sizes_for_extend_attention`.
- Code diff details:
  - `python/sglang/srt/layers/gemma4_fused_ops.py` modified +106/-34 (140 lines); hunks: -132,6 +132,29 @@ def _gemma_dual_rmsnorm_residual_kernel(; -147,48 +170,75 @@ def _gemma_qkv_rmsnorm_kernel(; symbols: _gemma_dual_rmsnorm_residual_kernel, _gemma_qkv_rmsnorm_store, _gemma_qkv_rmsnorm_kernel, gemma_qkv_rmsnorm
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json` added +114/-0 (114 lines); hunks: -0,0 +1,114
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200_down.json` added +114/-0 (114 lines); hunks: -0,0 +1,114
  - `python/sglang/srt/layers/attention/triton_ops/extend_attention.py` modified +3/-1 (4 lines); hunks: -82,8 +82,10 @@ def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):; symbols: _get_block_sizes_for_extend_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/gemma4_fused_ops.py
@@ -132,6 +132,29 @@ def _gemma_dual_rmsnorm_residual_kernel(
+@triton.jit
+def _gemma_qkv_rmsnorm_store(
+    X_ptr,
+    W_ptr,
+    stride_m,
+    m,
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json
@@ -0,0 +1,114 @@
+{
+    "1": {
+        "BLOCK_SIZE_M": 16,
+        "BLOCK_SIZE_N": 64,
+        "BLOCK_SIZE_K": 64,
+        "GROUP_SIZE_M": 1,
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200_down.json
@@ -0,0 +1,114 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/gemma4_fused_ops.py` modified +106/-34; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json` added +114/-0; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200_down.json` added +114/-0; `python/sglang/srt/layers/attention/triton_ops/extend_attention.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/triton_ops/extend_attention.py`, `python/sglang/srt/layers/gemma4_fused_ops.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_6_0/E=128,N=704,device_name=NVIDIA_H200.json`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26320 - fix(gemma4): register image/video/audio token_regex for HF-expanded prompts

- Link: https://github.com/sgl-project/sglang/pull/26320
- Status/date: merged / 2026-06-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/gemma4.py`; associated commits `98fe7e326ed4`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +13/-0, 30 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(gemma4): register image/video/audio token_regex for HF-expanded prompts"; model line: Gemma 4; category: bug fix; main diff: `python/sglang/srt/multimodal/processors/gemma4.py`; technical summary: Covers "fix(gemma4): register image/video/audio token_regex for HF-expanded prompts"; the main implementation surface is `python/sglang/srt/multimodal/processors/gemma4.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/gemma4.py` modified +13/-0 (13 lines); hunks: -12,6 +12,7; -41,9 +42,21 @@ def __init__(self, hf_config, server_args, _processor, *args,...; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/gemma4.py` modified +13/-0 (13 lines); hunks: -12,6 +12,7; -41,9 +42,21 @@ def __init__(self, hf_config, server_args, _processor, *args,...; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/gemma4.py
@@ -12,6 +12,7 @@
+import re
@@ -41,9 +42,21 @@ def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
+            image_token="<|image|>",
+            image_token_regex=re.compile(
+                r"<\|image>(?:<\|image\|>)+<image\|>|<\|image\|>"
+            ),
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/gemma4.py` modified +13/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/gemma4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26147 - [NPU] Add Gemma4 Sliding Window Attention support on Ascend backend

- Link: https://github.com/sgl-project/sglang/pull/26147
- Status/date: merged / 2026-06-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `3a3a75946404`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 14 files, +563/-132, 979 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] Add Gemma4 Sliding Window Attention support on Ascend backend"; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`; technical summary: Covers "[NPU] Add Gemma4 Sliding Window Attention support on Ascend backend"; the main implementation surface is `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_mm.py` modified +10/-3 (13 lines); hunks: -608,9 +608,16 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/gemma4_causal.py` modified +3/-1 (4 lines); hunks: -295,7 +295,9 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +10/-3 (13 lines); hunks: -608,9 +608,16 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/gemma4_causal.py` modified +3/-1 (4 lines); hunks: -295,7 +295,9 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -608,9 +608,16 @@ def forward(
-            ple_ids[input_ids == self.config.image_token_id] = pad_id
-            ple_ids[input_ids == self.config.video_token_id] = pad_id
-            ple_ids[input_ids == self.config.audio_token_id] = pad_id
+            # Use torch.where instead of boolean indexing for NPU graph compatibility
+            ple_ids = torch.where(
+                input_ids == self.config.image_token_id, pad_id, ple_ids
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -295,7 +295,9 @@ def __init__(
-            config.sliding_window if layer_type == "sliding_attention" else None
+            get_attention_sliding_window_size(config)
+            if layer_type == "sliding_attention"
+            else -1
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +10/-3; `python/sglang/srt/models/gemma4_causal.py` modified +3/-1
- Risk and verification: The diff ships test coverage in `python/sglang/test/ascend/test_ascend_utils.py`, `test/manual/ascend/llm_models/test_npu_gemma_4_26b_a4b_it_llm.py`, `test/manual/ascend/llm_models/test_npu_gemma_4_31b_llm.py`, `test/manual/ascend/llm_models/test_npu_gemma_4_e2b_llm.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27471 - add dflash gemma4 support

- Link: https://github.com/sgl-project/sglang/pull/27471
- Status/date: merged / 2026-06-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `test/registered/spec/test_gemma4_dflash_31b_extra.py`; associated commits `5ea0d1d09381`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +211/-16, 259 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "add dflash gemma4 support"; model line: Gemma 4; category: performance/backend optimization; main diff: `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `test/registered/spec/test_gemma4_dflash_31b_extra.py`; technical summary: Covers "add dflash gemma4 support"; the main implementation surface is `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `test/registered/spec/test_gemma4_dflash_31b_extra.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_causal.py` modified +8/-0 (8 lines); hunks: -1127,6 +1127,14 @@ def get_attention_sliding_window_size(self):; symbols: get_attention_sliding_window_size, dtype, set_dflash_layers_to_capture, forward, touching `get_attention_sliding_window_size, dtype, set_dflash_layers_to_capture`; `python/sglang/srt/models/gemma4_mm.py` modified +8/-0 (8 lines); hunks: -301,6 +301,14 @@ def get_embed_and_head(self) -> Tuple[torch.Tensor, torch.T...; symbols: get_embed_and_head, get_attention_sliding_window_size, set_dflash_layers_to_capture, prepare_attn_masks, touching `get_embed_and_head, get_attention_sliding_window_size, set_dflash_layers_to_capture`; `test/registered/spec/test_gemma4_dflash_31b_extra.py` added +177/-0 (177 lines); hunks: -0,0 +1,177; symbols: get_server_info, get_avg_spec_accept_length, TestGemma4DFlash31B, _common_server_args, touching `get_server_info, get_avg_spec_accept_length, TestGemma4DFlash31B`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +8/-0 (8 lines); hunks: -1127,6 +1127,14 @@ def get_attention_sliding_window_size(self):; symbols: get_attention_sliding_window_size, dtype, set_dflash_layers_to_capture, forward
  - `python/sglang/srt/models/gemma4_mm.py` modified +8/-0 (8 lines); hunks: -301,6 +301,14 @@ def get_embed_and_head(self) -> Tuple[torch.Tensor, torch.T...; symbols: get_embed_and_head, get_attention_sliding_window_size, set_dflash_layers_to_capture, prepare_attn_masks
  - `test/registered/spec/test_gemma4_dflash_31b_extra.py` added +177/-0 (177 lines); hunks: -0,0 +1,177; symbols: get_server_info, get_avg_spec_accept_length, TestGemma4DFlash31B, _common_server_args
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -1127,6 +1127,14 @@ def get_attention_sliding_window_size(self):
+    def set_dflash_layers_to_capture(self, layer_ids: list[int]):
+        if layer_ids is None:
+            raise ValueError(
+                "DFLASH requires explicit layer_ids for aux hidden capture."
+            )
+        self.capture_aux_hidden_states = True
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -301,6 +301,14 @@ def get_embed_and_head(self) -> Tuple[torch.Tensor, torch.Tensor]:
+    def set_dflash_layers_to_capture(self, layer_ids: List[int]):
+        if layer_ids is None:
+            raise ValueError(
+                "DFLASH requires explicit layer_ids for aux hidden capture."
+            )
+        self.capture_aux_hidden_states = True
diff -- test/registered/spec/test_gemma4_dflash_31b_extra.py
@@ -0,0 +1,177 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +8/-0; `python/sglang/srt/models/gemma4_mm.py` modified +8/-0
  - tests: `test/registered/spec/test_gemma4_dflash_31b_extra.py` added +177/-0
- Risk and verification: The diff ships test coverage in `test/registered/spec/test_gemma4_dflash_31b_extra.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- Link: https://github.com/sgl-project/sglang/pull/28567
- Status/date: merged / 2026-06-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 184 files, +1865/-1727, 8932 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add get_parallel(): a structured accessor for parallel-topology state"; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`; technical summary: Covers "Add get_parallel(): a structured accessor for parallel-topology state"; the main implementation surface is `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/apertus.py` modified +686/-687 (1373 lines); hunks: -1,687 +1,686; symbols: ApertusMLP, __init__, forward, ApertusAttention, touching `ApertusMLP, __init__, forward`; `python/sglang/srt/models/solar.py` modified +28/-27 (55 lines); hunks: -1,37 +1,14; -54,6 +31,30; symbols: __init__, forward, load_kv_cache_scales, touching `__init__, forward, load_kv_cache_scales`; `python/sglang/srt/models/gpt_oss.py` modified +17/-24 (41 lines); hunks: -28,21 +28,13; -76,6 +68,7; symbols: _resolve_moe_input_pad_multiple, __init__, touching `_resolve_moe_input_pad_multiple, __init__`; `python/sglang/srt/models/deepseek_v2.py` modified +14/-23 (37 lines); hunks: -47,9 +47,7; -72,12 +70,6; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/apertus.py` modified +686/-687 (1373 lines); hunks: -1,687 +1,686; symbols: ApertusMLP, __init__, forward, ApertusAttention
  - `python/sglang/srt/models/solar.py` modified +28/-27 (55 lines); hunks: -1,37 +1,14; -54,6 +31,30; symbols: __init__, forward, load_kv_cache_scales
  - `python/sglang/srt/models/gpt_oss.py` modified +17/-24 (41 lines); hunks: -28,21 +28,13; -76,6 +68,7; symbols: _resolve_moe_input_pad_multiple, __init__
  - `python/sglang/srt/models/deepseek_v2.py` modified +14/-23 (37 lines); hunks: -47,9 +47,7; -72,12 +70,6; symbols: __init__
  - `python/sglang/srt/layers/communicator.py` modified +13/-19 (32 lines); hunks: -23,8 +23,6; -44,12 +42,7; symbols: apply_aiter_all_reduce_fusion, init_context, should_fuse_mlp_allreduce_with_next_layer, is_same_group_size
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/apertus.py
@@ -1,687 +1,686 @@
-# SPDX-License-Identifier: Apache-2.0
-# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-# Copyright 2025 The SwissAI Initiative
-# Copyright 2023-2024 SGLang Team
-# Licensed under the Apache License, Version 2.0 (the "License");
-# you may not use this file except in compliance with the License.
diff -- python/sglang/srt/models/solar.py
@@ -1,37 +1,14 @@
-# Adapted from
-# https://github.com/huggingface/transformers/blob/v4.28.0/src/transformers/models/llama/modeling_llama.py
-# Copyright 2023 The vLLM team.
-# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
-#
-# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
diff -- python/sglang/srt/models/gpt_oss.py
@@ -28,21 +28,13 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/apertus.py` modified +686/-687; `python/sglang/srt/models/solar.py` modified +28/-27; `python/sglang/srt/models/gpt_oss.py` modified +17/-24; `python/sglang/srt/models/deepseek_v2.py` modified +14/-23; `python/sglang/srt/layers/communicator.py` modified +13/-19; `python/sglang/srt/models/qwen3_moe.py` modified +12/-18
- Risk and verification: The diff ships test coverage in `python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsa_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dual_chunk_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28697 - [docs] Add B300 cookbook deployment options

- Link: https://github.com/sgl-project/sglang/pull/28697
- Status/date: merged / 2026-06-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 27 files, +503/-69, 1291 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[docs] Add B300 cookbook deployment options"; model line: Gemma 4; category: performance/backend optimization; main diff: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`; technical summary: Covers "[docs] Add B300 cookbook deployment options"; the main implementation surface is `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167; `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {; `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {; `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {.
- Code diff details:
  - `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167
  - `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {
  - `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15 (38 lines); hunks: -8,19 +8,19 @@ export const Qwen35Deployment = () => {; -149,7 +149,7 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx
@@ -0,0 +1,167 @@
+export const InternS1Deployment = () => {
+  const options = {
+    hardware: {
+      name: 'hardware',
+      title: 'Hardware Platform',
+      items: [
diff -- docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx
@@ -9,6 +9,11 @@ const lookupData = {
+      {
+        "id": "b300",
+        "label": "B300",
+        "default": false
+      },
@@ -182,6 +187,66 @@ const lookupData = {
diff -- docs_new/src/snippets/autoregressive/glm-5-deployment.jsx
@@ -4,6 +4,7 @@ export const GLM5Deployment = () => {
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0; `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2; `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16; `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15; `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx` modified +16/-13
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx`, `docs_new/src/snippets/autoregressive/deepseek-math-v2-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29252 - Tune Gemma4 26B-A4B B200 memory recipe

- Link: https://github.com/sgl-project/sglang/pull/29252
- Status/date: merged / 2026-06-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +2/-1, 17 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Tune Gemma4 26B-A4B B200 memory recipe"; model line: Gemma 4; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`, `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; technical summary: Covers "Tune Gemma4 26B-A4B B200 memory recipe"; the main implementation surface is `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`, `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +1/-1 (2 lines); hunks: -75,7 +75,7 @@ export const Gemma4Deployment = () => {; `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ For other installation methods, please refer to the [officia....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +1/-1 (2 lines); hunks: -75,7 +75,7 @@ export const Gemma4Deployment = () => {
  - `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -111,6 +111,7 @@ For other installation methods, please refer to the [officia...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/gemma4-deployment.jsx
@@ -75,7 +75,7 @@ export const Gemma4Deployment = () => {
-      '26b-a4b': { tp: 1, mem: 0.9 },
+      '26b-a4b': { tp: 1, mem: 0.75 },
diff -- docs_new/cookbook/autoregressive/Google/Gemma4.mdx
@@ -111,6 +111,7 @@ For other installation methods, please refer to the [official SGLang installatio
+- **Gemma 4 26B-A4B on B200**: Use `--mem-fraction-static 0.75` to leave workspace headroom for the Triton MoE path.
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx` modified +1/-1; `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`, `docs_new/src/snippets/autoregressive/gemma4-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29266 - Sync Gemma4 hardware table with Blackwell recipes

- Link: https://github.com/sgl-project/sglang/pull/29266
- Status/date: merged / 2026-06-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +6/-6, 34 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Sync Gemma4 hardware table with Blackwell recipes"; model line: Gemma 4; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; technical summary: Covers "Sync Gemma4 hardware table with Blackwell recipes"; the main implementation surface is `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +6/-6 (12 lines); hunks: -133,27 +133,27 @@ For other installation methods, please refer to the [offic....
- Code diff details:
  - `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +6/-6 (12 lines); hunks: -133,27 +133,27 @@ For other installation methods, please refer to the [offic...
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Google/Gemma4.mdx
@@ -133,27 +133,27 @@ For other installation methods, please refer to the [official SGLang installatio
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1x H200 / 1x MI300X / 1x MI325X / 1x MI355X</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1x H200 / 1x B200 / 1x B300 / 1x MI300X / 1x MI325X / 1x MI355X</td>
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1x H200 / 1x MI300X / 1x MI325X / 1x MI355X</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1x H200 / 1x B200 / 1x B300 / 1x MI300X / 1x MI325X / 1x MI355X</td>
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1x H200 / 1x B200</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>1x H200 / 1x B200 / 1x B300</td>
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Google/Gemma4.mdx` modified +6/-6
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Google/Gemma4.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #31672 - fix(gemma4): prevent attention mask offset overflow

- Link: https://github.com/sgl-project/sglang/pull/31672
- Status/date: merged / 2026-07-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_mm.py`; associated commits `609fe1c0d1a6`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(gemma4): prevent attention mask offset overflow"; model line: Gemma 4; category: bug fix; main diff: `python/sglang/srt/models/gemma4_mm.py`; technical summary: Covers "fix(gemma4): prevent attention mask offset overflow"; the main implementation surface is `python/sglang/srt/models/gemma4_mm.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_mm.py` modified +1/-1 (2 lines); hunks: -335,7 +335,7 @@ def prepare_attn_masks(; symbols: prepare_attn_masks, touching `prepare_attn_masks`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +1/-1 (2 lines); hunks: -335,7 +335,7 @@ def prepare_attn_masks(; symbols: prepare_attn_masks
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -335,7 +335,7 @@ def prepare_attn_masks(
-            forward_batch.batch_size + 1, dtype=torch.int32, device=input_ids.device
+            forward_batch.batch_size + 1, dtype=torch.int64, device=input_ids.device
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22498 - [CPU] Add support for Gemma4 on Xeon

- Link: https://github.com/sgl-project/sglang/pull/22498
- Status/date: merged / 2026-08-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_vision.py`; associated commits `b6d7602914d1`
- Diff scope read: GitHub Pull Request files API returned 27 files, +514/-106, 1253 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CPU] Add support for Gemma4 on Xeon"; model line: Gemma 4; category: model support/runtime entry; main diff: `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_vision.py`; technical summary: Covers "[CPU] Add support for Gemma4 on Xeon"; the main implementation surface is `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_vision.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_mm.py` modified +29/-11 (40 lines); hunks: -59,13 +59,20; -241,9 +248,15 @@ def __init__(; symbols: __init__, forward, load_weights, get_embed_and_head, touching `__init__, forward, load_weights`; `python/sglang/srt/models/gemma4_causal.py` modified +27/-9 (36 lines); hunks: -74,6 +74,21 @@ def get_attention_sliding_window_size(config):; -109,11 +124,12 @@ def pp_filter_load_weight(; symbols: get_attention_sliding_window_size, load_tied_lm_head, pp_filter_load_weight, __init__, touching `get_attention_sliding_window_size, load_tied_lm_head, pp_filter_load_weight`; `python/sglang/srt/models/gemma4_vision.py` modified +25/-6 (31 lines); hunks: -30,7 +30,17; -173,7 +183,9 @@ def __init__(; symbols: __init__, _select_backend, forward, touching `__init__, _select_backend, forward`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +29/-11 (40 lines); hunks: -59,13 +59,20; -241,9 +248,15 @@ def __init__(; symbols: __init__, forward, load_weights, get_embed_and_head
  - `python/sglang/srt/models/gemma4_causal.py` modified +27/-9 (36 lines); hunks: -74,6 +74,21 @@ def get_attention_sliding_window_size(config):; -109,11 +124,12 @@ def pp_filter_load_weight(; symbols: get_attention_sliding_window_size, load_tied_lm_head, pp_filter_load_weight, __init__
  - `python/sglang/srt/models/gemma4_vision.py` modified +25/-6 (31 lines); hunks: -30,7 +30,17; -173,7 +183,9 @@ def __init__(; symbols: __init__, _select_backend, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -59,13 +59,20 @@
-from sglang.srt.models.gemma4_causal import Gemma4TextModel, pp_filter_load_weight
+from sglang.srt.models.gemma4_causal import (
+    Gemma4TextModel,
+    load_tied_lm_head,
+    pp_filter_load_weight,
+)
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -74,6 +74,21 @@ def get_attention_sliding_window_size(config):
+def load_tied_lm_head(
+    loaded_weight, *, params_dict, loaded_params, head_param_name="lm_head.weight"
+):
+    """Load a tied embedding into an lm_head the runtime could not alias.
+    No-op when this rank holds no lm_head.
+    """
diff -- python/sglang/srt/models/gemma4_vision.py
@@ -30,7 +30,17 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +29/-11; `python/sglang/srt/models/gemma4_causal.py` modified +27/-9; `python/sglang/srt/models/gemma4_vision.py` modified +25/-6
- Risk and verification: The diff ships test coverage in `python/sglang/test/cpu_test_utils.py`, `test/registered/cpu/test_extend.py`, `test/registered/cpu/test_moe.py`, `test/registered/cpu/test_rope.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #32440 - fix(gemma4): quantize MTP bridge projections

- Link: https://github.com/sgl-project/sglang/pull/32440
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_mtp.py`; associated commits `b1707996e8c5`
- Diff scope read: GitHub Pull Request files API returned 1 files, +2/-2, 18 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(gemma4): quantize MTP bridge projections"; model line: Gemma 4; category: bug fix; main diff: `python/sglang/srt/models/gemma4_mtp.py`; technical summary: Covers "fix(gemma4): quantize MTP bridge projections"; the main implementation surface is `python/sglang/srt/models/gemma4_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/gemma4_mtp.py` modified +2/-2 (4 lines); hunks: -91,7 +91,7 @@ def __init__(; -103,7 +103,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mtp.py` modified +2/-2 (4 lines); hunks: -91,7 +91,7 @@ def __init__(; -103,7 +103,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mtp.py
@@ -91,7 +91,7 @@ def __init__(
-            quant_config=None,
+            quant_config=quant_config,
@@ -103,7 +103,7 @@ def __init__(
-            quant_config=None,
+            quant_config=quant_config,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/gemma4_mtp.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35809 - fix(gemma4): set lm_head_is_tied for Gemma4UnifiedForConditionalGeneration

- Link: https://github.com/sgl-project/sglang/pull/35809
- Status/date: merged / 2026-09-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_unified.py`; associated commits `08b192240540`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-1, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_unified.py` modified +2/-1 (3 lines); hunks: -190,7 +190,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_unified.py` modified +2/-1 (3 lines); hunks: -190,7 +190,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_unified.py
@@ -190,7 +190,8 @@ def __init__(
-        if self.pp_group.world_size == 1 and text_tie:
+        self.lm_head_is_tied = self.pp_group.world_size == 1 and text_tie
+        if self.lm_head_is_tied:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_unified.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_unified.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42311 - [Refactor] Build the ZAYA1, IQuest-Q1 and Gemma 4 decoders from stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/42311
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`; associated commits `71b04e02cfd8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 10 files, +433/-174, 1082 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_causal.py` modified +96/-46 (142 lines); hunks: -33,6 +33,16; -219,6 +229,7 @@ def __init__(; symbols: __init__, routing_function, forward, touching `__init__, routing_function, forward`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +96/-46 (142 lines); hunks: -33,6 +33,16; -219,6 +229,7 @@ def __init__(; symbols: __init__, routing_function, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -33,6 +33,16 @@
+from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
+from sglang.srt.layers.layer_boundary import (
+    SumGroup,
+    declare_attn,
+    declare_ffn,
+    make_stages,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +96/-46
- Risk and verification: The diff ships test coverage in `test/registered/unit/layer_boundary/test_boundary_output_contracts.py`, `test/registered/unit/models/test_zaya_mod_tp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42019 - [Gemma4][Attention] Enable Gemma4 FA4 on SM90 with head-dim 512 support

- Link: https://github.com/sgl-project/sglang/pull/42019
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_mm.py`; associated commits `37678784c637`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 11 files, +485/-25, 824 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_mm.py` modified +44/-4 (48 lines); hunks: -335,11 +335,51 @@ def prepare_attn_masks(; -413,10 +453,10 @@ def prepare_attn_masks(; symbols: prepare_attn_masks, get_image_feature, touching `prepare_attn_masks, get_image_feature`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +44/-4 (48 lines); hunks: -335,11 +335,51 @@ def prepare_attn_masks(; -413,10 +453,10 @@ def prepare_attn_masks(; symbols: prepare_attn_masks, get_image_feature
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -335,11 +335,51 @@ def prepare_attn_masks(
-        Currently only the TritonAttnBackend supports this.
+        Triton and FA4 use causal attention for image spans split across chunks.
-        if not isinstance(get_attn_backend(), TritonAttnBackend):
+        attn_backend = get_attn_backend()
+        prefill_backend = getattr(attn_backend, "prefill_backend", attn_backend)
+        if getattr(prefill_backend, "fa_impl_ver", None) == 4:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +44/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46816 - [Fix] [Intel] gemma4: Bidirectional image attention on the intel_xpu backend

- Link: https://github.com/sgl-project/sglang/pull/46816
- Status/date: merged / 2026-11-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Google/Gemma4.mdx`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `cc69762cb73c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +139/-9, 259 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_mm.py` modified +30/-2 (32 lines); hunks: -66,7 +66,7; -327,17 +327,29 @@ def prepare_attn_masks(; symbols: prepare_attn_masks, touching `prepare_attn_masks`; `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -107,6 +107,7 @@ The Gemma 4 series offers models in various sizes and archit....
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +30/-2 (32 lines); hunks: -66,7 +66,7; -327,17 +327,29 @@ def prepare_attn_masks(; symbols: prepare_attn_masks
  - `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -107,6 +107,7 @@ The Gemma 4 series offers models in various sizes and archit...
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -66,7 +66,7 @@
-from sglang.srt.utils import add_prefix, cpu_has_amx_support, is_cpu
+from sglang.srt.utils import add_prefix, cpu_has_amx_support, is_cpu, is_xpu
@@ -327,17 +327,29 @@ def prepare_attn_masks(
+        sliding_layers_only: bool = True,
-        tokens), not across items.
+        tokens), not across items, and only for checkpoints with
diff -- docs/cookbook/autoregressive/Google/Gemma4.mdx
@@ -107,6 +107,7 @@ The Gemma 4 series offers models in various sizes and architectures, optimized f
+- **Attention backend on Intel XPU (BMG)**: for the 12B, 26B-A4B and 31B models (`use_bidirectional_attention: "vision"`), `--attention-backend intel_xpu` gives image tokens bidir
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +30/-2
  - docs: `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44399 - [Feat] gemma4: per-layer attention backend

- Link: https://github.com/sgl-project/sglang/pull/44399
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_mm.py`; associated commits `62384de1ae5e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 12 files, +546/-58, 947 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_mm.py` modified +3/-1 (4 lines); hunks: -351,7 +351,9 @@ def prepare_attn_masks(; symbols: prepare_attn_masks, touching `prepare_attn_masks`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +3/-1 (4 lines); hunks: -351,7 +351,9 @@ def prepare_attn_masks(; symbols: prepare_attn_masks
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -351,7 +351,9 @@ def prepare_attn_masks(
-        if getattr(prefill_backend, "fa_impl_ver", None) == 4:
+        if getattr(prefill_backend, "fa_impl_ver", None) == 4 or getattr(
+            prefill_backend, "fa3_upgrades_to_fa4", False
+        ):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +3/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41635 - [Feat] gemma4: Add out-of-tree MoE expert executor selection

- Link: https://github.com/sgl-project/sglang/pull/41635
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`; associated commits `600dd9e57a7d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +375/-4, 442 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_causal.py` modified +25/-3 (28 lines); hunks: -53,6 +53,7; -241,6 +242,7 @@ def __init__(; symbols: __init__, routing_function, touching `__init__, routing_function`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +25/-3 (28 lines); hunks: -53,6 +53,7; -241,6 +242,7 @@ def __init__(; symbols: __init__, routing_function
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -53,6 +53,7 @@
+from sglang.srt.layers.moe.expert_executor import MoeExpertExecutorContext
@@ -241,6 +242,7 @@ def __init__(
+        parallel = get_parallel()
@@ -283,16 +285,36 @@ def routing_function(
-        experts_type = get_moe_impl_class(quant_config)
+        num_redundant_experts = get_exec().moe.ep_num_redundant_experts
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +25/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_causal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48563 - [Perf] [NVIDIA] gemma4: fuse the TP all-reduce with the layer epilogue and FP8 quant on NVLink multicast

- Link: https://github.com/sgl-project/sglang/pull/48563
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/communication/gemma4_ar_fusion.py`, `python/sglang/srt/models/gemma4_causal.py`, `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py`, `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; associated commits `a20aba1937d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +1308/-1, 1365 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: default_min_tokens, requested, _State, _get_state, touching `default_min_tokens, requested, _State`; `python/sglang/srt/models/gemma4_causal.py` modified +138/-1 (139 lines); hunks: -35,6 +35,7; -66,6 +67,7; symbols: __init__, _ar_fusion_linear_reason, _maybe_init_ar_fusion, _ar_fusion_applies, touching `__init__, _ar_fusion_linear_reason, _maybe_init_ar_fusion`; `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: _Symm, __init__, _init, _buffers, touching `_Symm, __init__, _init`; `python/sglang/kernels/ops/communication/gemma4_ar_fusion.py` added +168/-0 (168 lines); hunks: -0,0 +1,168; symbols: threads_for, _jit_module, register_comm, _comm, touching `threads_for, _jit_module, register_comm`.
- Code diff details:
  - `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` added +245/-0 (245 lines); hunks: -0,0 +1,245; symbols: default_min_tokens, requested, _State, _get_state
  - `python/sglang/srt/models/gemma4_causal.py` modified +138/-1 (139 lines); hunks: -35,6 +35,7; -66,6 +67,7; symbols: __init__, _ar_fusion_linear_reason, _maybe_init_ar_fusion, _ar_fusion_applies
  - `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` added +210/-0 (210 lines); hunks: -0,0 +1,210; symbols: _Symm, __init__, _init, _buffers
  - `python/sglang/kernels/ops/communication/gemma4_ar_fusion.py` added +168/-0 (168 lines); hunks: -0,0 +1,168; symbols: threads_for, _jit_module, register_comm, _comm
  - `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` added +163/-0 (163 lines); hunks: -0,0 +1,163; symbols: _init, _stock_all_reduce, _symm, _buffers
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/communication/gemma4_ar_fusion.py
@@ -0,0 +1,245 @@
+"""Gemma-4 fused all-reduce sites: glue between ``models/gemma4_causal.py`` and
+``kernels.ops.communication.gemma4_ar_fusion``.
+Opt-in with ``SGLANG_GEMMA4_AR_FUSION=1``. Extend batches of
+``SGLANG_GEMMA4_AR_FUSION_MIN_TOKENS`` (default per TP size, see
+``DEFAULT_MIN_TOKENS``) .. ``_MAX_TOKENS`` tokens run every
+TP all-reduce + RMSNorm -> residual add (x layer_scalar) -> RMSNorm -> per-128
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -35,6 +35,7 @@
+from sglang.srt.layers.communication import gemma4_ar_fusion
@@ -66,6 +67,7 @@
+from sglang.srt.model_executor.forward_mode import ForwardMode
@@ -74,7 +76,13 @@
-from sglang.srt.runtime_context import get_exec, get_parallel, get_server_args
+from sglang.srt.runtime_context import (
diff -- test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py
@@ -0,0 +1,210 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` added +245/-0; `python/sglang/srt/models/gemma4_causal.py` modified +138/-1; `python/sglang/kernels/ops/communication/gemma4_ar_fusion.py` added +168/-0
  - tests: `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` added +210/-0; `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` added +163/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`, `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49160 - [Test] gemma4: Stop the AR fusion test from deadlocking on a tolerance miss

- Link: https://github.com/sgl-project/sglang/pull/49160
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; associated commits `05a0d7f192b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +8/-4, 36 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +8/-4 (12 lines); hunks: -159,17 +159,20 @@ def test_site(hidden: int, rows: int, round_a: bool):; -200,9 +203,10 @@ def test_final(hidden: int, rows: int):; symbols: test_site, test_final, touching `test_site, test_final`.
- Code diff details:
  - `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +8/-4 (12 lines); hunks: -159,17 +159,20 @@ def test_site(hidden: int, rows: int, round_a: bool):; -200,9 +203,10 @@ def test_final(hidden: int, rows: int):; symbols: test_site, test_final
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py
@@ -159,17 +159,20 @@ def test_site(hidden: int, rows: int, round_a: bool):
+    # gather before any assert: a rank that fails alone would hang its peers
+    all_out, all_scales = _gather(out), _gather(scales)
+    # atol: one bf16 ulp of the first norm (1/32 for |a| < 8) times the 0.75 scalar
-        residual.float(), ref_res[row0 : row0 + mine].float(), rtol=2e-2, atol=2e-2
+        residual.float(), ref_res[row0 : row0 + mine].float(), rtol=2e-2, atol=3e-2
-    for name, t in (("out", out), ("scales", scales)):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +8/-4
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46663 - [Fix] gemma4: Fix Bolt E4B and Gemma4 prefill CUDA graphs

- Link: https://github.com/sgl-project/sglang/pull/46663
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `4b2137e5dc1e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +44/-9, 136 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_causal.py` modified +6/-6 (12 lines); hunks: -433,6 +433,7 @@ def __init__(; -1033,13 +1034,12 @@ def forward(; symbols: __init__, forward, touching `__init__, forward`; `python/sglang/srt/models/gemma4_mm.py` modified +4/-0 (4 lines); hunks: -716,6 +716,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +6/-6 (12 lines); hunks: -433,6 +433,7 @@ def __init__(; -1033,13 +1034,12 @@ def forward(; symbols: __init__, forward
  - `python/sglang/srt/models/gemma4_mm.py` modified +4/-0 (4 lines); hunks: -716,6 +716,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -433,6 +433,7 @@ def __init__(
+            graph_layer_id=self.layer_id,
@@ -1033,13 +1034,12 @@ def forward(
-            if (input_ids is None) ^ (input_embeds is not None):
-                raise ValueError(
-                    "You must specify exactly one of input_ids or inputs_embeds"
-                )
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -716,6 +716,10 @@ def forward(
+        # Graph PLE lookup needs the IDs from before multimodal embedding clamps them.
+        if is_first_rank and forward_batch.contains_mm_inputs():
+            input_ids = input_ids.clone()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +6/-6; `python/sglang/srt/models/gemma4_mm.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49346 - [Test] gemma4: Cover the multimem.ld_reduce rounding in the AR fusion residual check

- Link: https://github.com/sgl-project/sglang/pull/49346
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; associated commits `340f70fbe284`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-2, 13 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +3/-2 (5 lines); hunks: -162,9 +162,10 @@ def test_site(hidden: int, rows: int, round_a: bool):; symbols: test_site, touching `test_site`.
- Code diff details:
  - `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +3/-2 (5 lines); hunks: -162,9 +162,10 @@ def test_site(hidden: int, rows: int, round_a: bool):; symbols: test_site
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py
@@ -162,9 +162,10 @@ def test_site(hidden: int, rows: int, round_a: bool):
-    # atol: one bf16 ulp of the first norm (1/32 for |a| < 8) times the 0.75 scalar
+    # multimem.ld_reduce does not round to nearest, so x can sit one bf16 ulp off the
+    # fp32 sum; that moves a = bf16(norm(x)) by up to two ulps (2/32 for |a| < 8), times 0.75
-        residual.float(), ref_res[row0 : row0 + mine].float(), rtol=2e-2, atol=3e-2
+        residual.float(), ref_res[row0 : row0 + mine].float(), rtol=2e-2, atol=5e-2
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +3/-2
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41293 - [Fix] gemma4: Honor OOT attention defaults

- Link: https://github.com/sgl-project/sglang/pull/41293
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/gemma4.py`; associated commits `1f7eef8e39ed`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +131/-20, 220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/gemma4.py` modified +42/-7 (49 lines); hunks: -9,10 +9,47; -27,21 +64,19 @@ def _gemma4_overrides(server_args: Any, hf_config: Any) -> d...; symbols: gemma4_attention_backends, _gemma4_default_attention_backend, _gemma4_overrides, touching `gemma4_attention_backends, _gemma4_default_attention_backend, _gemma4_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/gemma4.py` modified +42/-7 (49 lines); hunks: -9,10 +9,47; -27,21 +64,19 @@ def _gemma4_overrides(server_args: Any, hf_config: Any) -> d...; symbols: gemma4_attention_backends, _gemma4_default_attention_backend, _gemma4_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/gemma4.py
@@ -9,10 +9,47 @@
+from sglang.srt.platforms import current_platform
+_BUILTIN_ATTENTION_BACKENDS = (
+    "trtllm_mha",
+    "triton",
+    "fa4",
+    "fa3",
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/gemma4.py` modified +42/-7
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/gemma4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #50002 - [Perf] [NVIDIA] gemma4: write o_proj/down_proj partials straight into the AR-fusion symmetric buffer

- Link: https://github.com/sgl-project/sglang/pull/50002
- Status/date: merged / 2026-11-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/communication/gemma4_ar_fusion.py`, `python/sglang/srt/models/gemma4_causal.py`, `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; associated commits `5dc801cee30e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +375/-36, 593 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_causal.py` modified +17/-5 (22 lines); hunks: -475,8 +475,10 @@ def forward(; -573,7 +575,9 @@ def forward(; symbols: forward, _forward_ar_fusion, touching `forward, _forward_ar_fusion`; `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` modified +9/-3 (12 lines); hunks: -175,10 +175,16 @@ def rows(self, num_tokens: int) -> Tuple[int, int]:; symbols: rows, partial_out, _stage, site, touching `rows, partial_out, _stage`; `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +84/-0 (84 lines); hunks: -10,6 +10,7; -23,6 +24,11; symbols: test_final, test_site_reads_a_gemm_written_partial, test_stage_skips_the_copy_for_its_own_buffer, touching `test_final, test_site_reads_a_gemm_written_partial, test_stage_skips_the_copy_for_its_own_buffer`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +17/-5 (22 lines); hunks: -475,8 +475,10 @@ def forward(; -573,7 +575,9 @@ def forward(; symbols: forward, _forward_ar_fusion
  - `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` modified +9/-3 (12 lines); hunks: -175,10 +175,16 @@ def rows(self, num_tokens: int) -> Tuple[int, int]:; symbols: rows, partial_out, _stage, site
  - `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +84/-0 (84 lines); hunks: -10,6 +10,7; -23,6 +24,11; symbols: test_final, test_site_reads_a_gemm_written_partial, test_stage_skips_the_copy_for_its_own_buffer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -475,8 +475,10 @@ def forward(
+        output_tensor: Optional[torch.Tensor] = None,
+        """``output_tensor``: optional caller-owned storage for o_proj's result."""
@@ -573,7 +575,9 @@ def forward(
-        output, _ = self.o_proj(attn_output)
+        # pass output_tensor only when given: LoRA-wrapped layers do not take it
+        kwargs = {} if output_tensor is None else {"output_tensor": output_tensor}
diff -- python/sglang/srt/layers/communication/gemma4_ar_fusion.py
@@ -175,10 +175,16 @@ def rows(self, num_tokens: int) -> Tuple[int, int]:
+    def partial_out(self, num_tokens: int) -> torch.Tensor:
+        """The symmetric storage a site reads its partial sums from. Pass it to
+        the producing linear (``RowParallelLinear(output_tensor=...)``) so the
+        GEMM writes it directly; a partial that lives elsewhere is copied in."""
+        return self.partial.tensor[:num_tokens]
-        T = partial.shape[0]
diff -- test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py
@@ -10,6 +10,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +17/-5; `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` modified +9/-3
  - tests: `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +84/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49511 - [Feat] gemma4: Support --language-model-only

- Link: https://github.com/sgl-project/sglang/pull/49511
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Google/Gemma4.mdx`, `python/sglang/srt/models/gemma4_mm.py`, `test/registered/unit/models/test_gemma4_language_model_only.py`; associated commits `41ceffe676ba`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +124/-1, 161 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_gemma4_language_model_only.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: build_config, TestGemma4LanguageModelOnly, setUp, _param_names, touching `build_config, TestGemma4LanguageModelOnly, setUp`; `python/sglang/srt/models/gemma4_mm.py` modified +12/-1 (13 lines); hunks: -180,7 +180,14 @@ def __init__(; -938,6 +945,10 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: __init__, load_weights, touching `__init__, load_weights`; `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -112,6 +112,7 @@ The Gemma 4 series offers models in various sizes and archit....
- Code diff details:
  - `test/registered/unit/models/test_gemma4_language_model_only.py` added +109/-0 (109 lines); hunks: -0,0 +1,109; symbols: build_config, TestGemma4LanguageModelOnly, setUp, _param_names
  - `python/sglang/srt/models/gemma4_mm.py` modified +12/-1 (13 lines); hunks: -180,7 +180,14 @@ def __init__(; -938,6 +945,10 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.T...; symbols: __init__, load_weights
  - `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0 (1 lines); hunks: -112,6 +112,7 @@ The Gemma 4 series offers models in various sizes and archit...
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_gemma4_language_model_only.py
@@ -0,0 +1,109 @@
+"""Gemma4 --language-model-only drops the vision stack and nothing else."""
+import socket
+import unittest
+import torch
+from transformers import Gemma4Config, Gemma4TextConfig, Gemma4VisionConfig
+from sglang.srt.distributed.parallel_state import (
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -180,7 +180,14 @@ def __init__(
-        if self.pp_group.is_first_rank:
+        # --language-model-only builds neither: multimodal requests are rejected
+        # before they reach the model.
+        if config.language_model_only:
+            self.vision_tower = None
+            self.embed_vision = None
diff -- docs/cookbook/autoregressive/Google/Gemma4.mdx
@@ -112,6 +112,7 @@ The Gemma 4 series offers models in various sizes and architectures, optimized f
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_gemma4_language_model_only.py` added +109/-0
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +12/-1
  - docs: `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +1/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_gemma4_language_model_only.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50941 - [Fix] gemma4: Feed the AR fusion test's DeepGEMM UE8M0 weight scales on Blackwell

- Link: https://github.com/sgl-project/sglang/pull/50941
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; associated commits `56d5f6cb71ac`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-0, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +6/-0 (6 lines); hunks: -28,6 +28,7; -233,6 +234,11 @@ def test_site_reads_a_gemm_written_partial(rows: int):; symbols: test_site_reads_a_gemm_written_partial, touching `test_site_reads_a_gemm_written_partial`.
- Code diff details:
  - `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +6/-0 (6 lines); hunks: -28,6 +28,7; -233,6 +234,11 @@ def test_site_reads_a_gemm_written_partial(rows: int):; symbols: test_site_reads_a_gemm_written_partial
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py
@@ -28,6 +28,7 @@
+    requant_weight_ue8m0,
@@ -233,6 +234,11 @@ def test_site_reads_a_gemm_written_partial(rows: int):
+    if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
+        # Blackwell DeepGEMM reads packed UE8M0 scales, which the loader requantizes to
+        weight, weight_scale = requant_weight_ue8m0(
+            weight, weight_scale, [GROUP, GROUP]
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +6/-0
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50228 - [Perf] [NVIDIA] gemma4: run the fused all-reduce sites for decode batches inside the decode CUDA graphs

- Link: https://github.com/sgl-project/sglang/pull/50228
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/layers/communication/gemma4_ar_fusion.py`, `python/sglang/srt/models/gemma4_causal.py`, `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py`, `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; associated commits `27997a872f3d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +297/-63, 646 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` modified +33/-27 (60 lines); hunks: -1,14 +1,15; -24,19 +25,20; symbols: default_min_tokens, _tma_aligned_rows, scales_view, requested, touching `default_min_tokens, _tma_aligned_rows, scales_view`; `python/sglang/srt/models/gemma4_causal.py` modified +6/-4 (10 lines); hunks: -1050,7 +1050,7 @@ def _ar_fusion_applies(; -1071,10 +1071,12 @@ def _forward_ar_fusion(; symbols: _ar_fusion_applies, _forward_ar_fusion, touching `_ar_fusion_applies, _forward_ar_fusion`; `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +187/-5 (192 lines); hunks: -1,6 +1,7; -10,6 +11,7; symbols: _Symm, __init__, _init, _buffers, touching `_Symm, __init__, _init`; `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` modified +47/-17 (64 lines); hunks: -1,13 +1,15; -17,15 +19,17; symbols: _rotations, _symm, _buffers, benchmark, touching `_rotations, _symm, _buffers`.
- Code diff details:
  - `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` modified +33/-27 (60 lines); hunks: -1,14 +1,15; -24,19 +25,20; symbols: default_min_tokens, _tma_aligned_rows, scales_view, requested
  - `python/sglang/srt/models/gemma4_causal.py` modified +6/-4 (10 lines); hunks: -1050,7 +1050,7 @@ def _ar_fusion_applies(; -1071,10 +1071,12 @@ def _forward_ar_fusion(; symbols: _ar_fusion_applies, _forward_ar_fusion
  - `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +187/-5 (192 lines); hunks: -1,6 +1,7; -10,6 +11,7; symbols: _Symm, __init__, _init, _buffers
  - `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` modified +47/-17 (64 lines); hunks: -1,13 +1,15; -17,15 +19,17; symbols: _rotations, _symm, _buffers, benchmark
  - `python/sglang/kernels/ops/communication/gemma4_ar_fusion.py` modified +3/-1 (4 lines); hunks: -17,7 +17,9
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/communication/gemma4_ar_fusion.py
@@ -1,14 +1,15 @@
-Opt-in with ``SGLANG_GEMMA4_AR_FUSION=1``. Extend batches of
-``SGLANG_GEMMA4_AR_FUSION_MIN_TOKENS`` (default per TP size, see
-``DEFAULT_MIN_TOKENS``) .. ``_MAX_TOKENS`` tokens run every
+Opt-in with ``SGLANG_GEMMA4_AR_FUSION=1``. Extend, mixed and decode batches
+of up to ``SGLANG_GEMMA4_AR_FUSION_MAX_TOKENS`` tokens run every
-takes the regular path. Needs SM90 with NVLink multicast (the TP group's
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -1050,7 +1050,7 @@ def _ar_fusion_applies(
-            (mode == ForwardMode.EXTEND or mode.is_mixed())
+            (mode in (ForwardMode.DECODE, ForwardMode.EXTEND) or mode.is_mixed())
@@ -1071,10 +1071,12 @@ def _forward_ar_fusion(
-        if not fusion.used:
-            fusion.used = True
+        kind = "decode" if forward_batch.forward_mode.is_decode() else "extend"
diff -- test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py
@@ -1,6 +1,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/layers/communication/gemma4_ar_fusion.py` modified +33/-27; `python/sglang/srt/models/gemma4_causal.py` modified +6/-4; `python/sglang/kernels/ops/communication/gemma4_ar_fusion.py` modified +3/-1
  - tests: `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +187/-5; `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` modified +47/-17
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`, `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #47824 - [Fix] [Intel] gemma4: Enable GPTQ INT4 inference on CPU

- Link: https://github.com/sgl-project/sglang/pull/47824
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`; associated commits `d215bb3b8c20`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +37/-18, 148 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_causal.py` modified +1/-1 (2 lines); hunks: -206,7 +206,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +1/-1 (2 lines); hunks: -206,7 +206,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -206,7 +206,7 @@ def __init__(
-            quant_config=None,
+            quant_config=quant_config,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_causal.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51615 - [Fix] gemma4: Exclude padding and preserve range during vision pooling

- Link: https://github.com/sgl-project/sglang/pull/51615
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_vision.py`, `test/registered/unit/models/test_gemma4_vision_pooling.py`; associated commits `8f060f8337fd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +63/-13, 122 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_gemma4_vision_pooling.py` added +55/-0 (55 lines); hunks: -0,0 +1,55; symbols: TestGemma4VisionPooling, setUp, test_padding_does_not_change_first_image_token, test_fp16_scaling_before_standardization, touching `TestGemma4VisionPooling, setUp, test_padding_does_not_change_first_image_token`; `python/sglang/srt/models/gemma4_vision.py` modified +8/-12 (20 lines); hunks: -481,11 +481,10 @@ def forward(; -531,14 +530,14 @@ def forward(; symbols: forward, Gemma4VisionPooler, __init__, _avg_pool_by_positions, touching `forward, Gemma4VisionPooler, __init__`.
- Code diff details:
  - `test/registered/unit/models/test_gemma4_vision_pooling.py` added +55/-0 (55 lines); hunks: -0,0 +1,55; symbols: TestGemma4VisionPooling, setUp, test_padding_does_not_change_first_image_token, test_fp16_scaling_before_standardization
  - `python/sglang/srt/models/gemma4_vision.py` modified +8/-12 (20 lines); hunks: -481,11 +481,10 @@ def forward(; -531,14 +530,14 @@ def forward(; symbols: forward, Gemma4VisionPooler, __init__, _avg_pool_by_positions
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_gemma4_vision_pooling.py
@@ -0,0 +1,55 @@
+import unittest
+import torch
+from transformers import Gemma4VisionConfig
+from sglang.srt.models.gemma4_vision import Gemma4VisionEncoder
+from sglang.test.ci.ci_register import register_cpu_ci
+from sglang.test.test_utils import CustomTestCase
diff -- python/sglang/srt/models/gemma4_vision.py
@@ -481,11 +481,10 @@ def forward(
-    def __init__(self, config: Gemma4VisionConfig, mask_pad_before_pool: bool = False):
+    def __init__(self, config: Gemma4VisionConfig):
-        self.mask_pad_before_pool = mask_pad_before_pool
@@ -531,14 +530,14 @@ def forward(
-            if self.mask_pad_before_pool:
-                hidden_states = hidden_states.masked_fill(
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_gemma4_vision_pooling.py` added +55/-0
  - runtime: `python/sglang/srt/models/gemma4_vision.py` modified +8/-12
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_gemma4_vision_pooling.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51718 - [Fix] gemma4: Keep valid vision patches when pooling is skipped

- Link: https://github.com/sgl-project/sglang/pull/51718
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_vision.py`; associated commits `ea442ff4ab19`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +35/-1, 44 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_vision.py` modified +1/-1 (2 lines); hunks: -529,7 +529,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_vision.py` modified +1/-1 (2 lines); hunks: -529,7 +529,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_vision.py
@@ -529,7 +529,7 @@ def forward(
-            mask = padding_positions
+            mask = ~padding_positions
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_vision.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_vision.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51616 - [Fix] function_call: Preserve text between and after Gemma 4 tool calls

- Link: https://github.com/sgl-project/sglang/pull/51616
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`; associated commits `fa4e39b36b10`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +9/-10, 65 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/gemma4_detector.py` modified +7/-8 (15 lines); hunks: -247,14 +247,17 @@ def __init__(self):; -270,7 +273,7 @@ def _extract_tool_calls(text: str) -> list:; symbols: __init__, _extract_tool_calls, has_tool_call, touching `__init__, _extract_tool_calls, has_tool_call`.
- Code diff details:
  - `python/sglang/srt/function_call/gemma4_detector.py` modified +7/-8 (15 lines); hunks: -247,14 +247,17 @@ def __init__(self):; -270,7 +273,7 @@ def _extract_tool_calls(text: str) -> list:; symbols: __init__, _extract_tool_calls, has_tool_call
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/gemma4_detector.py
@@ -247,14 +247,17 @@ def __init__(self):
-    def _extract_tool_calls(text: str) -> list:
-        """Extract (func_name, args_str) pairs using brace-balanced parsing."""
+    def _extract_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
+        """Return text outside tool blocks and the parsed (name, arguments) pairs."""
+        normal_text = []
+                normal_text.append(text[search_from:])
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/gemma4_detector.py` modified +7/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/gemma4_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51592 - [Fix] function_call: Use call order for Gemma4 streaming tool indices

- Link: https://github.com/sgl-project/sglang/pull/51592
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`; associated commits `459b85fb6884`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +22/-10, 74 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/gemma4_detector.py` modified +2/-9 (11 lines); hunks: -244,7 +244,6 @@ def __init__(self):; -316,8 +315,6 @@ def parse_streaming_increment(; symbols: __init__, _extract_tool_calls, parse_streaming_increment, touching `__init__, _extract_tool_calls, parse_streaming_increment`.
- Code diff details:
  - `python/sglang/srt/function_call/gemma4_detector.py` modified +2/-9 (11 lines); hunks: -244,7 +244,6 @@ def __init__(self):; -316,8 +315,6 @@ def parse_streaming_increment(; symbols: __init__, _extract_tool_calls, parse_streaming_increment
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/gemma4_detector.py
@@ -244,7 +244,6 @@ def __init__(self):
-        self._tool_indices: Optional[dict] = None
@@ -316,8 +315,6 @@ def parse_streaming_increment(
-        if self._tool_indices is None:
-            self._tool_indices = self._get_tool_indices(tools)
@@ -377,9 +374,7 @@ def parse_streaming_increment(
-                                        tool_index=self._tool_indices.get(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/gemma4_detector.py` modified +2/-9
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/gemma4_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52126 - [Fix] jit: Import the rotation helper from marker.timing in the Gemma4 AR fusion benchmark

- Link: https://github.com/sgl-project/sglang/pull/52126
- Status/date: merged / 2026-11-21
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py`; associated commits `2a2a15acef26`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7.
- Code diff details:
  - `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` modified +1/-1 (2 lines); hunks: -24,7 +24,7
- Key code excerpts:

```diff
diff -- test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py
@@ -24,7 +24,7 @@
-from sglang.kernels.jit.benchmark.marker import _calculate_rotation_count
+from sglang.kernels.jit.benchmark.marker.timing import _calculate_rotation_count
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/benchmark/communication/bench_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #51778 - [Fix] gemma4: Scope Triton image masks to sliding layers

- Link: https://github.com/sgl-project/sglang/pull/51778
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_mm.py`; associated commits `9ea1fd7a2c2a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +141/-22, 276 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_mm.py` modified +9/-5 (14 lines); hunks: -312,12 +312,13 @@ def prepare_attn_masks(; -462,6 +463,9 @@ def prepare_attn_masks(; symbols: prepare_attn_masks, get_image_feature, touching `prepare_attn_masks, get_image_feature`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_mm.py` modified +9/-5 (14 lines); hunks: -312,12 +312,13 @@ def prepare_attn_masks(; -462,6 +463,9 @@ def prepare_attn_masks(; symbols: prepare_attn_masks, get_image_feature
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -312,12 +312,13 @@ def prepare_attn_masks(
+        Triton and XPU scope image attention to sliding-window layers when
+        ``sliding_layers_only`` (HF Gemma 4 keeps full-attention layers causal;
+        DiffusionGemma does not). FA4 layer scoping is not handled here yet.
-        XPU passes Gemma 3's per-token image-block ids to the sgl-kernel-xpu
-        prefill, on sliding-window layers only when ``sliding_layers_only`` (HF
-        Gemma 4 keeps full-attention layers causal; DiffusionGemma does not).
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_mm.py` modified +9/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48034 - [Fix] function_call: Parse null and exponent numbers in Gemma4 tool calls

- Link: https://github.com/sgl-project/sglang/pull/48034
- Status/date: merged / 2026-12-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`; associated commits `edd225c79bc6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +51/-3, 76 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/gemma4_detector.py` modified +9/-3 (12 lines); hunks: -1,5 +1,6; -29,11 +30,16 @@ def _parse_gemma4_value(value_str: str) -> object:; symbols: _parse_gemma4_value, touching `_parse_gemma4_value`.
- Code diff details:
  - `python/sglang/srt/function_call/gemma4_detector.py` modified +9/-3 (12 lines); hunks: -1,5 +1,6; -29,11 +30,16 @@ def _parse_gemma4_value(value_str: str) -> object:; symbols: _parse_gemma4_value
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/gemma4_detector.py
@@ -1,5 +1,6 @@
+import math
@@ -29,11 +30,16 @@ def _parse_gemma4_value(value_str: str) -> object:
+    if value_str == "null":
+        return None
-    # Number (int or float)
+    # Number (int or float, including exponent notation)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/gemma4_detector.py` modified +9/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/gemma4_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49782 - [Fix] [Intel] gemma4-diffusion: Serve DiffusionGemma on Intel XPU

- Link: https://github.com/sgl-project/sglang/pull/49782
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/dllm/algorithm/gemma4_renoise.py`; associated commits `8f61d13b5aa6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +130/-5, 199 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/dllm/algorithm/gemma4_renoise.py` modified +3/-2 (5 lines); hunks: -82,9 +82,10 @@ class Gemma4Renoise(DllmAlgorithm):; symbols: Gemma4Renoise, configure_server_args, touching `Gemma4Renoise, configure_server_args`.
- Code diff details:
  - `python/sglang/srt/dllm/algorithm/gemma4_renoise.py` modified +3/-2 (5 lines); hunks: -82,9 +82,10 @@ class Gemma4Renoise(DllmAlgorithm):; symbols: Gemma4Renoise, configure_server_args
- Key code excerpts:

```diff
diff -- python/sglang/srt/dllm/algorithm/gemma4_renoise.py
@@ -82,9 +82,10 @@ class Gemma4Renoise(DllmAlgorithm):
-        if cfg.device != "cuda":
+        if cfg.device not in ("cuda", "xpu"):
-                "DiffusionGemma currently supports CUDA/ROCm GPU execution only"
+                "DiffusionGemma currently supports CUDA/ROCm and Intel XPU GPU "
+                "execution only"
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/dllm/algorithm/gemma4_renoise.py` modified +3/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/dllm/algorithm/gemma4_renoise.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51829 - [Fix] gemma4: Reject malformed vision features before scheduling

- Link: https://github.com/sgl-project/sglang/pull/51829
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_unified.py`, `python/sglang/srt/multimodal/processors/gemma4_validation.py`; associated commits `b7e9734e5b77`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +403/-28, 575 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/gemma4_validation.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: _feature_shape, _as_batched, validate_gemma4_vision_inputs, touching `_feature_shape, _as_batched, validate_gemma4_vision_inputs`; `python/sglang/srt/models/gemma4_mm.py` modified +20/-0 (20 lines); hunks: -16,6 +16,7; -57,7 +58,11; symbols: Gemma4ForConditionalGeneration, build_mm_input_validator, __init__, touching `Gemma4ForConditionalGeneration, build_mm_input_validator, __init__`; `python/sglang/srt/models/gemma4_unified.py` modified +17/-0 (17 lines); hunks: -34,6 +34,7; -50,6 +51,10; symbols: Gemma4UnifiedForConditionalGeneration, build_mm_input_validator, __init__, touching `Gemma4UnifiedForConditionalGeneration, build_mm_input_validator, __init__`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/gemma4_validation.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: _feature_shape, _as_batched, validate_gemma4_vision_inputs
  - `python/sglang/srt/models/gemma4_mm.py` modified +20/-0 (20 lines); hunks: -16,6 +16,7; -57,7 +58,11; symbols: Gemma4ForConditionalGeneration, build_mm_input_validator, __init__
  - `python/sglang/srt/models/gemma4_unified.py` modified +17/-0 (17 lines); hunks: -34,6 +34,7; -50,6 +51,10; symbols: Gemma4UnifiedForConditionalGeneration, build_mm_input_validator, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/gemma4_validation.py
@@ -0,0 +1,81 @@
+"""Validate Gemma 4 vision input metadata before entering model collectives."""
+from typing import Optional, Union
+import torch
+from sglang.srt.managers.req_types import MultimodalInputs, MultimodalProcessorOutput
+from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
+from sglang.srt.multimodal.transport.cuda_vmm import CudaVmmTensorTransportProxy
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -16,6 +16,7 @@
+from functools import partial
@@ -57,7 +58,11 @@
+from sglang.srt.multimodal.mm_input_validation import MultimodalInputValidator
+from sglang.srt.multimodal.processors.gemma4_validation import (
+    validate_gemma4_vision_inputs,
+)
diff -- python/sglang/srt/models/gemma4_unified.py
@@ -34,6 +34,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/gemma4_validation.py` added +81/-0; `python/sglang/srt/models/gemma4_mm.py` modified +20/-0; `python/sglang/srt/models/gemma4_unified.py` modified +17/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/gemma4_validation.py`, `python/sglang/srt/models/gemma4_mm.py`, `python/sglang/srt/models/gemma4_unified.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51717 - [Fix] gemma4: Keep source timestamps for sampled video frames

- Link: https://github.com/sgl-project/sglang/pull/51717
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/gemma4.py`; associated commits `cf6c42125c3c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +74/-10, 130 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/gemma4.py` modified +32/-10 (42 lines); hunks: -17,6 +17,7; -79,8 +80,10 @@ def _get_audio_pad_multiple(self) -> int:; symbols: _get_audio_pad_multiple, _video_decoder_to_tensor, process_mm_data, touching `_get_audio_pad_multiple, _video_decoder_to_tensor, process_mm_data`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/gemma4.py` modified +32/-10 (42 lines); hunks: -17,6 +17,7; -79,8 +80,10 @@ def _get_audio_pad_multiple(self) -> int:; symbols: _get_audio_pad_multiple, _video_decoder_to_tensor, process_mm_data
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/gemma4.py
@@ -17,6 +17,7 @@
+from transformers.video_utils import VideoMetadata, make_batched_metadata
@@ -79,8 +80,10 @@ def _get_audio_pad_multiple(self) -> int:
-    def _video_decoder_to_tensor(self, vdw: VideoDecoderWrapper) -> torch.Tensor:
-        """Convert a VideoDecoderWrapper to a (sampled_frames, C, H, W) uint8 tensor.
+    def _video_decoder_to_tensor(
+        self, vdw: VideoDecoderWrapper
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/gemma4.py` modified +32/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/gemma4.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44851 - [Feat] gemma4: Support encoder-free text serving

- Link: https://github.com/sgl-project/sglang/pull/44851
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Google/Gemma4.mdx`, `docs/src/snippets/autoregressive/gemma4-deployment.jsx`; associated commits `dc98ab85c1d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +90/-17, 220 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +5/-3 (8 lines); hunks: -67,14 +67,14 @@ Gemma 4 is Google's next-generation family of open models, b...; -103,6 +103,8 @@ The Gemma 4 series offers models in various sizes and archit...; `docs/src/snippets/autoregressive/gemma4-deployment.jsx` modified +4/-1 (5 lines); hunks: -92,7 +92,7 @@ export const Gemma4Deployment = () => {; -166,6 +166,9 @@ export const Gemma4Deployment = () => {; `python/sglang/srt/managers/tokenizer_manager.py` modified +3/-2 (5 lines); hunks: -74,9 +74,9; -819,8 +819,9 @@ def init_tokenizer_and_processor(self):; symbols: init_tokenizer_and_processor, touching `init_tokenizer_and_processor`; `python/sglang/srt/hf_transformers/processor.py` modified +12/-0 (12 lines); hunks: -473,3 +473,15 @@ def _get_processor(; symbols: _get_processor, get_text_tokenizer, touching `_get_processor, get_text_tokenizer`.
- Code diff details:
  - `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +5/-3 (8 lines); hunks: -67,14 +67,14 @@ Gemma 4 is Google's next-generation family of open models, b...; -103,6 +103,8 @@ The Gemma 4 series offers models in various sizes and archit...
  - `docs/src/snippets/autoregressive/gemma4-deployment.jsx` modified +4/-1 (5 lines); hunks: -92,7 +92,7 @@ export const Gemma4Deployment = () => {; -166,6 +166,9 @@ export const Gemma4Deployment = () => {
  - `python/sglang/srt/managers/tokenizer_manager.py` modified +3/-2 (5 lines); hunks: -74,9 +74,9; -819,8 +819,9 @@ def init_tokenizer_and_processor(self):; symbols: init_tokenizer_and_processor
  - `python/sglang/srt/hf_transformers/processor.py` modified +12/-0 (12 lines); hunks: -473,3 +473,15 @@ def _get_processor(; symbols: _get_processor, get_text_tokenizer
  - `python/sglang/srt/server_args.py` modified +1/-0 (1 lines); hunks: -356,6 +356,7 @@ def resolved_dict(self) -> dict[str, Any]:; symbols: resolved_dict
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Google/Gemma4.mdx
@@ -67,14 +67,14 @@ Gemma 4 is Google's next-generation family of open models, building on the Gemma
-Gemma 4 (including the encoder-free unified 12B, [sgl-project/sglang#27167](https://github.com/sgl-project/sglang/pull/27167)) is supported on SGLang main. Install it together wit
+Gemma 4 (including the encoder-free unified 12B, [sgl-project/sglang#27167](https://github.com/sgl-project/sglang/pull/27167)) is supported on SGLang main. Install it together wit
-# Install transformers with Gemma 4 support (encoder-free unified family included)
-pip install 'git+https://github.com/huggingface/transformers.git@1423d22f7a3b62e8c70ad67b58ec25cd9b675897'
+# Match SGLang's Transformers dependency
+pip install transformers==5.19.0
diff -- docs/src/snippets/autoregressive/gemma4-deployment.jsx
@@ -92,7 +92,7 @@ export const Gemma4Deployment = () => {
-      e2b: { tp: 1, mem: 0.80 },
+      e2b: { tp: 1, mem: 0.70 },
@@ -166,6 +166,9 @@ export const Gemma4Deployment = () => {
+      if (modelSize === 'e2b') {
+        cmd += ` \\\n  --model-impl sglang \\\n  --language-model-only \\\n  --page-size 64 \\\n  --disable-overlap-schedule \\\n  --cuda-graph-backend-decode full`;
+      }
diff -- python/sglang/srt/managers/tokenizer_manager.py
@@ -74,9 +74,9 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Google/Gemma4.mdx` modified +5/-3; `docs/src/snippets/autoregressive/gemma4-deployment.jsx` modified +4/-1
  - runtime: `python/sglang/srt/managers/tokenizer_manager.py` modified +3/-2; `python/sglang/srt/hf_transformers/processor.py` modified +12/-0; `python/sglang/srt/server_args.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/hf_transformers/processor.py`, `python/sglang/srt/server_args.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #53022 - [Perf] [CPU] gemma4: Fuse attention, FFN, and MoE routing operators

- Link: https://github.com/sgl-project/sglang/pull/53022
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp`, `python/sglang/srt/models/gemma4_causal.py`; associated commits `f2c9e772c888`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +852/-7, 939 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_causal.py` modified +19/-7 (26 lines); hunks: -85,9 +85,22; -269,7 +282,7 @@ def routing_function(; symbols: routing_function, forward, _next_stream, touching `routing_function, forward, _next_stream`; `python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp` added +607/-0 (607 lines); hunks: -0,0 +1,607.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +19/-7 (26 lines); hunks: -85,9 +85,22; -269,7 +282,7 @@ def routing_function(; symbols: routing_function, forward, _next_stream
  - `python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp` added +607/-0 (607 lines); hunks: -0,0 +1,607
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -85,9 +85,22 @@
+from sglang.srt.utils import is_cpu
+_is_cpu = is_cpu()
+if _is_cpu:
+    gemma_qkv_rmsnorm = torch.ops.sgl_kernel.gemma_qkv_rmsnorm_cpu
+    gemma_rmsnorm_residual_scalar = (
+        torch.ops.sgl_kernel.gemma_rmsnorm_residual_scalar_cpu
diff -- python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp
@@ -0,0 +1,607 @@
+// TODO: Fuse TP all-reduce, RMSNorm, residual add, RMSNorm, and FP8 quantization.
+// See gemma4_ar_fusion.py for the CUDA dense prefill path.
+#include <bit>
+#include <limits>
+#include "common.h"
+#include "vec.h"
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +19/-7; `python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp` added +607/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/kernels/aot/csrc/cpu/model/gemma4.cpp`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52081 - [Fix] gemma4: Make DFlash drafts work on a Gemma-4 target

- Link: https://github.com/sgl-project/sglang/pull/52081
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; associated commits `90b32c99049e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +86/-8, 148 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/gemma4_causal.py` modified +7/-0 (7 lines); hunks: -1404,6 +1404,13 @@ def get_attention_sliding_window_size(self):; symbols: get_attention_sliding_window_size, dtype, get_dflash_noise_embedding_scale, set_dflash_layers_to_capture, touching `get_attention_sliding_window_size, dtype, get_dflash_noise_embedding_scale`; `python/sglang/srt/models/gemma4_mm.py` modified +4/-0 (4 lines); hunks: -310,6 +310,10 @@ def get_input_embeddings(self) -> nn.Embedding:; symbols: get_input_embeddings, get_attention_sliding_window_size, get_dflash_noise_embedding_scale, set_dflash_layers_to_capture, touching `get_input_embeddings, get_attention_sliding_window_size, get_dflash_noise_embedding_scale`.
- Code diff details:
  - `python/sglang/srt/models/gemma4_causal.py` modified +7/-0 (7 lines); hunks: -1404,6 +1404,13 @@ def get_attention_sliding_window_size(self):; symbols: get_attention_sliding_window_size, dtype, get_dflash_noise_embedding_scale, set_dflash_layers_to_capture
  - `python/sglang/srt/models/gemma4_mm.py` modified +4/-0 (4 lines); hunks: -310,6 +310,10 @@ def get_input_embeddings(self) -> nn.Embedding:; symbols: get_input_embeddings, get_attention_sliding_window_size, get_dflash_noise_embedding_scale, set_dflash_layers_to_capture
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -1404,6 +1404,13 @@ def get_attention_sliding_window_size(self):
+    def get_dflash_noise_embedding_scale(self) -> float:
+        # DFlash drafts are trained on the raw embedding table (SpecForge, vLLM),
+        # while embed_tokens multiplies by sqrt(hidden_size) in forward. Read it
+        # from the config: under PP the draft sits on the last stage, where
+        # embed_tokens is a PPMissingLayer.
+        return 1.0 / self.config.hidden_size**0.5
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -310,6 +310,10 @@ def get_input_embeddings(self) -> nn.Embedding:
+    def get_dflash_noise_embedding_scale(self) -> float:
+        # Same as Gemma4ForCausalLM: the draft takes the raw embedding.
+        return 1.0 / self.config.text_config.hidden_size**0.5
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/gemma4_causal.py` modified +7/-0; `python/sglang/srt/models/gemma4_mm.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/gemma4_causal.py`, `python/sglang/srt/models/gemma4_mm.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55519 - [Test] gemma4: Give the AR fusion final-site check the ld_reduce rounding bound

- Link: https://github.com/sgl-project/sglang/pull/55519
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; associated commits `3571abd8b246`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-1, 11 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +3/-1 (4 lines); hunks: -259,7 +259,9 @@ def test_final(hidden: int, rows: int):; symbols: test_final, touching `test_final`.
- Code diff details:
  - `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +3/-1 (4 lines); hunks: -259,7 +259,9 @@ def test_final(hidden: int, rows: int):; symbols: test_final
- Key code excerpts:

```diff
diff -- test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py
@@ -259,7 +259,9 @@ def test_final(hidden: int, rows: int):
-    torch.testing.assert_close(out.float(), ref_res.float(), rtol=2e-2, atol=2e-2)
+    # the same residual math as test_site, so the same bound: x one bf16 ulp off from
+    # multimem.ld_reduce moves a = bf16(norm(x)) by up to two ulps, times 0.75
+    torch.testing.assert_close(out.float(), ref_res.float(), rtol=2e-2, atol=5e-2)
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `test/registered/kernels/ops/communication/test_gemma4_ar_fusion.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56377 - [Doc] [CPU] cookbook: add Intel Xeon CPU recipes for Llama-3.1, Gemma-4, EmbeddingGemma2, and Ornith-1.0

- Link: https://github.com/sgl-project/sglang/pull/56377
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/autoregressive/gemma4-deployment.jsx`; associated commits `00c7f4363f01`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +39/-9, 117 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/gemma4-deployment.jsx` modified +9/-3 (12 lines); hunks: -256,8 +256,13 @@ export const Gemma4Deployment = () => {; -449,7 +454,8 @@ export const Gemma4Deployment = () => {.
- Code diff details:
  - `docs/src/snippets/autoregressive/gemma4-deployment.jsx` modified +9/-3 (12 lines); hunks: -256,8 +256,13 @@ export const Gemma4Deployment = () => {; -449,7 +454,8 @@ export const Gemma4Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/gemma4-deployment.jsx
@@ -256,8 +256,13 @@ export const Gemma4Deployment = () => {
-      if (optionName === 'hardware' && value === 'xeon') {
-        next.checkpoint = 'standard';
+      if (
+        (optionName === 'hardware' && value === 'xeon') ||
+        (next.hardware === 'xeon' && optionName === 'modelSize')
+      ) {
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/gemma4-deployment.jsx` modified +9/-3
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/autoregressive/gemma4-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55284 - [Fix] function_call: Flush Gemma 4 text held for a partial tool marker

- Link: https://github.com/sgl-project/sglang/pull/55284
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`; associated commits `aaeeb3bf65a4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +25/-0, 39 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/gemma4_detector.py` modified +6/-0 (6 lines); hunks: -436,6 +436,12 @@ def parse_streaming_increment(; symbols: parse_streaming_increment, finish, supports_structural_tag, touching `parse_streaming_increment, finish, supports_structural_tag`.
- Code diff details:
  - `python/sglang/srt/function_call/gemma4_detector.py` modified +6/-0 (6 lines); hunks: -436,6 +436,12 @@ def parse_streaming_increment(; symbols: parse_streaming_increment, finish, supports_structural_tag
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/gemma4_detector.py
@@ -436,6 +436,12 @@ def parse_streaming_increment(
+    def finish(self, tools: List[Tool]) -> StreamingParseResult:
+        """Release text held while waiting for a possible opening marker."""
+        text = "" if self.is_inside_tool_call else self._buffer
+        self._buffer = ""
+        return StreamingParseResult(normal_text=text)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/gemma4_detector.py` modified +6/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/gemma4_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52648 - [Fix] function_call: Drop Gemma 4 tool calls cut off by max_tokens

- Link: https://github.com/sgl-project/sglang/pull/52648
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`; associated commits `e30a82e1b3c1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +41/-8, 76 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/function_call/gemma4_detector.py` modified +12/-8 (20 lines); hunks: -264,19 +264,23 @@ def _extract_tool_calls(text: str) -> tuple[str, list[tupl...; -291,7 +295,7 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: _extract_tool_calls, detect_and_parse, touching `_extract_tool_calls, detect_and_parse`.
- Code diff details:
  - `python/sglang/srt/function_call/gemma4_detector.py` modified +12/-8 (20 lines); hunks: -264,19 +264,23 @@ def _extract_tool_calls(text: str) -> tuple[str, list[tupl...; -291,7 +295,7 @@ def detect_and_parse(self, text: str, tools: List[Tool]) ->...; symbols: _extract_tool_calls, detect_and_parse
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/gemma4_detector.py
@@ -264,19 +264,23 @@ def _extract_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
-            if end == -1:
-                break
-            inner = text[start + len(TOOL_CALL_START) : end]
+            inner = text[
+                start + len(TOOL_CALL_START) : end if end != -1 else None
+            ].lstrip(" \n\t")
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/function_call/gemma4_detector.py` modified +12/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/function_call/gemma4_detector.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51884 - [Fix] gemma4: Scope FA4 image masks to sliding-window layers

- Link: https://github.com/sgl-project/sglang/pull/51884
- Status/date: merged / 2026-12-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_mm.py`; associated commits `bc7a52bfd957`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +266/-5, 321 patch lines available.

- `python/sglang/srt/models/gemma4_mm.py` modified +5/-2 (7 lines); hunks: -312,9 +312,9 @@ def prepare_attn_masks(; -368,6 +368,9 @@ def prepare_attn_masks(; symbols: prepare_attn_masks

```diff
diff -- python/sglang/srt/models/gemma4_mm.py
@@ -312,9 +312,9 @@ def prepare_attn_masks(
-        Triton and XPU scope image attention to sliding-window layers when
+        Triton, FA4, and XPU scope image attention to sliding-window layers when
-        DiffusionGemma does not). FA4 layer scoping is not handled here yet.
+        DiffusionGemma opts out with ``sliding_layers_only=False``).
@@ -368,6 +368,9 @@ def prepare_attn_masks(
+            prefill_backend.forward_metadata.image_mask_sliding_layers_only = (
```

### PR #56534 - [Fix] gemma4: Preserve tool strings with a missing opening delimiter

- Link: https://github.com/sgl-project/sglang/pull/56534
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`; associated commits `f556069cea1e`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +153/-54, 321 patch lines available.

- `python/sglang/srt/function_call/gemma4_detector.py` modified +74/-54 (128 lines); hunks: -1,6 +1,7; -17,13 +18,28; symbols: _skip_delimited_string, _parse_gemma4_value, _parse_gemma4_array, _parse_gemma4_args

```diff
diff -- python/sglang/srt/function_call/gemma4_detector.py
@@ -1,6 +1,7 @@
+import re
@@ -17,13 +18,28 @@
+_VALUE_BOUNDARY = re.compile(r":|" + re.escape(STRING_DELIM))
+def _skip_delimited_string(text: str, pos: int) -> int:
+    """Skip a quoted string or a lone closing delimiter after a bare value."""
+    previous = pos - 1
```

### PR #55186 - [Fix] [Intel] gemma4: Fix router RMSNorm scaling on CPU

- Link: https://github.com/sgl-project/sglang/pull/55186
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`; associated commits `704670cdc9e6`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +1/-0, 8 patch lines available.

- `python/sglang/srt/models/gemma4_causal.py` modified +1/-0 (1 lines); hunks: -243,6 +243,7 @@ def __init__(; symbols: __init__, fuse_scale

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -243,6 +243,7 @@ def __init__(
+        self.norm.with_scale = True
```

### PR #58734 - [Perf] dllm: Generalize CPU-GPU overlap scheduling to LowConfidence, JointThreshold, Gemma4Renoise and new dllm algorithms

- Link: https://github.com/sgl-project/sglang/pull/58734
- Status/date: merged / 2026-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/dllm/algorithm/gemma4_renoise.py`, `test/registered/unit/dllm/test_gemma4_renoise.py`; associated commits `51db2dd8a1ad`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +1952/-246, 2774 patch lines available.

- `python/sglang/srt/dllm/algorithm/gemma4_renoise.py` modified +146/-50 (196 lines); hunks: -14,13 +14,16; -71,9 +74,21 @@ def _sample_denoiser(probabilities: torch.Tensor, generator:...; symbols: _sample_denoiser, _RenoiseBlock, consume, Gemma4Renoise
- `test/registered/unit/dllm/test_gemma4_renoise.py` modified +79/-0 (79 lines); hunks: -1,10 +1,12; -105,6 +107,83 @@ def _initialize(self, algorithm, batch, vocab_size=4, hidde...; symbols: _initialize, test_overlap_preserves_renoise_state_across_reorder_and_early_exit, test_overlap_never_queues_past_first_step_stop, test_sampling_matches_multinomial_and_advances_request_rng

```diff
diff -- python/sglang/srt/dllm/algorithm/gemma4_renoise.py
@@ -14,13 +14,16 @@
+from sglang.srt.dllm.overlap import DllmBlock
+    from sglang.srt.managers.schedule_batch import ScheduleBatch
+    from sglang.srt.managers.utils import GenerationBatchResult
@@ -71,9 +74,21 @@ def _sample_denoiser(probabilities: torch.Tensor, generator: torch.Generator):
+class _RenoiseBlock(DllmBlock):
+    """A request owns its canvas until the final argmax IDs commit."""
diff -- test/registered/unit/dllm/test_gemma4_renoise.py
@@ -1,10 +1,12 @@
+from unittest.mock import patch
+from sglang.srt.dllm.overlap import needs_batch_result, run_overlap
@@ -105,6 +107,83 @@ def _initialize(self, algorithm, batch, vocab_size=4, hidden_size=3):
+    def test_overlap_preserves_renoise_state_across_reorder_and_early_exit(self):
+        # Row a runs once, row b joins it, then a finishes one step before b.
+        for confidence, steps in [(1.0, 2), (0.0, 4)]:
```

### PR #57523 - [Fix] function_call: Keep literal mentions in Gemma4 prose

- Link: https://github.com/sgl-project/sglang/pull/57523
- Status/date: merged / 2026-12-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/gemma4_detector.py`; associated commits `bf29d819e0bd`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +161/-5, 234 patch lines available.

- `python/sglang/srt/function_call/gemma4_detector.py` modified +72/-5 (77 lines); hunks: -270,6 +270,8 @@ def __init__(self):; -287,6 +289,15 @@ def _extract_tool_calls(text: str) -> tuple[str, list[tuple...; symbols: __init__, _extract_tool_calls, parse_streaming_increment

```diff
diff -- python/sglang/srt/function_call/gemma4_detector.py
@@ -270,6 +270,8 @@ def __init__(self):
+        # Before a call is parsed, a non-"call:" body makes the marker literal.
+        self.call_parsed_in_block: bool = False
@@ -287,6 +289,15 @@ def _extract_tool_calls(text: str) -> tuple[str, list[tuple[str, str]]]:
+            # Only "call:..." (or its unclosed prefix) opens a block;
+            # otherwise the marker is literal text.
+            is_tool_call = inner.startswith("call:") or (
```

### PR #52981 - [Perf] [NVIDIA] kv-cache: fuse the fp8 K/V cast into the pool store and write fp8 q from the RoPE kernel (Gemma-4)

- Link: https://github.com/sgl-project/sglang/pull/52981
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/gemma4_causal.py`; associated commits `a09c4cc8d7d1`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +841/-38, 1168 patch lines available.

- `python/sglang/srt/models/gemma4_causal.py` modified +11/-3 (14 lines); hunks: -70,6 +70,7; -574,16 +575,23 @@ def forward(; symbols: forward

```diff
diff -- python/sglang/srt/models/gemma4_causal.py
@@ -70,6 +70,7 @@
+from sglang.srt.model_executor.forward_context import get_attn_backend
@@ -574,16 +575,23 @@ def forward(
-        # Apply rotary embedding
+        # Apply rotary embedding. Layers whose attention kernel takes fp8 q get
+        # it straight from the RoPE kernel (no separate cast).
+        q_dtype = get_attn_backend().fp8_query_dtype(self.attn, forward_batch)
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
