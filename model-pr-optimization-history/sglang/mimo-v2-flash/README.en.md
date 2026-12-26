# SGLang MiMo V2 Flash Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx` | [#45612](https://github.com/sgl-project/sglang/pull/45612) |
| `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` | [#40622](https://github.com/sgl-project/sglang/pull/40622), [#55977](https://github.com/sgl-project/sglang/pull/55977) |
| `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` | [#40622](https://github.com/sgl-project/sglang/pull/40622), [#40969](https://github.com/sgl-project/sglang/pull/40969) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx` | [#40577](https://github.com/sgl-project/sglang/pull/40577) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_flash.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/mimo_v2_5_pro.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/mimo_v2_flash.mdx` | no retained PR matched this path |
| `docs/src/snippets/configs/XiaomiMiMo/mimo-v2-flash.jsx` | no retained PR matched this path |
| `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx` | [#40622](https://github.com/sgl-project/sglang/pull/40622), [#40969](https://github.com/sgl-project/sglang/pull/40969) |
| `docs/src/snippets/configs/XiaomiMiMo/mimo-v25.jsx` | no retained PR matched this path |
| `python/sglang/kernels/ops/attention/mimo_local_attention.py` | [#42101](https://github.com/sgl-project/sglang/pull/42101) |
| `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` | [#41668](https://github.com/sgl-project/sglang/pull/41668), [#41886](https://github.com/sgl-project/sglang/pull/41886), [#42172](https://github.com/sgl-project/sglang/pull/42172) |
| `python/sglang/srt/entrypoints/openai/transcription_adapters/mimo_v2_asr.py` | [#26278](https://github.com/sgl-project/sglang/pull/26278) |
| `python/sglang/srt/function_call/mimo_detector.py` | [#15207](https://github.com/sgl-project/sglang/pull/15207) |
| `python/sglang/srt/models/mimo.py` | [#6059](https://github.com/sgl-project/sglang/pull/6059) |
| `python/sglang/srt/models/mimo_audio.py` | [#23811](https://github.com/sgl-project/sglang/pull/23811), [#26278](https://github.com/sgl-project/sglang/pull/26278), [#31343](https://github.com/sgl-project/sglang/pull/31343), [#42101](https://github.com/sgl-project/sglang/pull/42101) |
| `python/sglang/srt/models/mimo_mtp.py` | [#6059](https://github.com/sgl-project/sglang/pull/6059), [#7370](https://github.com/sgl-project/sglang/pull/7370) |
| `python/sglang/srt/models/mimo_v2.py` | [#23808](https://github.com/sgl-project/sglang/pull/23808), [#23811](https://github.com/sgl-project/sglang/pull/23811), [#24931](https://github.com/sgl-project/sglang/pull/24931), [#25455](https://github.com/sgl-project/sglang/pull/25455), [#26278](https://github.com/sgl-project/sglang/pull/26278), [#29493](https://github.com/sgl-project/sglang/pull/29493), [#31343](https://github.com/sgl-project/sglang/pull/31343), [#37565](https://github.com/sgl-project/sglang/pull/37565), [#40448](https://github.com/sgl-project/sglang/pull/40448), [#40888](https://github.com/sgl-project/sglang/pull/40888), [#40890](https://github.com/sgl-project/sglang/pull/40890), [#41108](https://github.com/sgl-project/sglang/pull/41108), ... (16 total) |
| `python/sglang/srt/models/mimo_v2_asr.py` | [#26278](https://github.com/sgl-project/sglang/pull/26278), [#31343](https://github.com/sgl-project/sglang/pull/31343) |
| `python/sglang/srt/models/mimo_v2_nextn.py` | [#23808](https://github.com/sgl-project/sglang/pull/23808), [#23811](https://github.com/sgl-project/sglang/pull/23811), [#58621](https://github.com/sgl-project/sglang/pull/58621) |
| `python/sglang/srt/models/mimo_vl.py` | [#23811](https://github.com/sgl-project/sglang/pull/23811), [#29994](https://github.com/sgl-project/sglang/pull/29994), [#31343](https://github.com/sgl-project/sglang/pull/31343), [#40888](https://github.com/sgl-project/sglang/pull/40888) |
| `python/sglang/srt/multimodal/processors/mimo_audio.py` | [#26278](https://github.com/sgl-project/sglang/pull/26278), [#41667](https://github.com/sgl-project/sglang/pull/41667) |
| `python/sglang/srt/multimodal/processors/mimo_v2.py` | [#23811](https://github.com/sgl-project/sglang/pull/23811), [#24931](https://github.com/sgl-project/sglang/pull/24931), [#25588](https://github.com/sgl-project/sglang/pull/25588), [#26278](https://github.com/sgl-project/sglang/pull/26278), [#40888](https://github.com/sgl-project/sglang/pull/40888), [#41667](https://github.com/sgl-project/sglang/pull/41667) |
| `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` | [#26278](https://github.com/sgl-project/sglang/pull/26278), [#54224](https://github.com/sgl-project/sglang/pull/54224) |
| `test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py` | [#37565](https://github.com/sgl-project/sglang/pull/37565) |
| `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py` | [#29131](https://github.com/sgl-project/sglang/pull/29131) |
| `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py` | [#28223](https://github.com/sgl-project/sglang/pull/28223) |
| `test/registered/e2e/models/test_mimo_v2.py` | no retained PR matched this path |
| `test/registered/e2e/models/test_mimo_v2_flash.py` | no retained PR matched this path |
| `test/registered/npu/llm_models/test_npu_mimo_7b_rl.py` | no retained PR matched this path |
| `test/registered/npu/vlm_models/test_npu_mimo_vl_7b_rl.py` | no retained PR matched this path |
| `test/registered/radix_cache/unified_radix_tree/test_unified_radix_cache_kl_mimo.py` | no retained PR matched this path |
| `test/registered/unit/models/test_mimo_fused_qkv_loader_layout.py` | [#58621](https://github.com/sgl-project/sglang/pull/58621) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 34
- Extra PRs preserved from existing docs: 23
- Total PRs in this document: 57
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2025-05-22 | [#6059](https://github.com/sgl-project/sglang/pull/6059) | merged | Support XiaomiMiMo inference with mtp | `python/sglang/srt/models/mimo_mtp.py`, `python/sglang/srt/models/mimo.py` |
| 2025-06-20 | [#7370](https://github.com/sgl-project/sglang/pull/7370) | merged | Clean unused import for mimo mtp model | `python/sglang/srt/models/mimo_mtp.py` |
| 2025-12-19 | [#15207](https://github.com/sgl-project/sglang/pull/15207) | merged | [Feature] Xiaomi `MiMo-V2-Flash` day0 support | `python/sglang/srt/function_call/mimo_detector.py` |
| 2025-12-20 | [#15464](https://github.com/sgl-project/sglang/pull/15464) | merged | Optimize MiMo-V2-Flash by flashinfer fused allreduce | `python/sglang/srt/models/mimo_v2_flash.py` |
| 2025-12-25 | [#15488](https://github.com/sgl-project/sglang/pull/15488) | merged | [MiMoV2Flash] fix: respect --swa-full-tokens-ratio arg | `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py` |
| 2026-02-01 | [#18051](https://github.com/sgl-project/sglang/pull/18051) | merged | [Fix] Remove no use code in MiMo-V2-Flash | `python/sglang/srt/models/mimo_v2_flash.py` |
| 2026-02-02 | [#17634](https://github.com/sgl-project/sglang/pull/17634) | merged | [MiMoV2Flash] [feat]: support two batch overlap | `python/sglang/srt/models/mimo_v2_flash.py`, `python/sglang/srt/batch_overlap/operations_strategy.py` |
| 2026-04-01 | [#21414](https://github.com/sgl-project/sglang/pull/21414) | merged | fix(MiMo-V2-Flash): add mimo reasoning parser | `python/sglang/srt/entrypoints/openai/serving_chat.py`, `python/sglang/srt/parser/reasoning_parser.py` |
| 2026-04-27 | [#23851](https://github.com/sgl-project/sglang/pull/23851) | merged | [Docs] add cookbook for MiMo-V2.5 family | `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/intro.mdx` |
| 2026-04-28 | [#23808](https://github.com/sgl-project/sglang/pull/23808) | merged | [Feature] Xiaomi MiMo-V2.5-Pro day0 support | `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_nextn.py` |
| 2026-04-28 | [#23945](https://github.com/sgl-project/sglang/pull/23945) | merged | docs: enable MiMo V2.5 MTP cookbook path | `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` |
| 2026-04-29 | [#23936](https://github.com/sgl-project/sglang/pull/23936) | merged | mimo v2.5 pro sglang-jax cookbook | `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` |
| 2026-04-30 | [#23811](https://github.com/sgl-project/sglang/pull/23811) | merged | [Feature] Xiaomi MiMo-V2.5 day0 support | `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_vl.py` |
| 2026-04-30 | [#24118](https://github.com/sgl-project/sglang/pull/24118) | merged | fix: rename mimo spec threshold attr to num_accepted_drafts_thres | `test/registered/8-gpu-models/test_mimo_models.py` |
| 2026-05-11 | [#24983](https://github.com/sgl-project/sglang/pull/24983) | merged | Update MiMo V2.5 cookbook image to nightly | `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` |
| 2026-05-18 | [#24931](https://github.com/sgl-project/sglang/pull/24931) | merged | feat(mimo-v2): add EPD disaggregation support | `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_v2.py` |
| 2026-05-19 | [#25588](https://github.com/sgl-project/sglang/pull/25588) | merged | perf(mimo-v2-epd): enable GPU image preprocess and parallel video decode | `python/sglang/srt/multimodal/processors/mimo_v2.py` |
| 2026-05-20 | [#25359](https://github.com/sgl-project/sglang/pull/25359) | merged | [Docs] MiMo-V2.5 cookbook: B200 benchmarks + multi-layer EAGLE acceptance profile + long-context reference | `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` |
| 2026-05-22 | [#24751](https://github.com/sgl-project/sglang/pull/24751) | merged | fix(mm): make multimodal data loading non-blocking to prevent health check stalls | `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/processors/internvl.py`, `python/sglang/srt/multimodal/processors/minicpm.py` |
| 2026-05-26 | [#25964](https://github.com/sgl-project/sglang/pull/25964) | merged | [EPD] Cross-request batching for image/audio encoder | `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/disaggregation/encode_server.py`, `python/sglang/srt/environ.py` |
| 2026-05-28 | [#26610](https://github.com/sgl-project/sglang/pull/26610) | merged | test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit) | `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` |
| 2026-05-29 | [#26673](https://github.com/sgl-project/sglang/pull/26673) | merged | [refactor] remove unused op_mlp | `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py` |
| 2026-06-08 | [#27512](https://github.com/sgl-project/sglang/pull/27512) | merged | [Spec] Clamp multimodal pad sentinels in spec-v2 draft prefill embedding | `python/sglang/srt/models/mimo_v2_nextn.py`, `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py` |
| 2026-06-10 | [#25455](https://github.com/sgl-project/sglang/pull/25455) | merged | [NPU] MiMo-V2-Flash Adaptation | `python/sglang/srt/models/mimo_v2.py` |
| 2026-06-10 | [#27668](https://github.com/sgl-project/sglang/pull/27668) | merged | Fix MiMo-V2.5-Pro DP-attention dp size in cookbook deployment snippet | `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` |
| 2026-06-11 | [#26278](https://github.com/sgl-project/sglang/pull/26278) | merged | Support MiMo v2 ASR | `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/multimodal/processors/mimo_audio.py`, `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` |
| 2026-06-11 | [#27964](https://github.com/sgl-project/sglang/pull/27964) | merged | [Spec] Retire Spec V1 | `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py` |
| 2026-06-13 | [#27378](https://github.com/sgl-project/sglang/pull/27378) | merged | feat: Support HiCache for MiMo-V2 models (1/N) | `test/registered/models_e2e/test_mimo_v2.py`, `test/registered/models_e2e/test_mimo_v2_flash.py`, `python/sglang/srt/mem_cache/memory_pool_host.py` |
| 2026-06-15 | [#28223](https://github.com/sgl-project/sglang/pull/28223) | merged | [NPU] Add MiMo-V2-Flash manual testcases | `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py` |
| 2026-06-25 | [#29253](https://github.com/sgl-project/sglang/pull/29253) | merged | Add MiMo V2.5 Blackwell vision FA4 recipe | `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` |
| 2026-06-29 | [#29493](https://github.com/sgl-project/sglang/pull/29493) | merged | [NPU][Bugfix] Add scoring_func for mimo_v2 | `python/sglang/srt/models/mimo_v2.py` |
| 2026-07-03 | [#29932](https://github.com/sgl-project/sglang/pull/29932) | merged | add mimo-v2-flash model tutorial | `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx`, `docs_new/docs.json` |
| 2026-07-04 | [#29994](https://github.com/sgl-project/sglang/pull/29994) | merged | fix(mimo-vl): pass padded_context_dim to Qwen2_5_VisionPatchMerger | `python/sglang/srt/models/mimo_vl.py` |
| 2026-07-15 | [#31343](https://github.com/sgl-project/sglang/pull/31343) | merged | Fix MiMo-V2 on Blackwell: FA3 fallback and TP-aware audio weight loading | `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_v2_asr.py`, `python/sglang/srt/models/mimo_v2.py` |
| 2026-07-19 | [#29972](https://github.com/sgl-project/sglang/pull/29972) | merged | Support MiMo V2.5 with zigzag context parallelism | `python/sglang/srt/layers/cp/zigzag.py`, `python/sglang/srt/layers/cp/padding.py`, `python/sglang/srt/layers/utils/cp_utils.py` |
| 2026-07-21 | [#29131](https://github.com/sgl-project/sglang/pull/29131) | merged | [NPU] Adapt MiMo-V2.5-W8A8 | `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`, `python/sglang/srt/layers/quantization/modelslim/modelslim.py` |
| 2026-09-12 | [#37565](https://github.com/sgl-project/sglang/pull/37565) | merged | [NPU] Support DFlash speculative decoding for MiMo-V2.5-Pro (mxfp4) | `python/sglang/srt/models/mimo_v2.py`, `test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py` |
| 2026-09-20 | [#40448](https://github.com/sgl-project/sglang/pull/40448) | merged | [Feature] Xiaomi MiMo-V2.6/MiMo-V2.6-Pro day0 support | `python/sglang/srt/models/mimo_v2.py` |
| 2026-09-21 | [#40577](https://github.com/sgl-project/sglang/pull/40577) | merged | [Docs][NPU] Add MiMo-V2.5-Pro FP4 DFlash best practice on Ascend NPU | `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx` |
| 2026-09-21 | [#40622](https://github.com/sgl-project/sglang/pull/40622) | merged | Add MiMo-V2.6 cookbook | `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` |
| 2026-09-23 | [#40969](https://github.com/sgl-project/sglang/pull/40969) | merged | [Doc] Add H200 recipes to MiMo-V2.6 cookbook | `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` |
| 2026-09-30 | [#41667](https://github.com/sgl-project/sglang/pull/41667) | merged | [Fix] Keep MiMo-V2 processor available without TorchCodec | `python/sglang/srt/multimodal/processors/mimo_audio.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py` |
| 2026-10-01 | [#41668](https://github.com/sgl-project/sglang/pull/41668) | merged | [Fix] Select the MXFP4 MoE runner for MiMo-V2 packed experts on SM100 | `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` |
| 2026-10-01 | [#41886](https://github.com/sgl-project/sglang/pull/41886) | merged | [Perf] Use FA4 by default for MiMo on SM100 | `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` |
| 2026-10-02 | [#42172](https://github.com/sgl-project/sglang/pull/42172) | merged | [Fix] Select the Marlin MoE runner for MiMo-V2 packed MXFP4 experts on SM90 | `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` |
| 2026-10-05 | [#42101](https://github.com/sgl-project/sglang/pull/42101) | merged | [Perf] Optimize MiMo local audio attention on Hopper | `python/sglang/srt/models/mimo_audio.py`, `python/sglang/kernels/ops/attention/mimo_local_attention.py` |
| 2026-10-06 | [#40888](https://github.com/sgl-project/sglang/pull/40888) | merged | fix(mimo-vl): keep multimodal features when capturing aux hidden states, and correct vision preprocessing | `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_vl.py` |
| 2026-10-14 | [#43639](https://github.com/sgl-project/sglang/pull/43639) | merged | [Perf] Enable native MXFP4 routing and CuTeDSL fusion for MiMo | `python/sglang/srt/models/mimo_v2.py` |
| 2026-10-15 | [#43106](https://github.com/sgl-project/sglang/pull/43106) | merged | Fuse MiMo verification RoPE and KV cache writes | `python/sglang/srt/models/mimo_v2.py` |
| 2026-10-31 | [#40890](https://github.com/sgl-project/sglang/pull/40890) | merged | [Perf] [NPU] mimo: fold attention_value_scale into o_proj weights | `python/sglang/srt/models/mimo_v2.py` |
| 2026-11-05 | [#41108](https://github.com/sgl-project/sglang/pull/41108) | merged | [Perf] mimo-v2: Optimize router GEMM with the HPC-Ops bf16xfp32 kernel | `python/sglang/srt/models/mimo_v2.py` |
| 2026-12-03 | [#54224](https://github.com/sgl-project/sglang/pull/54224) | merged | [Fix] multimodal: Preserve token IDs in MiMo-ASR audio prompts | `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` |
| 2026-12-07 | [#45612](https://github.com/sgl-project/sglang/pull/45612) | merged | [Doc] [NPU] cookbook: add A3 deployment scenarios to MiMo-V2-Flash | `docs/src/snippets/autoregressive/mimo-v2-flash-deployment.jsx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx` |
| 2026-12-07 | [#55977](https://github.com/sgl-project/sglang/pull/55977) | merged | [Doc] [NPU] docs: pdate npu cookbook about qwen3.5 and mimo v2.5 pro | `docs/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` |
| 2026-12-21 | [#58621](https://github.com/sgl-project/sglang/pull/58621) | merged | [Fix] mimo: Load the MTP head's block-quantized fused QKV under attention DP | `python/sglang/srt/models/mimo_v2_nextn.py`, `python/sglang/srt/models/mimo_v2.py`, `test/registered/unit/models/test_mimo_fused_qkv_loader_layout.py` |
| 2026-12-21 | [#59893](https://github.com/sgl-project/sglang/pull/59893) | merged | [Fix] moe: Keep TBO routing rows aligned on padded idle ranks in Qwen3-MoE and MiMo-V2 | `python/sglang/srt/models/mimo_v2.py` |

## Per-PR Diff Audit Cards

### PR #6059 - Support XiaomiMiMo inference with mtp

- Link: https://github.com/sgl-project/sglang/pull/6059
- Status/date: merged / 2025-05-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo.py`, `python/sglang/srt/models/mimo_mtp.py`; associated commits `a6ae3af15e84`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +344/-6, 388 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support XiaomiMiMo inference with mtp"; model line: MiMo V2 Flash; category: model support/runtime entry; main diff: `python/sglang/srt/models/mimo_mtp.py`, `python/sglang/srt/models/mimo.py`; technical summary: Covers "Support XiaomiMiMo inference with mtp"; the main implementation surface is `python/sglang/srt/models/mimo_mtp.py`, `python/sglang/srt/models/mimo.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_mtp.py` added +220/-0 (220 lines); hunks: -0,0 +1,220; symbols: MiMoMultiTokenPredictorLayer, __init__, forward, MiMoMTP, touching `MiMoMultiTokenPredictorLayer, __init__, forward`; `python/sglang/srt/models/mimo.py` renamed +0/-0 (0 lines).
- Code diff details:
  - `python/sglang/srt/models/mimo_mtp.py` added +220/-0 (220 lines); hunks: -0,0 +1,220; symbols: MiMoMultiTokenPredictorLayer, __init__, forward, MiMoMTP
  - `python/sglang/srt/models/mimo.py` renamed +0/-0 (0 lines)
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_mtp.py
@@ -0,0 +1,220 @@
+# Adapted from https://github.com/vllm-project/vllm/pull/17433/files  and deepseek_nextn.py
+from functools import partial
+from typing import Any, Dict, Iterable, Optional, Tuple
+import torch
+from torch import nn
+from transformers import PretrainedConfig
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_mtp.py` added +220/-0; `python/sglang/srt/models/mimo.py` renamed +0/-0
- Risk and verification: The diff ships test coverage in `test/srt/models/test_mtp_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #7370 - Clean unused import for mimo mtp model

- Link: https://github.com/sgl-project/sglang/pull/7370
- Status/date: merged / 2025-06-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_mtp.py`; associated commits `dea8aa7ab8e8`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +2/-18, 36 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Clean unused import for mimo mtp model"; model line: MiMo V2 Flash; category: model implementation change; main diff: `python/sglang/srt/models/mimo_mtp.py`; technical summary: Covers "Clean unused import for mimo mtp model"; the main implementation surface is `python/sglang/srt/models/mimo_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_mtp.py` modified +2/-18 (20 lines); hunks: -7,33 +7,17; symbols: MiMoMultiTokenPredictorLayer, touching `MiMoMultiTokenPredictorLayer`.
- Code diff details:
  - `python/sglang/srt/models/mimo_mtp.py` modified +2/-18 (20 lines); hunks: -7,33 +7,17; symbols: MiMoMultiTokenPredictorLayer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_mtp.py
@@ -7,33 +7,17 @@
-from sglang.srt.distributed import (
-    get_tensor_model_parallel_rank,
-    get_tensor_model_parallel_world_size,
-    split_tensor_along_last_dim,
-    tensor_model_parallel_all_gather,
-)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_mtp.py` modified +2/-18
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15207 - [Feature] Xiaomi `MiMo-V2-Flash` day0 support

- Link: https://github.com/sgl-project/sglang/pull/15207
- Status/date: merged / 2025-12-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/function_call/mimo_detector.py`; associated commits `160a06cab23f`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 38 files, +5396/-169, 6509 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Feature] Xiaomi `MiMo-V2-Flash` day0 support"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `python/sglang/srt/function_call/mimo_detector.py`; technical summary: Covers "[Feature] Xiaomi `MiMo-V2-Flash` day0 support"; the main implementation surface is `python/sglang/srt/function_call/mimo_detector.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/function_call/mimo_detector.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: _get_param_type, _convert_param_value, MiMoDetector, __init__, touching `_get_param_type, _convert_param_value, MiMoDetector`.
- Code diff details:
  - `python/sglang/srt/function_call/mimo_detector.py` added +281/-0 (281 lines); hunks: -0,0 +1,281; symbols: _get_param_type, _convert_param_value, MiMoDetector, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/function_call/mimo_detector.py
@@ -0,0 +1,281 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
```

- Reviewed files:
  - runtime: `python/sglang/srt/function_call/mimo_detector.py` added +281/-0
- Risk and verification: The diff ships test coverage in `test/registered/function_call/test_function_call_parser.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #15464 - Optimize MiMo-V2-Flash by flashinfer fused allreduce

- Link: https://github.com/sgl-project/sglang/pull/15464
- Status/date: merged / 2025-12-20
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +66/-10, 175 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Optimize MiMo-V2-Flash by flashinfer fused allreduce"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `python/sglang/srt/models/mimo_v2_flash.py`; technical summary: Covers "Optimize MiMo-V2-Flash by flashinfer fused allreduce"; the main implementation surface is `python/sglang/srt/models/mimo_v2_flash.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_v2_flash.py` modified +66/-10 (76 lines); hunks: -13,7 +13,7; -45,7 +45,11; symbols: __init__, forward, forward_normal, touching `__init__, forward, forward_normal`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2_flash.py` modified +66/-10 (76 lines); hunks: -13,7 +13,7; -45,7 +45,11; symbols: __init__, forward, forward_normal
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2_flash.py
@@ -13,7 +13,7 @@
-from typing import Any, Dict, Iterable, Optional, Tuple, Union
+from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
@@ -45,7 +45,11 @@
-from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend
+from sglang.srt.layers.moe import (
+    get_moe_a2a_backend,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_v2_flash.py` modified +66/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2_flash.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #15488 - [MiMoV2Flash] fix: respect --swa-full-tokens-ratio arg

- Link: https://github.com/sgl-project/sglang/pull/15488
- Status/date: merged / 2025-12-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +16/-16, 76 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[MiMoV2Flash] fix: respect --swa-full-tokens-ratio arg"; model line: MiMo V2 Flash; category: bug fix; main diff: `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py`; technical summary: Covers "[MiMoV2Flash] fix: respect --swa-full-tokens-ratio arg"; the main implementation surface is `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/model_executor/model_runner.py` modified +10/-12 (22 lines); hunks: -334,7 +334,6 @@ def __init__(; -1582,10 +1581,9 @@ def profile_max_num_token(self, total_gpu_memory: int):; symbols: __init__, profile_max_num_token, handle_max_mamba_cache, set_num_token_hybrid, touching `__init__, profile_max_num_token, handle_max_mamba_cache`; `python/sglang/srt/server_args.py` modified +6/-4 (10 lines); hunks: -1203,11 +1203,11 @@ def _handle_model_specific_adjustments(self):; -2263,6 +2263,8 @@ def _handle_cache_compatibility(self):; symbols: _handle_model_specific_adjustments, _handle_cache_compatibility, _handle_deterministic_inference, touching `_handle_model_specific_adjustments, _handle_cache_compatibility, _handle_deterministic_inference`.
- Code diff details:
  - `python/sglang/srt/model_executor/model_runner.py` modified +10/-12 (22 lines); hunks: -334,7 +334,6 @@ def __init__(; -1582,10 +1581,9 @@ def profile_max_num_token(self, total_gpu_memory: int):; symbols: __init__, profile_max_num_token, handle_max_mamba_cache, set_num_token_hybrid
  - `python/sglang/srt/server_args.py` modified +6/-4 (10 lines); hunks: -1203,11 +1203,11 @@ def _handle_model_specific_adjustments(self):; -2263,6 +2263,8 @@ def _handle_cache_compatibility(self):; symbols: _handle_model_specific_adjustments, _handle_cache_compatibility, _handle_deterministic_inference
- Key code excerpts:

```diff
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -334,7 +334,6 @@ def __init__(
-        self.kv_cache_memory = 0
@@ -1582,10 +1581,9 @@ def profile_max_num_token(self, total_gpu_memory: int):
-        self.kv_cache_memory = int(rest_memory * (1 << 30))
-        max_num_token = int(self.kv_cache_memory // cell_size)
-        return max_num_token
+        return int(rest_memory * (1 << 30)) // cell_size
diff -- python/sglang/srt/server_args.py
@@ -1203,11 +1203,11 @@ def _handle_model_specific_adjustments(self):
-            self.swa_full_tokens_ratio = 1.0
-            logger.warning(
-                "Reset swa_full_tokens_ratio to 1.0 for MiMoV2FlashForCausalLM model"
-            )
+                self.swa_full_tokens_ratio = 1.0
+                logger.warning(
```

- Reviewed files:
  - runtime: `python/sglang/srt/model_executor/model_runner.py` modified +10/-12; `python/sglang/srt/server_args.py` modified +6/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/server_args.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18051 - [Fix] Remove no use code in MiMo-V2-Flash

- Link: https://github.com/sgl-project/sglang/pull/18051
- Status/date: merged / 2026-02-01
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +3/-20, 60 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Fix] Remove no use code in MiMo-V2-Flash"; model line: MiMo V2 Flash; category: bug fix; main diff: `python/sglang/srt/models/mimo_v2_flash.py`; technical summary: Covers "[Fix] Remove no use code in MiMo-V2-Flash"; the main implementation surface is `python/sglang/srt/models/mimo_v2_flash.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_v2_flash.py` modified +3/-20 (23 lines); hunks: -13,7 +13,7; -557,16 +557,10 @@ def forward(; symbols: forward, get_input_embedding, get_input_embeddings, set_eagle3_layers_to_capture, touching `forward, get_input_embedding, get_input_embeddings`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2_flash.py` modified +3/-20 (23 lines); hunks: -13,7 +13,7; -557,16 +557,10 @@ def forward(; symbols: forward, get_input_embedding, get_input_embeddings, set_eagle3_layers_to_capture
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2_flash.py
@@ -13,7 +13,7 @@
-from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
+from typing import Any, Dict, Iterable, Optional, Tuple, Union
@@ -557,16 +557,10 @@ def forward(
-        captured_last_layer_outputs: Optional[List[torch.Tensor]] = None,
-        hidden_states, residual = (
-            self.layer_communicator.prepare_attn_and_capture_last_layer_outputs(
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_v2_flash.py` modified +3/-20
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2_flash.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17634 - [MiMoV2Flash] [feat]: support two batch overlap

- Link: https://github.com/sgl-project/sglang/pull/17634
- Status/date: merged / 2026-02-02
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +292/-8, 366 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[MiMoV2Flash] [feat]: support two batch overlap"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `python/sglang/srt/models/mimo_v2_flash.py`, `python/sglang/srt/batch_overlap/operations_strategy.py`; technical summary: Covers "[MiMoV2Flash] [feat]: support two batch overlap"; the main implementation surface is `python/sglang/srt/models/mimo_v2_flash.py`, `python/sglang/srt/batch_overlap/operations_strategy.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_v2_flash.py` modified +208/-8 (216 lines); hunks: -19,18 +19,21; -66,7 +69,12; symbols: forward_deepep, op_gate, op_select_experts, op_dispatch_a, touching `forward_deepep, op_gate, op_select_experts`; `python/sglang/srt/batch_overlap/operations_strategy.py` modified +84/-0 (84 lines); hunks: -51,6 +51,15 @@ def init_new_tbo(; -209,3 +218,78 @@ def _compute_moe_qwen3_decode(layer):; symbols: init_new_tbo, _compute_moe_qwen3_decode, _compute_moe_mimov2_layer_operations_strategy_tbo, _compute_moe_mimov2_prefill, touching `init_new_tbo, _compute_moe_qwen3_decode, _compute_moe_mimov2_layer_operations_strategy_tbo`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2_flash.py` modified +208/-8 (216 lines); hunks: -19,18 +19,21; -66,7 +69,12; symbols: forward_deepep, op_gate, op_select_experts, op_dispatch_a
  - `python/sglang/srt/batch_overlap/operations_strategy.py` modified +84/-0 (84 lines); hunks: -51,6 +51,15 @@ def init_new_tbo(; -209,3 +218,78 @@ def _compute_moe_qwen3_decode(layer):; symbols: init_new_tbo, _compute_moe_qwen3_decode, _compute_moe_mimov2_layer_operations_strategy_tbo, _compute_moe_mimov2_prefill
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2_flash.py
@@ -19,18 +19,21 @@
+from sglang.srt.batch_overlap.two_batch_overlap import model_forward_maybe_tbo
+from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
+    ScatterMode,
@@ -66,7 +69,12 @@
-from sglang.srt.utils import LazyValue, add_prefix, make_layers
+from sglang.srt.utils import (
diff -- python/sglang/srt/batch_overlap/operations_strategy.py
@@ -51,6 +51,15 @@ def init_new_tbo(
+        elif layer_name == "MiMoV2DecoderLayer":
+            return OperationsStrategy.concat(
+                [
+                    _compute_moe_mimov2_layer_operations_strategy_tbo(
+                        layer, forward_mode
+                    )
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_v2_flash.py` modified +208/-8; `python/sglang/srt/batch_overlap/operations_strategy.py` modified +84/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/batch_overlap/operations_strategy.py`, `python/sglang/srt/models/mimo_v2_flash.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21414 - fix(MiMo-V2-Flash): add mimo reasoning parser

- Link: https://github.com/sgl-project/sglang/pull/21414
- Status/date: merged / 2026-04-01
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +7/-0, 21 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(MiMo-V2-Flash): add mimo reasoning parser"; model line: MiMo V2 Flash; category: bug fix; main diff: `python/sglang/srt/entrypoints/openai/serving_chat.py`, `python/sglang/srt/parser/reasoning_parser.py`; technical summary: Covers "fix(MiMo-V2-Flash): add mimo reasoning parser"; the main implementation surface is `python/sglang/srt/entrypoints/openai/serving_chat.py`, `python/sglang/srt/parser/reasoning_parser.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +6/-0 (6 lines); hunks: -1268,6 +1268,12 @@ def _get_reasoning_from_request(self, request: ChatComple...; symbols: _get_reasoning_from_request, touching `_get_reasoning_from_request`; `python/sglang/srt/parser/reasoning_parser.py` modified +1/-0 (1 lines); hunks: -495,6 +495,7 @@ class ReasoningParser:; symbols: ReasoningParser, touching `ReasoningParser`.
- Code diff details:
  - `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +6/-0 (6 lines); hunks: -1268,6 +1268,12 @@ def _get_reasoning_from_request(self, request: ChatComple...; symbols: _get_reasoning_from_request
  - `python/sglang/srt/parser/reasoning_parser.py` modified +1/-0 (1 lines); hunks: -495,6 +495,7 @@ class ReasoningParser:; symbols: ReasoningParser
- Key code excerpts:

```diff
diff -- python/sglang/srt/entrypoints/openai/serving_chat.py
@@ -1268,6 +1268,12 @@ def _get_reasoning_from_request(self, request: ChatCompletionRequest) -> bool:
+        if self.reasoning_parser in ["mimo"]:
+            # Models that require explicit enable thinking (enable_thinking=True)
+            return (
+                request.chat_template_kwargs is not None
+                and request.chat_template_kwargs.get("enable_thinking") is True
+            )
diff -- python/sglang/srt/parser/reasoning_parser.py
@@ -495,6 +495,7 @@ class ReasoningParser:
+        "mimo": Qwen3Detector,
```

- Reviewed files:
  - runtime: `python/sglang/srt/entrypoints/openai/serving_chat.py` modified +6/-0; `python/sglang/srt/parser/reasoning_parser.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/entrypoints/openai/serving_chat.py`, `python/sglang/srt/parser/reasoning_parser.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23851 - [Docs] add cookbook for MiMo-V2.5 family

- Link: https://github.com/sgl-project/sglang/pull/23851
- Status/date: merged / 2026-04-27
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +1025/-1, 1042 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Docs] add cookbook for MiMo-V2.5 family"; model line: MiMo V2 Flash; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/intro.mdx`; technical summary: Covers "[Docs] add cookbook for MiMo-V2.5 family"; the main implementation surface is `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/intro.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` added +626/-0 (626 lines); hunks: -0,0 +1,626; `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` added +397/-0 (397 lines); hunks: -0,0 +1,397; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -106,7 +106,7 @@ metatags:; `docs_new/docs.json` modified +1/-0 (1 lines); hunks: -1061,6 +1061,7.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` added +626/-0 (626 lines); hunks: -0,0 +1,626
  - `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` added +397/-0 (397 lines); hunks: -0,0 +1,397
  - `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1 (2 lines); hunks: -106,7 +106,7 @@ metatags:
  - `docs_new/docs.json` modified +1/-0 (1 lines); hunks: -1061,6 +1061,7
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx
@@ -0,0 +1,626 @@
+---
+title: MiMo-V2.5
+metatags:
+    description: "Deploy XiaomiMiMo MiMo-V2.5-Pro (1.02T MoE, text) and MiMo-V2.5 (310B MoE, multimodal) with SGLang — EAGLE speculative decoding, hybrid attention, and 1M-token c
+tag: NEW
+---
diff -- docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx
@@ -0,0 +1,397 @@
+export const MiMoV25Deployment = () => {
+  // MiMo-V2.5 family deployment matrix:
+  //   Variant × Hardware → slug, tp, multinode, blackwell
+  //
+  //   V2.5-Pro (1.02T / 42B active) — text-only:
+  //     H200  → tp=16, 2 nodes,     FP8 (Hopper: fa3 + DeepEP)
diff -- docs_new/cookbook/autoregressive/intro.mdx
@@ -106,7 +106,7 @@ metatags:
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` added +626/-0; `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` added +397/-0; `docs_new/cookbook/autoregressive/intro.mdx` modified +1/-1; `docs_new/docs.json` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/cookbook/autoregressive/intro.mdx`, `docs_new/docs.json`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #23808 - [Feature] Xiaomi MiMo-V2.5-Pro day0 support

- Link: https://github.com/sgl-project/sglang/pull/23808
- Status/date: merged / 2026-04-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_nextn.py`; associated commits `1a55646dcdf0`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +80/-23, 280 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Feature] Xiaomi MiMo-V2.5-Pro day0 support"; model line: MiMo V2 Flash; category: model support/runtime entry; main diff: `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_nextn.py`; technical summary: Covers "[Feature] Xiaomi MiMo-V2.5-Pro day0 support"; the main implementation surface is `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_nextn.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_v2.py` renamed +27/-8 (35 lines); hunks: -76,7 +76,7; -178,7 +178,7 @@ class MiMoV2MoE(nn.Module):; symbols: MiMoV2MoE, __init__, forward, MiMoV2DecoderLayer, touching `MiMoV2MoE, __init__, forward`; `python/sglang/srt/models/mimo_v2_nextn.py` renamed +21/-6 (27 lines); hunks: -28,6 +28,7; -39,23 +40,23; symbols: MiMoV2MTPLayer, __init__, forward, MiMoV2MTP, touching `MiMoV2MTPLayer, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` renamed +27/-8 (35 lines); hunks: -76,7 +76,7; -178,7 +178,7 @@ class MiMoV2MoE(nn.Module):; symbols: MiMoV2MoE, __init__, forward, MiMoV2DecoderLayer
  - `python/sglang/srt/models/mimo_v2_nextn.py` renamed +21/-6 (27 lines); hunks: -28,6 +28,7; -39,23 +40,23; symbols: MiMoV2MTPLayer, __init__, forward, MiMoV2MTP
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -76,7 +76,7 @@
-MiMoV2FlashConfig = None
+MiMoV2Config = None
@@ -178,7 +178,7 @@ class MiMoV2MoE(nn.Module):
-        config: MiMoV2FlashConfig,
+        config: MiMoV2Config,
@@ -562,7 +562,7 @@ def forward(
diff -- python/sglang/srt/models/mimo_v2_nextn.py
@@ -28,6 +28,7 @@
+    get_attention_tp_size,
@@ -39,23 +40,23 @@
-from sglang.srt.models.mimo_v2_flash import (
+from sglang.srt.models.mimo_v2 import (
-    MiMoV2FlashForCausalLM,
+    MiMoV2ForCausalLM,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_v2.py` renamed +27/-8; `python/sglang/srt/models/mimo_v2_nextn.py` renamed +21/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_nextn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23945 - docs: enable MiMo V2.5 MTP cookbook path

- Link: https://github.com/sgl-project/sglang/pull/23945
- Status/date: merged / 2026-04-28
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +90/-88, 308 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs: enable MiMo V2.5 MTP cookbook path"; model line: MiMo V2 Flash; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; technical summary: Covers "docs: enable MiMo V2.5 MTP cookbook path"; the main implementation surface is `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +84/-80 (164 lines); hunks: -43,7 +43,7 @@ tag: NEW; -84,9 +84,10 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressi...; `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +6/-8 (14 lines); hunks: -15,7 +15,7 @@ export const MiMoV25Deployment = () => {; -44,7 +44,7 @@ export const MiMoV25Deployment = () => {.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +84/-80 (164 lines); hunks: -43,7 +43,7 @@ tag: NEW; -84,9 +84,10 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressi...
  - `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +6/-8 (14 lines); hunks: -15,7 +15,7 @@ export const MiMoV25Deployment = () => {; -44,7 +44,7 @@ export const MiMoV25Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx
@@ -43,7 +43,7 @@ tag: NEW
-- **Multi-Token Prediction (MTP)**: 3-layer MTP module accelerates decoding (329M params on V2.5; V2.5-Pro supports EAGLE speculative decoding on top of MTP).
+- **Multi-Token Prediction (MTP)**: 3-layer MTP module accelerates decoding. Both variants support EAGLE speculative decoding with MTP weights.
@@ -84,9 +84,10 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressive/mimo-v25-deploym
-- The checkpoint has a TP=4-interleaved fused `qkv_proj`; attention-TP per DP group **must** be 4. So DP-attention is always required (`--dp = TP / 4`), and total GPUs must be a m
+- The checkpoint has a TP=4-interleaved fused `qkv_proj`; attention-TP per DP group **must** be 4. Use `--dp = TP / 4`; for TP > 4 this also requires DP-attention. Total GPUs must
+- EAGLE MTP uses the checkpoint's MTP weights. For H100/H200, enable `SGLANG_ENABLE_SPEC_V2=1`, `--speculative-algorithm EAGLE`, and `--enable-multi-layer-eagle`.
diff -- docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx
@@ -15,7 +15,7 @@ export const MiMoV25Deployment = () => {
-  //     EAGLE MTP — Pro only. Adds --speculative-* flags + SGLANG_ENABLE_SPEC_V2=1.
+  //     EAGLE MTP — adds --speculative-* flags + SGLANG_ENABLE_SPEC_V2=1.
@@ -44,7 +44,7 @@ export const MiMoV25Deployment = () => {
-        { id: "enabled",  label: "Enabled",  default: true,  subtitle: "Pro only" },
+        { id: "enabled",  label: "Enabled",  default: true,  subtitle: "EAGLE" },
@@ -68,8 +68,8 @@ export const MiMoV25Deployment = () => {
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +84/-80; `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +6/-8
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #23936 - mimo v2.5 pro sglang-jax cookbook

- Link: https://github.com/sgl-project/sglang/pull/23936
- Status/date: merged / 2026-04-29
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +114/-16, 188 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "mimo v2.5 pro sglang-jax cookbook"; model line: MiMo V2 Flash; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`; technical summary: Covers "mimo v2.5 pro sglang-jax cookbook"; the main implementation surface is `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +78/-16 (94 lines); hunks: -34,10 +34,12 @@ export const MiMoV25Deployment = () => {; -93,15 +95,19 @@ export const MiMoV25Deployment = () => {; `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +36/-0 (36 lines); hunks: -65,6 +65,8 @@ Refer to the [official SGLang installation guide](../../../doc...; -95,6 +97,40 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressi....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +78/-16 (94 lines); hunks: -34,10 +34,12 @@ export const MiMoV25Deployment = () => {; -93,15 +95,19 @@ export const MiMoV25Deployment = () => {
  - `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +36/-0 (36 lines); hunks: -65,6 +65,8 @@ Refer to the [official SGLang installation guide](../../../doc...; -95,6 +97,40 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressi...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx
@@ -34,10 +34,12 @@ export const MiMoV25Deployment = () => {
-        { id: "h200",  label: "H200",  default: true  },
-        { id: "h100",  label: "H100",  default: false },
-        { id: "b200",  label: "B200",  default: false },
-        { id: "gb300", label: "GB300", default: false },
+        { id: "h200",     label: "H200",     default: true  },
+        { id: "h100",     label: "H100",     default: false },
diff -- docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx
@@ -65,6 +65,8 @@ Refer to the [official SGLang installation guide](../../../docs/get-started/inst
+**TPU (sgl-jax):** MiMo-V2.5-Pro can also be served on TPU via the JAX-based [sgl-jax](https://github.com/sgl-project/sglang-jax) runtime. The container image and `pip install` st
@@ -95,6 +97,40 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressive/mimo-v25-deploym
+### 3.3 TPU Deployment (MiMo-V2.5-Pro, sgl-jax)
+MiMo-V2.5-Pro can also be served on TPU via [sgl-jax](https://github.com/sgl-project/sglang-jax). The runtime is a separate JAX-based stack (`sgl_jax.launch_server`); pick **TPU v
+| TPU Type | Topology | Chips/Node | Nodes | Total Chips | JAX Devices/Chip | Total JAX Devices (= `--tp-size`) |
+| --- | --- | --- | --- | --- | --- | --- |
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +78/-16; `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +36/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #23811 - [Feature] Xiaomi MiMo-V2.5 day0 support

- Link: https://github.com/sgl-project/sglang/pull/23811
- Status/date: merged / 2026-04-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_nextn.py`, `python/sglang/srt/models/mimo_vl.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`; associated commits `651af06a0b5e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 16 files, +4369/-87, 4885 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Feature] Xiaomi MiMo-V2.5 day0 support"; model line: MiMo V2 Flash; category: model support/runtime entry; main diff: `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_vl.py`; technical summary: Covers "[Feature] Xiaomi MiMo-V2.5 day0 support"; the main implementation surface is `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/mimo_v2.py` added +2039/-0 (2039 lines); hunks: -0,0 +1,2039; symbols: ImageInput, __post_init__, VideoInput, AudioInput, touching `ImageInput, __post_init__, VideoInput`; `python/sglang/srt/models/mimo_audio.py` added +1350/-0 (1350 lines); hunks: -0,0 +1,1350; symbols: flash_attn_varlen_func, _compute_default_rope_parameters, _dynamic_rope_update, longrope_frequency_update, touching `flash_attn_varlen_func, _compute_default_rope_parameters, _dynamic_rope_update`; `python/sglang/srt/models/mimo_vl.py` added +507/-0 (507 lines); hunks: -0,0 +1,507; symbols: MiMoVLVisionConfig, __init__, MiMoVisionPatchEmbed, sync_proj_weight_linear_format, touching `MiMoVLVisionConfig, __init__, MiMoVisionPatchEmbed`; `python/sglang/srt/models/mimo_v2.py` modified +222/-13 (235 lines); hunks: -13,13 +13,14; -63,11 +64,18; symbols: load_mimo_v2_qkv_proj_weight, MiMoV2MLP, __init__, routed_experts_weights_of_layer, touching `load_mimo_v2_qkv_proj_weight, MiMoV2MLP, __init__`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/mimo_v2.py` added +2039/-0 (2039 lines); hunks: -0,0 +1,2039; symbols: ImageInput, __post_init__, VideoInput, AudioInput
  - `python/sglang/srt/models/mimo_audio.py` added +1350/-0 (1350 lines); hunks: -0,0 +1,1350; symbols: flash_attn_varlen_func, _compute_default_rope_parameters, _dynamic_rope_update, longrope_frequency_update
  - `python/sglang/srt/models/mimo_vl.py` added +507/-0 (507 lines); hunks: -0,0 +1,507; symbols: MiMoVLVisionConfig, __init__, MiMoVisionPatchEmbed, sync_proj_weight_linear_format
  - `python/sglang/srt/models/mimo_v2.py` modified +222/-13 (235 lines); hunks: -13,13 +13,14; -63,11 +64,18; symbols: load_mimo_v2_qkv_proj_weight, MiMoV2MLP, __init__, routed_experts_weights_of_layer
  - `python/sglang/srt/models/mimo_v2_nextn.py` modified +12/-7 (19 lines); hunks: -19,6 +19,7; -28,7 +29,6; symbols: load_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/mimo_v2.py
@@ -0,0 +1,2039 @@
+"""MiMoV2 multimodal processor -- protocol, utilities, and processor."""
+import asyncio
+import base64
+import copy
+import io
+import json
diff -- python/sglang/srt/models/mimo_audio.py
@@ -0,0 +1,1350 @@
+"""MiMo audio: tokenizer, encoding utilities, and audio encoder."""
+# Audio tokenizer adapted from https://github.com/XiaomiMiMo/MiMo-Audio-Tokenizer.git
+import logging
+import math
+import os
+import typing as tp
diff -- python/sglang/srt/models/mimo_vl.py
@@ -0,0 +1,507 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/mimo_v2.py` added +2039/-0; `python/sglang/srt/models/mimo_audio.py` added +1350/-0; `python/sglang/srt/models/mimo_vl.py` added +507/-0; `python/sglang/srt/models/mimo_v2.py` modified +222/-13; `python/sglang/srt/models/mimo_v2_nextn.py` modified +12/-7
- Risk and verification: The diff ships test coverage in `python/sglang/test/server_fixtures/mmmu_fixture.py`, `test/registered/8-gpu-models/test_mimo_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #24118 - fix: rename mimo spec threshold attr to num_accepted_drafts_thres

- Link: https://github.com/sgl-project/sglang/pull/24118
- Status/date: merged / 2026-04-30
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix: rename mimo spec threshold attr to num_accepted_drafts_thres"; model line: MiMo V2 Flash; category: bug fix; main diff: `test/registered/8-gpu-models/test_mimo_models.py`; technical summary: Covers "fix: rename mimo spec threshold attr to num_accepted_drafts_thres"; the main implementation surface is `test/registered/8-gpu-models/test_mimo_models.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/8-gpu-models/test_mimo_models.py` modified +1/-1 (2 lines); hunks: -45,7 +45,7 @@ class TestMiMoV2Flash(GSM8KMixin, SpecDecodingMixin, DefaultSe...; symbols: TestMiMoV2Flash, touching `TestMiMoV2Flash`.
- Code diff details:
  - `test/registered/8-gpu-models/test_mimo_models.py` modified +1/-1 (2 lines); hunks: -45,7 +45,7 @@ class TestMiMoV2Flash(GSM8KMixin, SpecDecodingMixin, DefaultSe...; symbols: TestMiMoV2Flash
- Key code excerpts:

```diff
diff -- test/registered/8-gpu-models/test_mimo_models.py
@@ -45,7 +45,7 @@ class TestMiMoV2Flash(GSM8KMixin, SpecDecodingMixin, DefaultServerBase):
-    accept_length_thres = 3.2
+    num_accepted_drafts_thres = 3.2
```

- Reviewed files:
  - tests: `test/registered/8-gpu-models/test_mimo_models.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_mimo_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #24983 - Update MiMo V2.5 cookbook image to nightly

- Link: https://github.com/sgl-project/sglang/pull/24983
- Status/date: merged / 2026-05-11
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +4/-4, 15 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Update MiMo V2.5 cookbook image to nightly"; model line: MiMo V2 Flash; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`; technical summary: Covers "Update MiMo V2.5 cookbook image to nightly"; the main implementation surface is `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +4/-4 (8 lines); hunks: -58,10 +58,10 @@ Refer to the [official SGLang installation guide](../../../d....
- Code diff details:
  - `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +4/-4 (8 lines); hunks: -58,10 +58,10 @@ Refer to the [official SGLang installation guide](../../../d...
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx
@@ -58,10 +58,10 @@ Refer to the [official SGLang installation guide](../../../docs/get-started/inst
-| **MiMo-V2.5 (310B)** | H100 / H200 (Hopper, CUDA 12.9) | `lmsysorg/sglang:dev-mimo-v2.5` |
-| **MiMo-V2.5 (310B)** | B200 / GB300 (Blackwell, CUDA 13.0) | `lmsysorg/sglang:dev-cu13-mimo-v2.5` |
-| **MiMo-V2.5-Pro (1.02T)** | H100 / H200 (Hopper, CUDA 12.9) | `lmsysorg/sglang:dev-mimo-v2.5-pro` |
-| **MiMo-V2.5-Pro (1.02T)** | B200 / GB300 (Blackwell, CUDA 13.0) | `lmsysorg/sglang:dev-cu13-mimo-v2.5-pro` |
+| **MiMo-V2.5 (310B)** | H100 / H200 (Hopper, CUDA 12.9) | `lmsysorg/sglang:nightly-dev-20260511-044bb88a` |
+| **MiMo-V2.5 (310B)** | B200 / GB300 (Blackwell, CUDA 13.0) | `lmsysorg/sglang:nightly-dev-cu13-20260511-044bb88a` |
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +4/-4
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #24931 - feat(mimo-v2): add EPD disaggregation support

- Link: https://github.com/sgl-project/sglang/pull/24931
- Status/date: merged / 2026-05-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`; associated commits `784fe7e99b80`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 7 files, +961/-289, 1710 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "feat(mimo-v2): add EPD disaggregation support"; model line: MiMo V2 Flash; category: model support/runtime entry; main diff: `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_v2.py`; technical summary: Covers "feat(mimo-v2): add EPD disaggregation support"; the main implementation surface is `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_v2.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +559/-110 (669 lines); hunks: -268,6 +268,49 @@ def __post_init__(self):; -445,6 +488,207 @@ def __init__(; symbols: __post_init__, _decode_frames_and_timestamps, _ffprobe_has_audio, MiMoProcessor, touching `__post_init__, _decode_frames_and_timestamps, _ffprobe_has_audio`; `python/sglang/srt/models/mimo_v2.py` modified +148/-28 (176 lines); hunks: -68,7 +68,11; -1007,6 +1011,11 @@ class MiMoV2ForCausalLM(nn.Module):; symbols: MiMoV2ForCausalLM, __init__, routed_experts_weights_of_layer, touching `MiMoV2ForCausalLM, __init__, routed_experts_weights_of_layer`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +559/-110 (669 lines); hunks: -268,6 +268,49 @@ def __post_init__(self):; -445,6 +488,207 @@ def __init__(; symbols: __post_init__, _decode_frames_and_timestamps, _ffprobe_has_audio, MiMoProcessor
  - `python/sglang/srt/models/mimo_v2.py` modified +148/-28 (176 lines); hunks: -68,7 +68,11; -1007,6 +1011,11 @@ class MiMoV2ForCausalLM(nn.Module):; symbols: MiMoV2ForCausalLM, __init__, routed_experts_weights_of_layer
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/mimo_v2.py
@@ -268,6 +268,49 @@ def __post_init__(self):
+def _decode_frames_and_timestamps(vdw, ele):
+    # Shared E/D frame-sampling recipe: smart_nframes + linspace + permute.
+    total_frames, video_fps = len(vdw), vdw.avg_fps
+    nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
+    idx = list(np.unique(np.linspace(0, total_frames - 1, num=nframes, dtype=np.int64)))
+    video_tensor = vdw.get_frames_as_tensor(idx).permute(0, 3, 1, 2).float()
diff -- python/sglang/srt/models/mimo_v2.py
@@ -68,7 +68,11 @@
-from sglang.srt.managers.schedule_batch import MultimodalDataItem, MultimodalInputs
+from sglang.srt.managers.schedule_batch import (
+    Modality,
+    MultimodalDataItem,
+    MultimodalInputs,
+)
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +559/-110; `python/sglang/srt/models/mimo_v2.py` modified +148/-28
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/disaggregation/encode_receiver.py`, `python/sglang/srt/disaggregation/encode_server.py`, `python/sglang/srt/managers/mm_utils.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25588 - perf(mimo-v2-epd): enable GPU image preprocess and parallel video decode

- Link: https://github.com/sgl-project/sglang/pull/25588
- Status/date: merged / 2026-05-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/mimo_v2.py`; associated commits `f0763859edbb`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +75/-8, 188 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "perf(mimo-v2-epd): enable GPU image preprocess and parallel video decode"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `python/sglang/srt/multimodal/processors/mimo_v2.py`; technical summary: Covers "perf(mimo-v2-epd): enable GPU image preprocess and parallel video decode"; the main implementation surface is `python/sglang/srt/multimodal/processors/mimo_v2.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +26/-2 (28 lines); hunks: -359,11 +359,13 @@ def __init__(; -546,6 +548,20 @@ def _as_dict(obj):; symbols: __init__, _as_dict, _load_video_for_encoder, preprocess_for_encoder, touching `__init__, _as_dict, _load_video_for_encoder`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +26/-2 (28 lines); hunks: -359,11 +359,13 @@ def __init__(; -546,6 +548,20 @@ def _as_dict(obj):; symbols: __init__, _as_dict, _load_video_for_encoder, preprocess_for_encoder
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/mimo_v2.py
@@ -359,11 +359,13 @@ def __init__(
+        video_decode_num_threads=0,
+        self.video_decode_num_threads = video_decode_num_threads
@@ -546,6 +548,20 @@ def _as_dict(obj):
+        image_cfg = (mm_config or {}).get("image", {})
+        if "device" in image_cfg:
+            kwargs["device"] = image_cfg["device"]
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +26/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/utils/video_decoder.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25359 - [Docs] MiMo-V2.5 cookbook: B200 benchmarks + multi-layer EAGLE acceptance profile + long-context reference

- Link: https://github.com/sgl-project/sglang/pull/25359
- Status/date: merged / 2026-05-20
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +194/-12, 272 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Docs] MiMo-V2.5 cookbook: B200 benchmarks + multi-layer EAGLE acceptance profile + long-context reference"; model line: MiMo V2 Flash; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; technical summary: Covers "[Docs] MiMo-V2.5 cookbook: B200 benchmarks + multi-layer EAGLE acceptance profile + long-context reference"; the main implementation surface is `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +191/-9 (200 lines); hunks: -83,13 +83,13 @@ import { MiMoV25Deployment } from '/src/snippets/autoregress...; -385,9 +385,11 @@ python3 -m sglang.test.run_eval \; symbols: number, touching `number`; `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +3/-3 (6 lines); hunks: -328,15 +328,15 @@ export const MiMoV25Deployment = () => {; -348,7 +348,7 @@ export const MiMoV25Deployment = () => {.
- Code diff details:
  - `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +191/-9 (200 lines); hunks: -83,13 +83,13 @@ import { MiMoV25Deployment } from '/src/snippets/autoregress...; -385,9 +385,11 @@ python3 -m sglang.test.run_eval \; symbols: number
  - `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +3/-3 (6 lines); hunks: -328,15 +328,15 @@ export const MiMoV25Deployment = () => {; -348,7 +348,7 @@ export const MiMoV25Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx
@@ -83,13 +83,13 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressive/mimo-v25-deploym
-- EAGLE speculative decoding (3 steps, topk=1) typically yields a 2–3× decode speedup. Requires `SGLANG_ENABLE_SPEC_V2=1`; on Hopper also pass `--enable-multi-layer-eagle`.
+- EAGLE speculative decoding (3 steps, topk=1) typically yields a 2–3× decode speedup. Requires `SGLANG_ENABLE_SPEC_V2=1` and `--enable-multi-layer-eagle` (both Hopper and Blackwe
-- EAGLE MTP uses the checkpoint's MTP weights. For H100/H200, enable `SGLANG_ENABLE_SPEC_V2=1`, `--speculative-algorithm EAGLE`, and `--enable-multi-layer-eagle`.
+- EAGLE MTP uses the checkpoint's MTP weights. Enable with `SGLANG_ENABLE_SPEC_V2=1`, `--speculative-algorithm EAGLE`, and `--enable-multi-layer-eagle` (both Hopper and Blackwell)
@@ -385,9 +385,11 @@ python3 -m sglang.test.run_eval \
-  - MiMo-V2.5-Pro (FP8)
diff -- docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx
@@ -328,15 +328,15 @@ export const MiMoV25Deployment = () => {
-        flags.push(`  --model-loader-extra-config '{"enable_multithread_load": "true","num_threads": 64}'`);
+        flags.push(`  --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 64}'`);
-        flags.push(`  --model-loader-extra-config '{"enable_multithread_load": "true","num_threads": 64}'`);
+        flags.push(`  --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 64}'`);
@@ -348,7 +348,7 @@ export const MiMoV25Deployment = () => {
-      if (!blackwell) flags.push("  --enable-multi-layer-eagle");
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +191/-9; `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +3/-3
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #24751 - fix(mm): make multimodal data loading non-blocking to prevent health check stalls

- Link: https://github.com/sgl-project/sglang/pull/24751
- Status/date: merged / 2026-05-22
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 35 files, +45/-44, 401 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(mm): make multimodal data loading non-blocking to prevent health check stalls"; model line: MiMo V2 Flash; category: bug fix; main diff: `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/processors/internvl.py`, `python/sglang/srt/multimodal/processors/minicpm.py`; technical summary: Covers "fix(mm): make multimodal data loading non-blocking to prevent health check stalls"; the main implementation surface is `python/sglang/srt/multimodal/processors/base_processor.py`, `python/sglang/srt/multimodal/processors/internvl.py`, `python/sglang/srt/multimodal/processors/minicpm.py`. File-level evidence, code excerpts, and validation risks are preserved below.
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

### PR #25964 - [EPD] Cross-request batching for image/audio encoder

- Link: https://github.com/sgl-project/sglang/pull/25964
- Status/date: merged / 2026-05-26
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +505/-66, 746 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[EPD] Cross-request batching for image/audio encoder"; model line: MiMo V2 Flash; category: model implementation change; main diff: `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/disaggregation/encode_server.py`, `python/sglang/srt/environ.py`; technical summary: Covers "[EPD] Cross-request batching for image/audio encoder"; the main implementation surface is `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/disaggregation/encode_server.py`, `python/sglang/srt/environ.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +2/-3 (5 lines); hunks: -28,6 +28,7; -1815,9 +1816,7 @@ def __init__(self, hf_config, server_args, _processor, *ar...; symbols: __init__, touching `__init__`; `python/sglang/srt/disaggregation/encode_server.py` modified +500/-63 (563 lines); hunks: -1,12 +1,14; -78,9 +80,12; symbols: MMError, __init__, _infer_embedding_dims, _resolve_audio_sr, touching `MMError, __init__, _infer_embedding_dims`; `python/sglang/srt/environ.py` modified +3/-0 (3 lines); hunks: -708,6 +708,9 @@ class Envs:; symbols: Envs, touching `Envs`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +2/-3 (5 lines); hunks: -28,6 +28,7; -1815,9 +1816,7 @@ def __init__(self, hf_config, server_args, _processor, *ar...; symbols: __init__
  - `python/sglang/srt/disaggregation/encode_server.py` modified +500/-63 (563 lines); hunks: -1,12 +1,14; -78,9 +80,12; symbols: MMError, __init__, _infer_embedding_dims, _resolve_audio_sr
  - `python/sglang/srt/environ.py` modified +3/-0 (3 lines); hunks: -708,6 +708,9 @@ class Envs:; symbols: Envs
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/mimo_v2.py
@@ -28,6 +28,7 @@
+from sglang.srt.environ import envs
@@ -1815,9 +1816,7 @@ def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
-        self.use_image_processor_gpu = (
-            int(os.getenv("SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU", "0")) == 1
-        )
+        self.use_image_processor_gpu = envs.SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU.get()
diff -- python/sglang/srt/disaggregation/encode_server.py
@@ -1,12 +1,14 @@
+import contextlib
+from collections import defaultdict
@@ -78,9 +80,12 @@
-use_image_processor_gpu = (
-    int(os.getenv("SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU", "0")) == 1
-)
diff -- python/sglang/srt/environ.py
@@ -708,6 +708,9 @@ class Envs:
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +2/-3; `python/sglang/srt/disaggregation/encode_server.py` modified +500/-63; `python/sglang/srt/environ.py` modified +3/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/disaggregation/encode_server.py`, `python/sglang/srt/environ.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26610 - test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)

- Link: https://github.com/sgl-project/sglang/pull/26610
- Status/date: merged / 2026-05-28
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 26 files, +611/-816, 1566 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py`; technical summary: Covers "test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)"; the main implementation surface is `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` removed +0/-212 (212 lines); hunks: -1,212 +0,0; symbols: TestDeepseekV32FP4DPSpecV2, setUpClass, tearDownClass, test_a_gsm8k, touching `TestDeepseekV32FP4DPSpecV2, setUpClass, tearDownClass`; `python/sglang/test/kits/unified_radix_cache_kit.py` renamed +1/-133 (134 lines); hunks: -1,25 +1,12; -28,18 +15,8 @@ def _random_suffixes(n, length, seed):; symbols: _random_suffixes, UnifiedRadixTreeTestMixin, test_multiturn_decode_cache_hit_branching, TestUnifiedFullRadixCache, touching `_random_suffixes, UnifiedRadixTreeTestMixin, test_multiturn_decode_cache_hit_branching`; `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` renamed +33/-78 (111 lines); hunks: -1,28 +1,20; -31,75 +23,38 @@ class TestStep3p5FlashChainMTP(CustomTestCase):; symbols: TestStep3p5FlashChainMTP, setUpClass, tearDownClass, touching `TestStep3p5FlashChainMTP, setUpClass, tearDownClass`; `test/registered/8-gpu-models/test_deepseek_v3_mtp.py` removed +0/-110 (110 lines); hunks: -1,110 +0,0; symbols: TestDeepseekV3MTP, setUpClass, tearDownClass, test_a_gsm8k, touching `TestDeepseekV3MTP, setUpClass, tearDownClass`.
- Code diff details:
  - `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` removed +0/-212 (212 lines); hunks: -1,212 +0,0; symbols: TestDeepseekV32FP4DPSpecV2, setUpClass, tearDownClass, test_a_gsm8k
  - `python/sglang/test/kits/unified_radix_cache_kit.py` renamed +1/-133 (134 lines); hunks: -1,25 +1,12; -28,18 +15,8 @@ def _random_suffixes(n, length, seed):; symbols: _random_suffixes, UnifiedRadixTreeTestMixin, test_multiturn_decode_cache_hit_branching, TestUnifiedFullRadixCache
  - `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` renamed +33/-78 (111 lines); hunks: -1,28 +1,20; -31,75 +23,38 @@ class TestStep3p5FlashChainMTP(CustomTestCase):; symbols: TestStep3p5FlashChainMTP, setUpClass, tearDownClass
  - `test/registered/8-gpu-models/test_deepseek_v3_mtp.py` removed +0/-110 (110 lines); hunks: -1,110 +0,0; symbols: TestDeepseekV3MTP, setUpClass, tearDownClass, test_a_gsm8k
  - `test/registered/4-gpu-models/test_qwen35_models.py` removed +0/-105 (105 lines); hunks: -1,105 +0,0; symbols: TestQwen35FP4MTPV2, setUpClass, tearDownClass, test_gsm8k
- Key code excerpts:

```diff
diff -- test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py
@@ -1,212 +0,0 @@
-import unittest
-from types import SimpleNamespace
-import requests
-from sglang.srt.utils import kill_process_tree
-from sglang.test.ci.ci_register import register_cuda_ci
-from sglang.test.run_eval import run_eval
diff -- python/sglang/test/kits/unified_radix_cache_kit.py
@@ -1,25 +1,12 @@
-import unittest
-from sglang.srt.utils import kill_process_tree
-from sglang.test.ci.ci_register import register_cuda_ci
-    get_input_ids,
-    make_mamba_decode_assert,
-    make_mamba_prefill_assert,
diff -- test/registered/models_e2e/test_step3p5_flash_chain_mtp.py
@@ -1,28 +1,20 @@
```

- Reviewed files:
  - tests: `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py` removed +0/-212; `python/sglang/test/kits/unified_radix_cache_kit.py` renamed +1/-133; `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` renamed +33/-78; `test/registered/8-gpu-models/test_deepseek_v3_mtp.py` removed +0/-110; `test/registered/4-gpu-models/test_qwen35_models.py` removed +0/-105; `test/registered/quant/test_deepseek_v3_fp4_4gpu.py` removed +0/-80
- Risk and verification: The diff ships test coverage in `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/manual/core/test_dsv4_hicache_swa_translation_cache.py`, `test/registered/4-gpu-models/test_qwen35_models.py`, `test/registered/8-gpu-models/test_deepseek_v3_mtp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26673 - [refactor] remove unused op_mlp

- Link: https://github.com/sgl-project/sglang/pull/26673
- Status/date: merged / 2026-05-29
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +0/-53, 95 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[refactor] remove unused op_mlp"; model line: MiMo V2 Flash; category: model implementation change; main diff: `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py`; technical summary: Covers "[refactor] remove unused op_mlp"; the main implementation surface is `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/deepseek_v2.py` modified +0/-13 (13 lines); hunks: -2114,19 +2114,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer, touching `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`; `python/sglang/srt/models/glm4_moe.py` modified +0/-13 (13 lines); hunks: -1017,19 +1017,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer, touching `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`; `python/sglang/srt/models/glm4_moe_lite.py` modified +0/-13 (13 lines); hunks: -737,19 +737,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer, touching `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`; `python/sglang/srt/models/minimax_m2.py` modified +0/-6 (6 lines); hunks: -1069,12 +1069,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer, touching `op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer`.
- Code diff details:
  - `python/sglang/srt/models/deepseek_v2.py` modified +0/-13 (13 lines); hunks: -2114,19 +2114,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/glm4_moe.py` modified +0/-13 (13 lines); hunks: -1017,19 +1017,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/glm4_moe_lite.py` modified +0/-13 (13 lines); hunks: -737,19 +737,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/minimax_m2.py` modified +0/-6 (6 lines); hunks: -1069,12 +1069,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
  - `python/sglang/srt/models/mimo_v2.py` modified +0/-4 (4 lines); hunks: -808,10 +808,6 @@ def op_comm_prepare_mlp(self, state):; symbols: op_comm_prepare_mlp, op_mlp, op_comm_postprocess_layer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -2114,19 +2114,6 @@ def op_comm_prepare_mlp(self, state):
-    def op_mlp(self, state):
-        hidden_states = state.pop("hidden_states_mlp_input")
-        if not (
-            enable_moe_dense_fully_dp()
-            and (not self.is_layer_sparse)
-            and hidden_states.shape[0] == 0
diff -- python/sglang/srt/models/glm4_moe.py
@@ -1017,19 +1017,6 @@ def op_comm_prepare_mlp(self, state):
-    def op_mlp(self, state):
-        hidden_states = state.pop("hidden_states_mlp_input")
-        if not (
-            enable_moe_dense_fully_dp()
-            and (not self.is_layer_sparse)
-            and hidden_states.shape[0] == 0
diff -- python/sglang/srt/models/glm4_moe_lite.py
@@ -737,19 +737,6 @@ def op_comm_prepare_mlp(self, state):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/deepseek_v2.py` modified +0/-13; `python/sglang/srt/models/glm4_moe.py` modified +0/-13; `python/sglang/srt/models/glm4_moe_lite.py` modified +0/-13; `python/sglang/srt/models/minimax_m2.py` modified +0/-6; `python/sglang/srt/models/mimo_v2.py` modified +0/-4; `python/sglang/srt/models/qwen3_moe.py` modified +0/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/glm4_moe.py`, `python/sglang/srt/models/glm4_moe_lite.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27512 - [Spec] Clamp multimodal pad sentinels in spec-v2 draft prefill embedding

- Link: https://github.com/sgl-project/sglang/pull/27512
- Status/date: merged / 2026-06-08
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +16/-1, 31 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Spec] Clamp multimodal pad sentinels in spec-v2 draft prefill embedding"; model line: MiMo V2 Flash; category: model implementation change; main diff: `python/sglang/srt/models/mimo_v2_nextn.py`, `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py`; technical summary: Covers "[Spec] Clamp multimodal pad sentinels in spec-v2 draft prefill embedding"; the main implementation surface is `python/sglang/srt/models/mimo_v2_nextn.py`, `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_v2_nextn.py` modified +6/-1 (7 lines); hunks: -201,7 +201,12 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py` modified +10/-0 (10 lines); hunks: -383,6 +383,16 @@ def _draft_extend_for_prefill(; symbols: _draft_extend_for_prefill, touching `_draft_extend_for_prefill`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2_nextn.py` modified +6/-1 (7 lines); hunks: -201,7 +201,12 @@ def forward(; symbols: forward
  - `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py` modified +10/-0 (10 lines); hunks: -383,6 +383,16 @@ def _draft_extend_for_prefill(; symbols: _draft_extend_for_prefill
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2_nextn.py
@@ -201,7 +201,12 @@ def forward(
-            hidden_states = self.embed_tokens(input_ids)
+            # Multimodal pad sentinels (MM_PAD_SHIFT_VALUE + hash) sit out of vocab;
+            # clamp to avoid an OOB gather. The draft gets visual semantics from target
+            # hidden_states, so the embedding at these positions is unused anyway.
+            hidden_states = self.embed_tokens(
+                input_ids.clamp(min=0, max=self.vocab_size - 1)
diff -- python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py
@@ -383,6 +383,16 @@ def _draft_extend_for_prefill(
+        # The draft embed clamps unconditionally (to tolerate multimodal pad
+        # sentinels), so probe next_token_ids here first -- otherwise a corrupted id
+        # would be clamped away instead of surfacing.
+        maybe_detect_oob(
+            next_token_ids,
+            0,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_v2_nextn.py` modified +6/-1; `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py` modified +10/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2_nextn.py`, `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #25455 - [NPU] MiMo-V2-Flash Adaptation

- Link: https://github.com/sgl-project/sglang/pull/25455
- Status/date: merged / 2026-06-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `2947781ce6b3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +419/-67, 740 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] MiMo-V2-Flash Adaptation"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `python/sglang/srt/models/mimo_v2.py`; technical summary: Covers "[NPU] MiMo-V2-Flash Adaptation"; the main implementation surface is `python/sglang/srt/models/mimo_v2.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_v2.py` modified +8/-2 (10 lines); hunks: -282,7 +282,11 @@ def __init__(; -299,7 +303,9 @@ def __init__(; symbols: __init__, get_moe_weights, touching `__init__, get_moe_weights`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +8/-2 (10 lines); hunks: -282,7 +282,11 @@ def __init__(; -299,7 +303,9 @@ def __init__(; symbols: __init__, get_moe_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -282,7 +282,11 @@ def __init__(
-        if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mooncake():
+        if (
+            get_moe_a2a_backend().is_deepep()
+            or get_moe_a2a_backend().is_mooncake()
+            or get_moe_a2a_backend().is_ascend_fuseep()
+        ):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +8/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py`, `python/sglang/srt/hardware_backend/npu/graph_runner/multi_layer_eagle_draft_extend_npu_graph_runner.py`, `python/sglang/srt/hardware_backend/npu/graph_runner/npu_graph_runner.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27668 - Fix MiMo-V2.5-Pro DP-attention dp size in cookbook deployment snippet

- Link: https://github.com/sgl-project/sglang/pull/27668
- Status/date: merged / 2026-06-10
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +23/-12, 60 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix MiMo-V2.5-Pro DP-attention dp size in cookbook deployment snippet"; model line: MiMo V2 Flash; category: bug fix; main diff: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; technical summary: Covers "Fix MiMo-V2.5-Pro DP-attention dp size in cookbook deployment snippet"; the main implementation surface is `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +23/-12 (35 lines); hunks: -93,13 +93,17 @@ export const MiMoV25Deployment = () => {; -132,13 +136,18 @@ export const MiMoV25Deployment = () => {.
- Code diff details:
  - `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +23/-12 (35 lines); hunks: -93,13 +93,17 @@ export const MiMoV25Deployment = () => {; -132,13 +136,18 @@ export const MiMoV25Deployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx
@@ -93,13 +93,17 @@ export const MiMoV25Deployment = () => {
-  // V2.5 (base) checkpoint has TP=4-interleaved fused qkv_proj, so attention
-  // TP per DP group MUST be 4. Effective TP/DP = 4. With tp=8 → dp=2; tp=4 → dp=1.
+  // The attention qkv_proj is TP-interleaved, so attention-TP per DP group is
+  // fixed: V2.5 (base) is TP=4-interleaved, V2.5-Pro is TP=8-interleaved. When
+  // tp exceeds that factor, DP-attention is required with `dp = tp / factor`
+  // (Pro: tp/8, base: tp/4); when tp equals the factor there is a single
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +23/-12
- Risk and verification: This is mostly docs/examples in `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #26278 - Support MiMo v2 ASR

- Link: https://github.com/sgl-project/sglang/pull/26278
- Status/date: merged / 2026-06-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/entrypoints/openai/transcription_adapters/mimo_v2_asr.py`, `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_asr.py`, `python/sglang/srt/multimodal/processors/mimo_audio.py` and 7 files; associated commits `ec0eb6cce8a1`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +991/-434, 1757 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support MiMo v2 ASR"; model line: MiMo V2 Flash; category: model support/runtime entry; main diff: `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/multimodal/processors/mimo_audio.py`, `python/sglang/srt/multimodal/processors/mimo_v2_asr.py`; technical summary: Covers "Support MiMo v2 ASR"; the main implementation surface is `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/multimodal/processors/mimo_audio.py`, `python/sglang/srt/multimodal/processors/mimo_v2_asr.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +51/-276 (327 lines); hunks: -3,21 +3,16; -39,20 +34,14; symbols: ImageInput, __post_init__, AudioInput, VideoAudioInput, touching `ImageInput, __post_init__, AudioInput`; `python/sglang/srt/multimodal/processors/mimo_audio.py` added +318/-0 (318 lines); hunks: -0,0 +1,318; symbols: AudioInput, __post_init__, MiMoAudioPipeline, __init__, touching `AudioInput, __post_init__, MiMoAudioPipeline`; `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` added +286/-0 (286 lines); hunks: -0,0 +1,286; symbols: _Content, MiMoV2ASRProcessor, __init__, __getattr__, touching `_Content, MiMoV2ASRProcessor, __init__`; `python/sglang/srt/models/mimo_audio.py` modified +99/-92 (191 lines); hunks: -8,7 +8,7; -1141,72 +1141,89 @@ def output_local_config(self):; symbols: output_local_config, MiMoAudioEncoder, AudioEncoderMixin, __init__, touching `output_local_config, MiMoAudioEncoder, AudioEncoderMixin`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +51/-276 (327 lines); hunks: -3,21 +3,16; -39,20 +34,14; symbols: ImageInput, __post_init__, AudioInput, VideoAudioInput
  - `python/sglang/srt/multimodal/processors/mimo_audio.py` added +318/-0 (318 lines); hunks: -0,0 +1,318; symbols: AudioInput, __post_init__, MiMoAudioPipeline, __init__
  - `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` added +286/-0 (286 lines); hunks: -0,0 +1,286; symbols: _Content, MiMoV2ASRProcessor, __init__, __getattr__
  - `python/sglang/srt/models/mimo_audio.py` modified +99/-92 (191 lines); hunks: -8,7 +8,7; -1141,72 +1141,89 @@ def output_local_config(self):; symbols: output_local_config, MiMoAudioEncoder, AudioEncoderMixin, __init__
  - `python/sglang/srt/models/mimo_v2_asr.py` added +162/-0 (162 lines); hunks: -0,0 +1,162; symbols: _maybe_override_audio_attn_for_blackwell, MiMoV2ASRForCausalLM, __init__, pad_input_ids
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/mimo_v2.py
@@ -3,21 +3,16 @@
-import io
-import os
-import time
-from collections import OrderedDict
-import pybase64
@@ -39,20 +34,14 @@
diff -- python/sglang/srt/multimodal/processors/mimo_audio.py
@@ -0,0 +1,318 @@
+"""Stateful audio preprocessing pipeline shared by MiMo multimodal and ASR processors."""
+import io
+import math
+import os
+import time
+from collections import OrderedDict
diff -- python/sglang/srt/multimodal/processors/mimo_v2_asr.py
@@ -0,0 +1,286 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +51/-276; `python/sglang/srt/multimodal/processors/mimo_audio.py` added +318/-0; `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` added +286/-0; `python/sglang/srt/models/mimo_audio.py` modified +99/-92; `python/sglang/srt/models/mimo_v2_asr.py` added +162/-0; `python/sglang/srt/models/mimo_v2.py` modified +24/-66
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/entrypoints/openai/transcription_adapters/__init__.py`, `python/sglang/srt/entrypoints/openai/transcription_adapters/mimo_v2_asr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27964 - [Spec] Retire Spec V1

- Link: https://github.com/sgl-project/sglang/pull/27964
- Status/date: merged / 2026-06-11
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 46 files, +111/-252, 1422 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Spec] Retire Spec V1"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py`; technical summary: Covers "[Spec] Retire Spec V1"; the main implementation surface is `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/ep/test_deepep_large.py` modified +43/-44 (87 lines); hunks: -3,7 +3,6; -87,49 +86,49 @@ class TestDeepseekMTP(CustomTestCase):; symbols: TestDeepseekMTP, setUpClass, tearDownClass, touching `TestDeepseekMTP, setUpClass, tearDownClass`; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` modified +0/-64 (64 lines); hunks: -1108,7 +1108,6 @@ do; -1227,7 +1226,6 @@ do; `python/sglang/srt/arg_groups/speculative_hook.py` modified +10/-26 (36 lines); hunks: -1,9 +1,8; -63,6 +62,15 @@ def handle_speculative_decoding(server_args: "ServerArgs") ->...; symbols: handle_speculative_decoding, _handle_dflash, _handle_frozen_kv_mtp, _handle_eagle_family, touching `handle_speculative_decoding, _handle_dflash, _handle_frozen_kv_mtp`; `docs_new/docs/advanced_features/speculative_decoding.mdx` modified +4/-21 (25 lines); hunks: -33,7 +33,6 @@ SGLang provides several speculative decoding options, includin...; -101,13 +100,6 @@ SGLang provides several speculative decoding options, inclu....
- Code diff details:
  - `test/registered/ep/test_deepep_large.py` modified +43/-44 (87 lines); hunks: -3,7 +3,6; -87,49 +86,49 @@ class TestDeepseekMTP(CustomTestCase):; symbols: TestDeepseekMTP, setUpClass, tearDownClass
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` modified +0/-64 (64 lines); hunks: -1108,7 +1108,6 @@ do; -1227,7 +1226,6 @@ do
  - `python/sglang/srt/arg_groups/speculative_hook.py` modified +10/-26 (36 lines); hunks: -1,9 +1,8; -63,6 +62,15 @@ def handle_speculative_decoding(server_args: "ServerArgs") ->...; symbols: handle_speculative_decoding, _handle_dflash, _handle_frozen_kv_mtp, _handle_eagle_family
  - `docs_new/docs/advanced_features/speculative_decoding.mdx` modified +4/-21 (25 lines); hunks: -33,7 +33,6 @@ SGLang provides several speculative decoding options, includin...; -101,13 +100,6 @@ SGLang provides several speculative decoding options, inclu...
  - `test/registered/spec/eagle/test_eagle_constrained_decoding.py` modified +11/-10 (21 lines); hunks: -1,6 +1,5; -31,7 +30,8 @@ class TestEagleConstrainedDecoding(; symbols: TestEagleConstrainedDecoding, setUpClass, tearDownClass, TestEagleConstrainedDecodingV2
- Key code excerpts:

```diff
diff -- test/registered/ep/test_deepep_large.py
@@ -3,7 +3,6 @@
-from sglang.srt.environ import envs
@@ -87,49 +86,49 @@ class TestDeepseekMTP(CustomTestCase):
-        with envs.SGLANG_ENABLE_SPEC_V2.override(False):
-            cls.process = popen_launch_server(
-                cls.model,
-                cls.base_url,
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx
@@ -1108,7 +1108,6 @@ do
-        export SGLANG_ENABLE_SPEC_V2=1
@@ -1227,7 +1226,6 @@ do
-        export SGLANG_ENABLE_SPEC_V2=1
@@ -1351,7 +1349,6 @@ do
-        export SGLANG_ENABLE_SPEC_V2=1
@@ -1476,7 +1473,6 @@ do
diff -- python/sglang/srt/arg_groups/speculative_hook.py
@@ -1,9 +1,8 @@
```

- Reviewed files:
  - tests: `test/registered/ep/test_deepep_large.py` modified +43/-44; `test/registered/spec/eagle/test_eagle_constrained_decoding.py` modified +11/-10; `python/sglang/test/server_fixtures/standalone_fixture.py` modified +7/-8; `python/sglang/test/server_fixtures/spec_eagle_fixture.py` modified +6/-6
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` modified +0/-64; `docs_new/docs/advanced_features/speculative_decoding.mdx` modified +4/-21; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_optimization.mdx` modified +3/-8
  - runtime: `python/sglang/srt/arg_groups/speculative_hook.py` modified +10/-26
- Risk and verification: The diff ships test coverage in `python/sglang/test/server_fixtures/spec_eagle_fixture.py`, `python/sglang/test/server_fixtures/standalone_fixture.py`, `test/manual/dsv4/test_dsv4_flash_mtp_tp8.py`, `test/manual/dsv4/test_dsv4_pro_mtp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27378 - feat: Support HiCache for MiMo-V2 models (1/N)

- Link: https://github.com/sgl-project/sglang/pull/27378
- Status/date: merged / 2026-06-13
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/models_e2e/test_mimo_v2.py`, `test/registered/models_e2e/test_mimo_v2_flash.py`; associated commits `806365e778df`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +667/-43, 892 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "feat: Support HiCache for MiMo-V2 models (1/N)"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `test/registered/models_e2e/test_mimo_v2.py`, `test/registered/models_e2e/test_mimo_v2_flash.py`, `python/sglang/srt/mem_cache/memory_pool_host.py`; technical summary: Covers "feat: Support HiCache for MiMo-V2 models (1/N)"; the main implementation surface is `test/registered/models_e2e/test_mimo_v2.py`, `test/registered/models_e2e/test_mimo_v2_flash.py`, `python/sglang/srt/mem_cache/memory_pool_host.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/models_e2e/test_mimo_v2.py` modified +13/-0 (13 lines); hunks: -1,5 +1,6; -20,6 +21,13; symbols: TestMiMoV2, setUpClass, touching `TestMiMoV2, setUpClass`; `test/registered/models_e2e/test_mimo_v2_flash.py` modified +13/-0 (13 lines); hunks: -1,5 +1,6; -42,11 +43,23 @@ class TestMiMoV2Flash(GSM8KMixin, SpecDecodingMixin, Default...; symbols: TestMiMoV2Flash, setUpClass, touching `TestMiMoV2Flash, setUpClass`; `python/sglang/srt/mem_cache/memory_pool_host.py` modified +271/-15 (286 lines); hunks: -177,8 +177,21 @@ def get_allocator_from_storage(allocator_type):; -190,21 +203,12 @@ def alloc_with_host_register(; symbols: get_allocator_from_storage, _cuda_host_register, alloc_with_host_register, alloc_with_pin_memory, touching `get_allocator_from_storage, _cuda_host_register, alloc_with_host_register`; `python/sglang/srt/server_args.py` modified +23/-8 (31 lines); hunks: -2432,14 +2432,29 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments, touching `_handle_model_specific_adjustments`.
- Code diff details:
  - `test/registered/models_e2e/test_mimo_v2.py` modified +13/-0 (13 lines); hunks: -1,5 +1,6; -20,6 +21,13; symbols: TestMiMoV2, setUpClass
  - `test/registered/models_e2e/test_mimo_v2_flash.py` modified +13/-0 (13 lines); hunks: -1,5 +1,6; -42,11 +43,23 @@ class TestMiMoV2Flash(GSM8KMixin, SpecDecodingMixin, Default...; symbols: TestMiMoV2Flash, setUpClass
  - `python/sglang/srt/mem_cache/memory_pool_host.py` modified +271/-15 (286 lines); hunks: -177,8 +177,21 @@ def get_allocator_from_storage(allocator_type):; -190,21 +203,12 @@ def alloc_with_host_register(; symbols: get_allocator_from_storage, _cuda_host_register, alloc_with_host_register, alloc_with_pin_memory
  - `python/sglang/srt/server_args.py` modified +23/-8 (31 lines); hunks: -2432,14 +2432,29 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments
  - `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +4/-2 (6 lines); hunks: -19,9 +19,9; -57,7 +57,9 @@ def build_kv_host_pool(; symbols: build_kv_host_pool
- Key code excerpts:

```diff
diff -- test/registered/models_e2e/test_mimo_v2.py
@@ -1,5 +1,6 @@
+from sglang.srt.environ import envs
@@ -20,6 +21,13 @@
+    "--enable-hierarchical-cache",
+    "--hicache-ratio",
+    "1.5",
+    "--hicache-mem-layout",
diff -- test/registered/models_e2e/test_mimo_v2_flash.py
@@ -1,5 +1,6 @@
+from sglang.srt.environ import envs
@@ -42,11 +43,23 @@ class TestMiMoV2Flash(GSM8KMixin, SpecDecodingMixin, DefaultServerBase):
+        "--enable-hierarchical-cache",
+        "--hicache-ratio",
+        "1.5",
+        "--hicache-mem-layout",
diff -- python/sglang/srt/mem_cache/memory_pool_host.py
@@ -177,8 +177,21 @@ def get_allocator_from_storage(allocator_type):
```

- Reviewed files:
  - tests: `test/registered/models_e2e/test_mimo_v2.py` modified +13/-0; `test/registered/models_e2e/test_mimo_v2_flash.py` modified +13/-0
  - runtime: `python/sglang/srt/mem_cache/memory_pool_host.py` modified +271/-15; `python/sglang/srt/server_args.py` modified +23/-8; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +4/-2; `python/sglang/srt/disaggregation/decode_kvcache_offload_manager.py` modified +2/-2; `python/sglang/srt/mem_cache/hiradix_cache.py` modified +2/-2; `python/sglang/srt/mem_cache/kv_cache_builder.py` modified +2/-2
- Risk and verification: The diff ships test coverage in `test/registered/jit/test_kvcacheio_asymmetric.py`, `test/registered/models_e2e/test_mimo_v2.py`, `test/registered/models_e2e/test_mimo_v2_flash.py`, `test/registered/unit/mem_cache/test_asymmetric_mha_pool_host_unit.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28223 - [NPU] Add MiMo-V2-Flash manual testcases

- Link: https://github.com/sgl-project/sglang/pull/28223
- Status/date: merged / 2026-06-15
- Trace source: `git log --name-only -- <model-files>` found it through `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py`; associated commits `3df6e2f9681a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +40/-0, 48 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] Add MiMo-V2-Flash manual testcases"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py`; technical summary: Covers "[NPU] Add MiMo-V2-Flash manual testcases"; the main implementation surface is `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py` added +39/-0 (39 lines); hunks: -0,0 +1,39; symbols: TestMiMoV2FlashGraphWithMTP, touching `TestMiMoV2FlashGraphWithMTP`.
- Code diff details:
  - `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py` added +39/-0 (39 lines); hunks: -0,0 +1,39; symbols: TestMiMoV2FlashGraphWithMTP
- Key code excerpts:

```diff
diff -- test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py
@@ -0,0 +1,39 @@
+import unittest
+from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
+from sglang.test.ascend.test_ascend_utils import MIMO_V2_FLASH_WEIGHTS_PATH
+from sglang.test.test_utils import CustomTestCase
+class TestMiMoV2FlashGraphWithMTP(GSM8KAscendMixin, CustomTestCase):
+    """Testcase: Verify the inference accuracy of MiMo-V2-Flash on GSM8K with cuda graph and MTP (speculative decoding).
```

- Reviewed files:
  - tests: `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py` added +39/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/ascend/test_ascend_utils.py`, `test/manual/ascend/llm_models/test_npu_mimo_v2_flash.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- Link: https://github.com/sgl-project/sglang/pull/28567
- Status/date: merged / 2026-06-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 184 files, +1865/-1727, 8932 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add get_parallel(): a structured accessor for parallel-topology state"; model line: MiMo V2 Flash; category: model support/runtime entry; main diff: `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`; technical summary: Covers "Add get_parallel(): a structured accessor for parallel-topology state"; the main implementation surface is `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`. File-level evidence, code excerpts, and validation risks are preserved below.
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

### PR #29253 - Add MiMo V2.5 Blackwell vision FA4 recipe

- Link: https://github.com/sgl-project/sglang/pull/29253
- Status/date: merged / 2026-06-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +4/-2, 27 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add MiMo V2.5 Blackwell vision FA4 recipe"; model line: MiMo V2 Flash; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`; technical summary: Covers "Add MiMo V2.5 Blackwell vision FA4 recipe"; the main implementation surface is `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`, `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +3/-2 (5 lines); hunks: -11,8 +11,8 @@ export const MiMoV25Deployment = () => {; -350,6 +350,7 @@ export const MiMoV25Deployment = () => {; `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +1/-0 (1 lines); hunks: -88,6 +88,7 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressiv....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +3/-2 (5 lines); hunks: -11,8 +11,8 @@ export const MiMoV25Deployment = () => {; -350,6 +350,7 @@ export const MiMoV25Deployment = () => {
  - `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +1/-0 (1 lines); hunks: -88,6 +88,7 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressiv...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx
@@ -11,8 +11,8 @@ export const MiMoV25Deployment = () => {
-  //     B200  → tp=4, dp=1, single-node, FP8
-  //     GB300 → tp=4, dp=1, single-node, FP8
+  //     B200  → tp=4, dp=1, single-node, FP8 (Blackwell: vision fa4)
+  //     GB300 → tp=4, dp=1, single-node, FP8 (Blackwell: vision fa4)
@@ -350,6 +350,7 @@ export const MiMoV25Deployment = () => {
+      if (blackwell) flags.push("  --mm-attention-backend fa4");
diff -- docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx
@@ -88,6 +88,7 @@ import { MiMoV25Deployment } from '/src/snippets/autoregressive/mimo-v25-deploym
+- On Blackwell, pass `--mm-attention-backend fa4` for the V2.5 vision encoder. The checkpoint config requests FlashAttention-3 internally, but SGLang rejects FA3 on Blackwell and
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx` modified +3/-2; `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs_new/src/snippets/autoregressive/mimo-v25-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29493 - [NPU][Bugfix] Add scoring_func for mimo_v2

- Link: https://github.com/sgl-project/sglang/pull/29493
- Status/date: merged / 2026-06-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `d5133e925bbd`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU][Bugfix] Add scoring_func for mimo_v2"; model line: MiMo V2 Flash; category: bug fix; main diff: `python/sglang/srt/models/mimo_v2.py`; technical summary: Covers "[NPU][Bugfix] Add scoring_func for mimo_v2"; the main implementation surface is `python/sglang/srt/models/mimo_v2.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_v2.py` modified +1/-0 (1 lines); hunks: -270,6 +270,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +1/-0 (1 lines); hunks: -270,6 +270,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -270,6 +270,7 @@ def __init__(
+            scoring_func=config.scoring_func,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29932 - add mimo-v2-flash model tutorial

- Link: https://github.com/sgl-project/sglang/pull/29932
- Status/date: merged / 2026-07-03
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +216/-0, 224 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "add mimo-v2-flash model tutorial"; model line: MiMo V2 Flash; category: performance/backend optimization; main diff: `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx`, `docs_new/docs.json`; technical summary: Covers "add mimo-v2-flash model tutorial"; the main implementation surface is `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx`, `docs_new/docs.json`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx` added +215/-0 (215 lines); hunks: -0,0 +1,215; `docs_new/docs.json` modified +1/-0 (1 lines); hunks: -899,6 +899,7.
- Code diff details:
  - `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx` added +215/-0 (215 lines); hunks: -0,0 +1,215
  - `docs_new/docs.json` modified +1/-0 (1 lines); hunks: -899,6 +899,7
- Key code excerpts:

```diff
diff -- docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx
@@ -0,0 +1,215 @@
+---
+title: "MiMo-V2-Flash"
+metatags:
+  description: "Deploy MiMo-V2-Flash model with SGLang on Ascend NPUs, including multi-node PD disaggregation mode."
+---
+## Introduction
diff -- docs_new/docs.json
@@ -899,6 +899,7 @@
+                      "docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash",
```

- Reviewed files:
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx` added +215/-0; `docs_new/docs.json` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs_new/docs.json`, `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/mimo_v2_flash.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #29994 - fix(mimo-vl): pass padded_context_dim to Qwen2_5_VisionPatchMerger

- Link: https://github.com/sgl-project/sglang/pull/29994
- Status/date: merged / 2026-07-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_vl.py`; associated commits `b28bc1060f1e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +5/-0, 12 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(mimo-vl): pass padded_context_dim to Qwen2_5_VisionPatchMerger"; model line: MiMo V2 Flash; category: bug fix; main diff: `python/sglang/srt/models/mimo_vl.py`; technical summary: Covers "fix(mimo-vl): pass padded_context_dim to Qwen2_5_VisionPatchMerger"; the main implementation surface is `python/sglang/srt/models/mimo_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_vl.py` modified +5/-0 (5 lines); hunks: -301,6 +301,11 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/mimo_vl.py` modified +5/-0 (5 lines); hunks: -301,6 +301,11 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_vl.py
@@ -301,6 +301,11 @@ def __init__(
+            # MiMo-VL's merger MLP is square (intermediate == context_dim * merge**2),
+            # so no dim padding is needed. The Qwen2.5-VL formula num_heads * head_dim
+            # over-sizes it here because MiMo uses qk_channels (64) for head_dim rather
+            # than hidden_size // num_heads, which would mismatch the checkpoint.
+            padded_context_dim=hidden_size,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_vl.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31343 - Fix MiMo-V2 on Blackwell: FA3 fallback and TP-aware audio weight loading

- Link: https://github.com/sgl-project/sglang/pull/31343
- Status/date: merged / 2026-07-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_asr.py`, `python/sglang/srt/models/mimo_vl.py`; associated commits `5abec3fbf879`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +110/-92, 281 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix MiMo-V2 on Blackwell: FA3 fallback and TP-aware audio weight loading"; model line: MiMo V2 Flash; category: bug fix; main diff: `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_v2_asr.py`, `python/sglang/srt/models/mimo_v2.py`; technical summary: Covers "Fix MiMo-V2 on Blackwell: FA3 fallback and TP-aware audio weight loading"; the main implementation surface is `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_v2_asr.py`, `python/sglang/srt/models/mimo_v2.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/mimo_audio.py` modified +90/-59 (149 lines); hunks: -20,17 +20,9; -477,6 +469,22 @@ def get_position_ids(lengths):; symbols: flash_attn_varlen_func, get_position_ids, _audio_rope_applier, AudioEncoderAttention, touching `flash_attn_varlen_func, get_position_ids, _audio_rope_applier`; `python/sglang/srt/models/mimo_v2_asr.py` modified +0/-32 (32 lines); hunks: -18,43 +18,12; -84,7 +53,6 @@ def __init__(; symbols: _maybe_override_audio_attn_for_blackwell, __init__, touching `_maybe_override_audio_attn_for_blackwell, __init__`; `python/sglang/srt/models/mimo_v2.py` modified +19/-0 (19 lines); hunks: -1277,6 +1277,25 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; symbols: load_weights, touching `load_weights`; `python/sglang/srt/models/mimo_vl.py` modified +1/-1 (2 lines); hunks: -279,7 +279,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/mimo_audio.py` modified +90/-59 (149 lines); hunks: -20,17 +20,9; -477,6 +469,22 @@ def get_position_ids(lengths):; symbols: flash_attn_varlen_func, get_position_ids, _audio_rope_applier, AudioEncoderAttention
  - `python/sglang/srt/models/mimo_v2_asr.py` modified +0/-32 (32 lines); hunks: -18,43 +18,12; -84,7 +53,6 @@ def __init__(; symbols: _maybe_override_audio_attn_for_blackwell, __init__
  - `python/sglang/srt/models/mimo_v2.py` modified +19/-0 (19 lines); hunks: -1277,6 +1277,25 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; symbols: load_weights
  - `python/sglang/srt/models/mimo_vl.py` modified +1/-1 (2 lines); hunks: -279,7 +279,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_audio.py
@@ -20,17 +20,9 @@
+from sglang.srt.layers.attention.vision import VisionAttention
-from sglang.srt.utils import is_cuda
-if is_cuda():
-    from sgl_kernel.flash_attn import flash_attn_varlen_func
-else:
-    def flash_attn_varlen_func(*args, **kwargs):
diff -- python/sglang/srt/models/mimo_v2_asr.py
@@ -18,43 +18,12 @@
-from sglang.srt.models import mimo_audio as _mimo_audio_module
-def _maybe_override_audio_attn_for_blackwell() -> None:
-    """Swap mimo_audio.flash_attn_varlen_func to upstream FA2 on GPUs that
-    sgl-kernel's FA3 doesn't support.
-    sgl-kernel FA3 only covers sm80/86/89/90 — on Blackwell consumer cards
-    (sm_120 / RTX 50xx) its varlen kernel raises NotImplementedError. ASR is
diff -- python/sglang/srt/models/mimo_v2.py
@@ -1277,6 +1277,25 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/mimo_audio.py` modified +90/-59; `python/sglang/srt/models/mimo_v2_asr.py` modified +0/-32; `python/sglang/srt/models/mimo_v2.py` modified +19/-0; `python/sglang/srt/models/mimo_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_audio.py`, `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_asr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29972 - Support MiMo V2.5 with zigzag context parallelism

- Link: https://github.com/sgl-project/sglang/pull/29972
- Status/date: merged / 2026-07-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 17 files, +368/-118, 771 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support MiMo V2.5 with zigzag context parallelism"; model line: MiMo V2 Flash; category: model support/runtime entry; main diff: `python/sglang/srt/layers/cp/zigzag.py`, `python/sglang/srt/layers/cp/padding.py`, `python/sglang/srt/layers/utils/cp_utils.py`; technical summary: Covers "Support MiMo V2.5 with zigzag context parallelism"; the main implementation surface is `python/sglang/srt/layers/cp/zigzag.py`, `python/sglang/srt/layers/cp/padding.py`, `python/sglang/srt/layers/utils/cp_utils.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/cp/zigzag.py` modified +47/-28 (75 lines); hunks: -47,6 +47,7; -66,6 +67,7 @@ class ZigzagContextParallelMetadata(BaseContextParallelMetadata):; symbols: ZigzagContextParallelMetadata, build_metadata, shard_hidden_states, shard_position_ids, touching `ZigzagContextParallelMetadata, build_metadata, shard_hidden_states`; `python/sglang/srt/layers/cp/padding.py` added +63/-0 (63 lines); hunks: -0,0 +1,63; symbols: get_cp_padding_align_size, pad_logical_token_to_physical, pad_local_rows, touching `get_cp_padding_align_size, pad_logical_token_to_physical, pad_local_rows`; `python/sglang/srt/layers/utils/cp_utils.py` modified +7/-28 (35 lines); hunks: -68,21 +68,6 @@ def is_prefill_cp_in_seq_split():; -215,7 +200,7 @@ def cp_all_gather_reorganized_into_tensor(input_tensor, cp_s...; symbols: is_prefill_cp_in_seq_split, get_cp_padding_align_size, is_mla_prefill_cp_enabled, cp_all_gather_reorganized_into_tensor, touching `is_prefill_cp_in_seq_split, get_cp_padding_align_size, is_mla_prefill_cp_enabled`; `python/sglang/srt/layers/cp/utils.py` modified +29/-5 (34 lines); hunks: -27,6 +27,7; -39,6 +40,8; symbols: prepare_cp_forward, cp_split_before_forward, cp_gather_after_forward, touching `prepare_cp_forward, cp_split_before_forward, cp_gather_after_forward`.
- Code diff details:
  - `python/sglang/srt/layers/cp/zigzag.py` modified +47/-28 (75 lines); hunks: -47,6 +47,7; -66,6 +67,7 @@ class ZigzagContextParallelMetadata(BaseContextParallelMetadata):; symbols: ZigzagContextParallelMetadata, build_metadata, shard_hidden_states, shard_position_ids
  - `python/sglang/srt/layers/cp/padding.py` added +63/-0 (63 lines); hunks: -0,0 +1,63; symbols: get_cp_padding_align_size, pad_logical_token_to_physical, pad_local_rows
  - `python/sglang/srt/layers/utils/cp_utils.py` modified +7/-28 (35 lines); hunks: -68,21 +68,6 @@ def is_prefill_cp_in_seq_split():; -215,7 +200,7 @@ def cp_all_gather_reorganized_into_tensor(input_tensor, cp_s...; symbols: is_prefill_cp_in_seq_split, get_cp_padding_align_size, is_mla_prefill_cp_enabled, cp_all_gather_reorganized_into_tensor
  - `python/sglang/srt/layers/cp/utils.py` modified +29/-5 (34 lines); hunks: -27,6 +27,7; -39,6 +40,8; symbols: prepare_cp_forward, cp_split_before_forward, cp_gather_after_forward
  - `python/sglang/srt/model_executor/forward_batch_info.py` modified +11/-6 (17 lines); hunks: -1160,8 +1160,9 @@ def _pad_tensor_to_size(self, tensor: torch.Tensor, size:...; -1181,9 +1182,10 @@ def prepare_mlp_sync_batch(self, model_runner: ModelRunner):; symbols: _pad_tensor_to_size, prepare_mlp_sync_batch
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/cp/zigzag.py
@@ -47,6 +47,7 @@
+from sglang.srt.layers.cp.padding import pad_local_rows
@@ -66,6 +67,7 @@ class ZigzagContextParallelMetadata(BaseContextParallelMetadata):
+    per_rank_logical_token: Optional[List[int]] = None
@@ -263,23 +265,23 @@ def build_metadata(
-        chunks = torch.split(x, forward_batch.attn_cp_metadata.split_list, dim=0)
-        return torch.cat(
diff -- python/sglang/srt/layers/cp/padding.py
@@ -0,0 +1,63 @@
+# Copyright 2023-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/layers/utils/cp_utils.py
@@ -68,21 +68,6 @@ def is_prefill_cp_in_seq_split():
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/cp/zigzag.py` modified +47/-28; `python/sglang/srt/layers/cp/padding.py` added +63/-0; `python/sglang/srt/layers/utils/cp_utils.py` modified +7/-28; `python/sglang/srt/layers/cp/utils.py` modified +29/-5; `python/sglang/srt/model_executor/forward_batch_info.py` modified +11/-6; `python/sglang/srt/entrypoints/http_server.py` modified +7/-1
- Risk and verification: The diff ships test coverage in `test/registered/cp/test_cp_strategy_unit.py`, `test/registered/cp/test_mimo_cp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #29131 - [NPU] Adapt MiMo-V2.5-W8A8

- Link: https://github.com/sgl-project/sglang/pull/29131
- Status/date: merged / 2026-07-21
- Trace source: `git log --name-only -- <model-files>` found it through `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`; associated commits `d6ef68881e26`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +54/-0, 69 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] Adapt MiMo-V2.5-W8A8"; model line: MiMo V2 Flash; category: docs/tests/CI; main diff: `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`, `python/sglang/srt/layers/quantization/modelslim/modelslim.py`; technical summary: Covers "[NPU] Adapt MiMo-V2.5-W8A8"; the main implementation surface is `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`, `python/sglang/srt/layers/quantization/modelslim/modelslim.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py` added +49/-0 (49 lines); hunks: -0,0 +1,49; symbols: TestMiMoV25W8A8GraphWithMTP, touching `TestMiMoV25W8A8GraphWithMTP`; `python/sglang/srt/layers/quantization/modelslim/modelslim.py` modified +4/-0 (4 lines); hunks: -175,6 +175,10 @@ def get_quant_method(; symbols: get_quant_method, touching `get_quant_method`.
- Code diff details:
  - `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py` added +49/-0 (49 lines); hunks: -0,0 +1,49; symbols: TestMiMoV25W8A8GraphWithMTP
  - `python/sglang/srt/layers/quantization/modelslim/modelslim.py` modified +4/-0 (4 lines); hunks: -175,6 +175,10 @@ def get_quant_method(; symbols: get_quant_method
- Key code excerpts:

```diff
diff -- test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py
@@ -0,0 +1,49 @@
+import unittest
+from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
+from sglang.test.ascend.test_ascend_utils import MIMO_V2_5_W8A8_WEIGHTS_PATH
+from sglang.test.test_utils import CustomTestCase
+class TestMiMoV25W8A8GraphWithMTP(GSM8KAscendMixin, CustomTestCase):
+    """Testcase: Verify the inference accuracy of MiMo-V2.5-W8A8 on GSM8K with cuda graph and MTP (speculative decoding).
diff -- python/sglang/srt/layers/quantization/modelslim/modelslim.py
@@ -175,6 +175,10 @@ def get_quant_method(
+                # Verify the remapped prefix exists in quant_description.
+                # If not (e.g. json uses fused name as-is), fall back to original.
+                if prefix_in_quant_config + ".weight" not in self.quant_description:
+                    prefix_in_quant_config = prefix
```

- Reviewed files:
  - tests: `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py` added +49/-0
  - runtime: `python/sglang/srt/layers/quantization/modelslim/modelslim.py` modified +4/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/ascend/test_ascend_utils.py`, `test/manual/ascend/llm_models/test_npu_mimo_v2_5_w8a8.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37565 - [NPU] Support DFlash speculative decoding for MiMo-V2.5-Pro (mxfp4)

- Link: https://github.com/sgl-project/sglang/pull/37565
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`, `test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py`; associated commits `a984c78330a8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +742/-81, 1341 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_v2.py` modified +62/-5 (67 lines); hunks: -31,6 +31,10; -873,10 +877,16 @@ def forward(; symbols: forward, __init__, touching `forward, __init__`; `test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: TestMiMoV25ProFP4GraphWithDFlash, touching `TestMiMoV25ProFP4GraphWithDFlash`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +62/-5 (67 lines); hunks: -31,6 +31,10; -873,10 +877,16 @@ def forward(; symbols: forward, __init__
  - `test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py` added +47/-0 (47 lines); hunks: -0,0 +1,47; symbols: TestMiMoV25ProFP4GraphWithDFlash
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -31,6 +31,10 @@
+from sglang.srt.layers.aux_hidden_states import (
+    AuxHiddenStateAccumulator,
+    AuxHiddenStatePacker,
+)
@@ -873,10 +877,16 @@ def forward(
+        captured_last_layer_outputs: Optional[AuxHiddenStateAccumulator] = None,
diff -- test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py
@@ -0,0 +1,47 @@
+import unittest
+from sglang.test.ascend.gsm8k_ascend_mixin import GSM8KAscendMixin
+from sglang.test.ascend.test_ascend_utils import (
+    MIMO_V2_5_PRO_FP4_DFLASH_DRAFT_WEIGHTS_PATH,
+    MIMO_V2_5_PRO_FP4_DFLASH_WEIGHTS_PATH,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +62/-5
  - tests: `test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py` added +47/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/ascend/test_ascend_utils.py`, `test/manual/ascend/llm_models/test_npu_mimo_v2_5_pro_fp4_dflash.py`, `test/registered/spec/dspark/test_dspark_stacked_ctx_kv_parity.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40448 - [Feature] Xiaomi MiMo-V2.6/MiMo-V2.6-Pro day0 support

- Link: https://github.com/sgl-project/sglang/pull/40448
- Status/date: merged / 2026-09-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `983e643854f1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +26/-6, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_v2.py` modified +18/-4 (22 lines); hunks: -349,7 +349,7 @@ def __init__(; -359,7 +359,7 @@ def __init__(; symbols: __init__, forward, MiMoV2MoE, touching `__init__, forward, MiMoV2MoE`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +18/-4 (22 lines); hunks: -349,7 +349,7 @@ def __init__(; -359,7 +359,7 @@ def __init__(; symbols: __init__, forward, MiMoV2MoE
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -349,7 +349,7 @@ def __init__(
-        self.dtype = torch.float32
+        self.dtype = getattr(torch, getattr(config, "moe_router_dtype", "float32"))
@@ -359,7 +359,7 @@ def __init__(
-                else self.dtype
+                else torch.float32
@@ -368,9 +368,15 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +18/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/flashattention_backend.py`, `python/sglang/srt/models/dflash.py`, `python/sglang/srt/models/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40577 - [Docs][NPU] Add MiMo-V2.5-Pro FP4 DFlash best practice on Ascend NPU

- Link: https://github.com/sgl-project/sglang/pull/40577
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx`; associated commits `69d1e5cfe06e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +175/-0, 190 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx` added +170/-0 (170 lines); hunks: -0,0 +1,170.
- Code diff details:
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx` added +170/-0 (170 lines); hunks: -0,0 +1,170
- Key code excerpts:

```diff
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx
@@ -0,0 +1,170 @@
+---
+title: "MiMo-V2.5-Pro"
+metatags:
+  description: "Best Practice for MiMo-V2.5-Pro on Ascend NPU"
+---
+<Note>
```

- Extracted files (not manually reviewed):
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx` added +170/-0
- Risk and verification: This is mostly docs/examples in `docs/docs.json`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/mimo_v2_5_pro.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #40622 - Add MiMo-V2.6 cookbook

- Link: https://github.com/sgl-project/sglang/pull/40622
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx`, `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx`; associated commits `2261c2e6188a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +264/-2, 289 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx` added +138/-0 (138 lines); hunks: -0,0 +1,138; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` added +124/-0 (124 lines); hunks: -0,0 +1,124; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6.
- Code diff details:
  - `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx` added +138/-0 (138 lines); hunks: -0,0 +1,138
  - `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` added +124/-0 (124 lines); hunks: -0,0 +1,124
  - `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +0/-1 (1 lines); hunks: -2,7 +2,6
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx
@@ -0,0 +1,138 @@
+// Instantiated from cookbook-add-model/templates/config.jsx.tmpl.
+// Recipes: https://github.com/sgl-project/sglang/pull/40448
+// SGLang: 983e643854f15cf9ef4370a49dfd74b6af54c3e3.
+// B300 validation reported by the model team. Public V2.6 checkpoints are
+// XiaomiMiMo/MiMo-V2.6-{Flash,Pro}-RL (MXFP4 experts, bf16 router, bundled
+// dflash/ drafter); modelNames are served aliases, and the checkpoint paths
diff -- docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx
@@ -0,0 +1,124 @@
+---
+title: MiMo-V2.6
+description: "Deploy MiMo-V2.6-Flash and Pro with SGLang on NVIDIA B300 GPUs, using MXFP4 MoE weights, BF16 routing, DFlash decoding, and a 1M-token context window."
+tag: NEW
+---
+## Deployment
diff -- docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx
@@ -2,7 +2,6 @@
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx` added +138/-0; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` added +124/-0; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx` modified +0/-1
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.5.mdx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx`, `docs/cookbook/autoregressive/intro.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #40969 - [Doc] Add H200 recipes to MiMo-V2.6 cookbook

- Link: https://github.com/sgl-project/sglang/pull/40969
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx`, `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx`; associated commits `ffac53d779c0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +41/-8, 100 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx` modified +36/-3 (39 lines); hunks: -1,13 +1,14; -35,7 +36,7 @@ export const config = {; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` modified +5/-5 (10 lines); hunks: -1,12 +1,12; -69,7 +69,7 @@ import { Playground } from "/src/snippets/_playground.jsx";.
- Code diff details:
  - `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx` modified +36/-3 (39 lines); hunks: -1,13 +1,14; -35,7 +36,7 @@ export const config = {
  - `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` modified +5/-5 (10 lines); hunks: -1,12 +1,12; -69,7 +69,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
- Key code excerpts:

```diff
diff -- docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx
@@ -1,13 +1,14 @@
-// B300 validation reported by the model team. Public V2.6 checkpoints are
+// B300 validation reported by the model team. H200 cells reuse the B300
+// recipes with `--moe-runner-backend marlin` in place of deep_gemm. Public V2.6 checkpoints are
-  supportedHardware: ["b300"],
+  supportedHardware: ["h200", "b300"],
@@ -35,7 +36,7 @@ export const config = {
diff -- docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx
@@ -1,12 +1,12 @@
-description: "Deploy MiMo-V2.6-Flash and Pro with SGLang on NVIDIA B300 GPUs, using MXFP4 MoE weights, BF16 routing, DFlash decoding, and a 1M-token context window."
+description: "Deploy MiMo-V2.6-Flash and Pro with SGLang on NVIDIA H200 and B300 GPUs, using MXFP4 MoE weights, BF16 routing, DFlash decoding, and a 1M-token context window."
-The recipes below target **MiMo-V2.6-Flash on 4× B300** and **MiMo-V2.6-Pro on 8× B300**, each on a single node. Both use MXFP4 MoE weights, a BF16 MoE router, and DFlash speculat
+The recipes below target **MiMo-V2.6-Flash on 4× H200 or B300** and **MiMo-V2.6-Pro on 8× H200 or B300**, each on a single node. Both use MXFP4 MoE weights, a BF16 MoE router, and
@@ -69,7 +69,7 @@ import { Playground } from "/src/snippets/_playground.jsx";
-      <th style={{textAlign: "left", padding: "10px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>B300 recipe</th>
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx` modified +36/-3; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx` modified +5/-5
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Xiaomi/MiMo-V2.6.mdx`, `docs/src/snippets/configs/XiaomiMiMo/mimo-v2.6.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #41667 - [Fix] Keep MiMo-V2 processor available without TorchCodec

- Link: https://github.com/sgl-project/sglang/pull/41667
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/mimo_audio.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`; associated commits `488869c2d0f3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +11/-3, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/mimo_audio.py` modified +5/-2 (7 lines); hunks: -17,9 +17,12; `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +6/-1 (7 lines); hunks: -16,7 +16,6; -33,6 +32,7; symbols: _as_dict, has_audio_track, touching `_as_dict, has_audio_track`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/mimo_audio.py` modified +5/-2 (7 lines); hunks: -17,9 +17,12
  - `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +6/-1 (7 lines); hunks: -16,7 +16,6; -33,6 +32,7; symbols: _as_dict, has_audio_track
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/mimo_audio.py
@@ -17,9 +17,12 @@
-except ImportError:
+except (ImportError, OSError, RuntimeError) as e:
+    # TorchCodec may be installed but unable to load its FFmpeg libraries.
-        "torchcodec is not installed; audio inputs will fail at request time"
+        "torchcodec is unavailable; video audio-track detection and "
+        "audio decoding via AudioDecoder are disabled: %s",
diff -- python/sglang/srt/multimodal/processors/mimo_v2.py
@@ -16,7 +16,6 @@
-from torchcodec.decoders import AudioDecoder
@@ -33,6 +32,7 @@
+    AudioDecoder,
@@ -452,6 +452,11 @@ def _as_dict(obj):
+        if AudioDecoder is None:
+            raise ValueError(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/mimo_audio.py` modified +5/-2; `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/mimo_audio.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41668 - [Fix] Select the MXFP4 MoE runner for MiMo-V2 packed experts on SM100

- Link: https://github.com/sgl-project/sglang/pull/41668
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py`; associated commits `80bb3fb6511a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +45/-4, 80 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +15/-4 (19 lines); hunks: -6,6 +6,7; -27,13 +28,23 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) ->...; symbols: _mimo_v2_overrides, touching `_mimo_v2_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +15/-4 (19 lines); hunks: -6,6 +6,7; -27,13 +28,23 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) ->...; symbols: _mimo_v2_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/mimo_v2.py
@@ -6,6 +6,7 @@
+    model_config_of,
@@ -27,13 +28,23 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) -> dict:
-    # On Blackwell "auto" falls through to the triton fused-MoE runner, ~12%
-    # slower at bs=1 decode. FP4 checkpoints use flashinfer_mxfp4 instead.
+    # Mixed checkpoints also advertise quant_method=fp8; select the runner
+    # using the routed-expert layout already resolved by ModelConfig.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +15/-4
- Risk and verification: The diff ships test coverage in `test/registered/unit/test_model_overrides.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41886 - [Perf] Use FA4 by default for MiMo on SM100

- Link: https://github.com/sgl-project/sglang/pull/41886
- Status/date: merged / 2026-10-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py`; associated commits `a702970ecbb7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +32/-6, 74 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +5/-0 (5 lines); hunks: -5,6 +5,7; -22,6 +23,10 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) -> d...; symbols: _mimo_v2_overrides, touching `_mimo_v2_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +5/-0 (5 lines); hunks: -5,6 +5,7; -22,6 +23,10 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) -> d...; symbols: _mimo_v2_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/mimo_v2.py
@@ -5,6 +5,7 @@
+    is_attention_backend_not_set,
@@ -22,6 +23,10 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) -> dict:
+    if get_platform().is_sm100 and is_attention_backend_not_set(cfg):
+        overrides["attention_backend"] = "fa4"
+        logger.info("MiMoV2 on SM100: attention_backend=fa4.")
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +5/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/test_model_overrides.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #42172 - [Fix] Select the Marlin MoE runner for MiMo-V2 packed MXFP4 experts on SM90

- Link: https://github.com/sgl-project/sglang/pull/42172
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py`; associated commits `6be84e1b72df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-0, 14 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +9/-0 (9 lines); hunks: -47,4 +47,13 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) -> d...; symbols: _mimo_v2_overrides, touching `_mimo_v2_overrides`.
- Code diff details:
  - `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +9/-0 (9 lines); hunks: -47,4 +47,13 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) -> d...; symbols: _mimo_v2_overrides
- Key code excerpts:

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/mimo_v2.py
@@ -47,4 +47,13 @@ def _mimo_v2_overrides(server_args: Any, hf_config: Any) -> dict:
+    elif (
+        get_platform().is_sm90
+        and cfg.moe_runner_backend == "auto"
+        and get_quantization_config(hf_config) == "fp8"
+        and model_config_of(server_args).is_fp4_experts
+    ):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py` modified +9/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/arg_groups/model_overrides/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42101 - [Perf] Optimize MiMo local audio attention on Hopper

- Link: https://github.com/sgl-project/sglang/pull/42101
- Status/date: merged / 2026-10-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/kernels/ops/attention/mimo_local_attention.py`, `python/sglang/srt/models/mimo_audio.py`; associated commits `abd6c374c71c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +181/-0, 209 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_audio.py` modified +66/-0 (66 lines); hunks: -14,8 +14,13; -26,10 +31,58; symbols: _mimo_local_attention_forward, _compute_default_rope_parameters, build_audio_encoder, touching `_mimo_local_attention_forward, _compute_default_rope_parameters, build_audio_encoder`; `python/sglang/kernels/ops/attention/mimo_local_attention.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: _mimo_local_attention_kernel, mimo_local_attention, touching `_mimo_local_attention_kernel, mimo_local_attention`.
- Code diff details:
  - `python/sglang/srt/models/mimo_audio.py` modified +66/-0 (66 lines); hunks: -14,8 +14,13; -26,10 +31,58; symbols: _mimo_local_attention_forward, _compute_default_rope_parameters, build_audio_encoder
  - `python/sglang/kernels/ops/attention/mimo_local_attention.py` added +115/-0 (115 lines); hunks: -0,0 +1,115; symbols: _mimo_local_attention_kernel, mimo_local_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_audio.py
@@ -14,8 +14,13 @@
+from transformers import AttentionInterface
+from transformers.masking_utils import (
+    ALL_MASK_ATTENTION_FUNCTIONS,
+    AttentionMaskInterface,
+)
@@ -26,10 +31,58 @@
diff -- python/sglang/kernels/ops/attention/mimo_local_attention.py
@@ -0,0 +1,115 @@
+"""Attention for MiMo's independent groups of at most four audio tokens."""
+import torch
+import triton
+import triton.language as tl
+@triton.jit
+def _mimo_local_attention_kernel(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_audio.py` modified +66/-0; `python/sglang/kernels/ops/attention/mimo_local_attention.py` added +115/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_audio.py`, `python/sglang/kernels/ops/attention/mimo_local_attention.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40888 - fix(mimo-vl): keep multimodal features when capturing aux hidden states, and correct vision preprocessing

- Link: https://github.com/sgl-project/sglang/pull/40888
- Status/date: merged / 2026-10-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_vl.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`; associated commits `679d2851ba28`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +27/-14, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_v2.py` modified +10/-11 (21 lines); hunks: -1326,16 +1326,11 @@ def forward(; -1344,13 +1339,17 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +10/-2 (12 lines); hunks: -214,8 +214,16 @@ def __post_init__(self):; symbols: __post_init__, touching `__post_init__`; `python/sglang/srt/models/mimo_vl.py` modified +7/-1 (8 lines); hunks: -318,6 +318,10 @@ def __init__(; -328,7 +332,9 @@ def apply_index(self, tensor: torch.Tensor, index: torch.Ten...; symbols: __init__, apply_index, _post_init, get_window_index_1d, touching `__init__, apply_index, _post_init`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +10/-11 (21 lines); hunks: -1326,16 +1326,11 @@ def forward(; -1344,13 +1339,17 @@ def forward(; symbols: forward
  - `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +10/-2 (12 lines); hunks: -214,8 +214,16 @@ def __post_init__(self):; symbols: __post_init__
  - `python/sglang/srt/models/mimo_vl.py` modified +7/-1 (8 lines); hunks: -318,6 +318,10 @@ def __init__(; -328,7 +332,9 @@ def apply_index(self, tensor: torch.Tensor, index: torch.Ten...; symbols: __init__, apply_index, _post_init, get_window_index_1d
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -1326,16 +1326,11 @@ def forward(
-        if self.capture_aux_hidden_states:
-            hidden_states, hidden_states_before_norm, aux_hidden_states = self.model(
-                input_ids,
-                positions,
-                forward_batch,
-                input_embeds,
diff -- python/sglang/srt/multimodal/processors/mimo_v2.py
@@ -214,8 +214,16 @@ def __post_init__(self):
-_QWEN2VL_PIXEL_MEAN = torch.Tensor([123.675, 116.28, 103.53]).view(-1, 1, 1)
-_QWEN2VL_PIXEL_STD = torch.Tensor([58.395, 57.12, 57.375]).view(-1, 1, 1)
+# OPENAI_CLIP stats, matching Qwen2VLImageProcessor (preprocessor_config.json
+# image_mean/image_std with do_rescale 1/255). Kept in 0-255 space because
+# standardize_batch sees un-rescaled PIL tensors. ImageNet values were wrong
+# for MiMo-VL and scrambled colors.
diff -- python/sglang/srt/models/mimo_vl.py
@@ -318,6 +318,10 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +10/-11; `python/sglang/srt/multimodal/processors/mimo_v2.py` modified +10/-2; `python/sglang/srt/models/mimo_vl.py` modified +7/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/multimodal/processors/mimo_v2.py`, `python/sglang/srt/models/mimo_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43639 - [Perf] Enable native MXFP4 routing and CuTeDSL fusion for MiMo

- Link: https://github.com/sgl-project/sglang/pull/43639
- Status/date: merged / 2026-10-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `c54ba66cd40f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 8 files, +203/-48, 567 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_v2.py` modified +99/-10 (109 lines); hunks: -26,6 +26,7; -37,12 +38,18; symbols: __init__, forward, forward_normal, touching `__init__, forward, forward_normal`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +99/-10 (109 lines); hunks: -26,6 +26,7; -37,12 +38,18; symbols: __init__, forward, forward_normal
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -26,6 +26,7 @@
+from sglang.srt.environ import envs
@@ -37,12 +38,18 @@
+from sglang.srt.layers.flashinfer_comm_fusion import uses_cutedsl_ar_fusion
+from sglang.srt.layers.layer_boundary.fusions.cutedsl import (
+    CuteDSLFusion,
+    MoeDeferredFinalize,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +99/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43106 - Fuse MiMo verification RoPE and KV cache writes

- Link: https://github.com/sgl-project/sglang/pull/43106
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `93dbe88183df`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +283/-0, 358 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_v2.py` modified +30/-0 (30 lines); hunks: -78,6 +78,7; -801,13 +802,42 @@ def forward_core(self, intermediate_state):; symbols: forward_core, _forward_rope_store, forward, touching `forward_core, _forward_rope_store, forward`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +30/-0 (30 lines); hunks: -78,6 +78,7; -801,13 +802,42 @@ def forward_core(self, intermediate_state):; symbols: forward_core, _forward_rope_store, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -78,6 +78,7 @@
+from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
@@ -801,13 +802,42 @@ def forward_core(self, intermediate_state):
+    def _forward_rope_store(self, qkv, positions, forward_batch):
+        from sglang.srt.model_executor.forward_context import get_attn_backend
+        query = self.rotary_emb.try_bf16_rope_store(
+            qkv,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +30/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40890 - [Perf] [NPU] mimo: fold attention_value_scale into o_proj weights

- Link: https://github.com/sgl-project/sglang/pull/40890
- Status/date: merged / 2026-10-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `c7290006d1db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +53/-4, 99 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_v2.py` modified +46/-3 (49 lines); hunks: -708,6 +708,9 @@ def __init__(; -785,7 +788,7 @@ def forward_prepare(; symbols: __init__, forward_prepare, _forward_rope_store, forward, touching `__init__, forward_prepare, _forward_rope_store`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +46/-3 (49 lines); hunks: -708,6 +708,9 @@ def __init__(; -785,7 +788,7 @@ def forward_prepare(; symbols: __init__, forward_prepare, _forward_rope_store, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -708,6 +708,9 @@ def __init__(
+        # Set once attention_value_scale has been folded into o_proj weights,
+        # disabling the runtime V multiply (see _fold_attention_value_scale_into_o_proj).
+        self.v_scale_folded = False
@@ -785,7 +788,7 @@ def forward_prepare(
-        if self.v_scale is not None:
+        if self.v_scale is not None and not self.v_scale_folded:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +46/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41108 - [Perf] mimo-v2: Optimize router GEMM with the HPC-Ops bf16xfp32 kernel

- Link: https://github.com/sgl-project/sglang/pull/41108
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `fe6a8a32fd2d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +121/-6, 179 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/mimo_v2.py` modified +27/-0 (27 lines); hunks: -23,6 +23,7; -116,6 +117,18; symbols: load_mimo_v2_qkv_proj_weight, __init__, forward, touching `load_mimo_v2_qkv_proj_weight, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/mimo_v2.py` modified +27/-0 (27 lines); hunks: -23,6 +23,7; -116,6 +117,18; symbols: load_mimo_v2_qkv_proj_weight, __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -23,6 +23,7 @@
+from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
@@ -116,6 +117,18 @@
+# Minimum m (num_tokens) from which the HPC-Ops bf16xfp32 router GEMM is at
+# least as fast as cublas, benchmarked per router shape
+# (hidden_size, n_routed_experts) on H100; below it the dispatcher falls back.
+# Opt-in via SGLANG_OPT_BF16_FP32_GEMM_ALGO=hpc, for two reasons: the split
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/mimo_v2.py` modified +27/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/mimo_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54224 - [Fix] multimodal: Preserve token IDs in MiMo-ASR audio prompts

- Link: https://github.com/sgl-project/sglang/pull/54224
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/multimodal/processors/mimo_v2_asr.py`; associated commits `0cc979cbd92e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +79/-31, 142 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` modified +79/-31 (110 lines); hunks: -113,6 +113,50 @@ def _process_contents(self, contents: List[_Content]):; -126,55 +170,59 @@ async def process_mm_data_async(; symbols: _process_contents, _split_token_ids_on_audio, _audio_content, process_mm_data_async, touching `_process_contents, _split_token_ids_on_audio, _audio_content`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` modified +79/-31 (110 lines); hunks: -113,6 +113,50 @@ def _process_contents(self, contents: List[_Content]):; -126,55 +170,59 @@ async def process_mm_data_async(; symbols: _process_contents, _split_token_ids_on_audio, _audio_content, process_mm_data_async
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/mimo_v2_asr.py
@@ -113,6 +113,50 @@ def _process_contents(self, contents: List[_Content]):
+    def _split_token_ids_on_audio(self, input_ids: List[int]) -> List[List[int] | None]:
+        """Split token IDs around ``<|sosp|> <|empty|>+ <|eosp|>`` spans.
+        Text stays as the caller's original IDs; each audio span becomes ``None``.
+        """
+        start, pad, end = (
+            self.audio_start_token_id,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/multimodal/processors/mimo_v2_asr.py` modified +79/-31
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/mimo_v2_asr.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #45612 - [Doc] [NPU] cookbook: add A3 deployment scenarios to MiMo-V2-Flash

- Link: https://github.com/sgl-project/sglang/pull/45612
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx`, `docs/src/snippets/autoregressive/mimo-v2-flash-deployment.jsx`; associated commits `c6d4575c1fb0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +174/-4, 242 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/mimo-v2-flash-deployment.jsx` modified +149/-4 (153 lines); hunks: -7,7 +7,8 @@ export const MiMoV2FlashDeployment = () => {; -28,6 +29,14 @@ export const MiMoV2FlashDeployment = () => {; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx` modified +25/-0 (25 lines); hunks: -53,6 +53,12 @@ pip install sglang==0.5.6.post2.dev8005+pr.15207.g39d5bd57a \; -63,6 +69,25 @@ import { MiMoV2FlashDeployment } from "/src/snippets/autoregr....
- Code diff details:
  - `docs/src/snippets/autoregressive/mimo-v2-flash-deployment.jsx` modified +149/-4 (153 lines); hunks: -7,7 +7,8 @@ export const MiMoV2FlashDeployment = () => {; -28,6 +29,14 @@ export const MiMoV2FlashDeployment = () => {
  - `docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx` modified +25/-0 (25 lines); hunks: -53,6 +53,12 @@ pip install sglang==0.5.6.post2.dev8005+pr.15207.g39d5bd57a \; -63,6 +69,25 @@ import { MiMoV2FlashDeployment } from "/src/snippets/autoregr...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/mimo-v2-flash-deployment.jsx
@@ -7,7 +7,8 @@ export const MiMoV2FlashDeployment = () => {
-        { id: 'mi355x', label: 'MI355X', default: false }
+        { id: 'mi355x', label: 'MI355X', default: false },
+        { id: 'ascend-a3', label: 'A3', default: false }
@@ -28,6 +29,14 @@ export const MiMoV2FlashDeployment = () => {
+    topology: {
+      name: 'topology',
diff -- docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx
@@ -53,6 +53,12 @@ pip install sglang==0.5.6.post2.dev8005+pr.15207.g39d5bd57a \
+### Ascend NPU
+On Ascend A3 Series, SGLang is deployed with the Ascend CANN software stack. Follow the [Ascend NPU installation guide](/docs/hardware-platforms/ascend-npus/getting-started/instal
+The NPU recipe uses the W8A8 INT8 weights [MiMo-V2-Flash-W8A8](https://www.modelscope.cn/models/iridiumine/MiMo-V2-Flash-W8A8) (ModelScope, 311.5 GB). Download them to a directory
@@ -63,6 +69,25 @@ import { MiMoV2FlashDeployment } from "/src/snippets/autoregressive/mimo-v2-flas
+Ascend A3 is validated in the selector above with the 2-node PD-disaggregated recipe (1 prefill node + 1 decode node + router).
+### Ascend NPU deployment (A3 Series)
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/mimo-v2-flash-deployment.jsx` modified +149/-4; `docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx` modified +25/-0
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/autoregressive/mimo-v2-flash-deployment.jsx`, `docs/cookbook/autoregressive/Xiaomi/MiMo-V2-Flash.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55977 - [Doc] [NPU] docs: pdate npu cookbook about qwen3.5 and mimo v2.5 pro

- Status/date: merged / 2026-12-07T12:22:58Z

The Qwen3.5 Ascend A3 selector previously offered the 397B-A17B quantized command. It now also selects BF16 122B-A10B and 35B-A3B commands. The 397B setup still uses W4A8 with eight physical cards and 16 visible dies at TP16. Both smaller recipes use four cards with eight visible dies at TP8; 122B is text-only and 35B enables multimodal serving. These A3 recipes colocate prefill and decode.

```text
--attention-backend ascend
```

Match checkpoint precision, card-to-die mapping, CANN image, and multimodal setting before exercising the generated command. The patch updates the Qwen3.5 and MiMo-V2.5 pages and both deployment selectors. MiMo's separate A5 PD and DFlash settings belong to that model. The PR reports documentation changes with no new accuracy or speed results. [Full diff, 579 lines across four files, +361/−40](https://github.com/sgl-project/sglang/pull/55977/files) · [Qwen A3 selector](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/docs/src/snippets/autoregressive/qwen35-deployment.jsx#L515-L530).

### PR #58621 - [Fix] mimo: Load the MTP head's block-quantized fused QKV under attention DP

- Link: https://github.com/sgl-project/sglang/pull/58621
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`, `python/sglang/srt/models/mimo_v2_nextn.py`, `test/registered/unit/models/test_mimo_fused_qkv_loader_layout.py`; associated commits `45dd3c122363`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +31/-8, 89 patch lines available.

- `python/sglang/srt/models/mimo_v2_nextn.py` modified +17/-1 (18 lines); hunks: -13,7 +13,7; -48,6 +48,7; symbols: load_weights, map_model_name_to_mtp_param_name
- `python/sglang/srt/models/mimo_v2.py` modified +9/-6 (15 lines); hunks: -188,13 +188,16 @@ def load_mimo_v2_qkv_proj_weight(; symbols: load_mimo_v2_qkv_proj_weight, _get_ckpt_qkv_shard_sizes
- `test/registered/unit/models/test_mimo_fused_qkv_loader_layout.py` modified +5/-1 (6 lines); hunks: -118,7 +118,11 @@ def load_deferred(model, projection, *, changed=False, offs...; symbols: load_deferred

```diff
diff -- python/sglang/srt/models/mimo_v2_nextn.py
@@ -13,7 +13,7 @@
-from typing import Iterable, Optional, Tuple
+from typing import Dict, Iterable, Optional, Tuple
@@ -48,6 +48,7 @@
+    _resolve_deferred_qkv_scale_inv,
@@ -286,6 +287,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]], is_nextn=Fal
+        # Block-quantized qkv scales cannot be resharded when attention TP is below
diff -- python/sglang/srt/models/mimo_v2.py
@@ -188,13 +188,16 @@ def load_mimo_v2_qkv_proj_weight(
-    m = re.search(r"layers\.(\d+)\.", layer_name)
-    if m is None:
-        return None
-    layer_id = int(m.group(1))
+    if ".mtp_block." in layer_name:
+        # The MTP draft block (MiMoV2MTPLayer) is a sliding-window attention layer.
diff -- test/registered/unit/models/test_mimo_fused_qkv_loader_layout.py
@@ -118,7 +118,11 @@ def load_deferred(model, projection, *, changed=False, offset=0):
```

### PR #59893 - [Fix] moe: Keep TBO routing rows aligned on padded idle ranks in Qwen3-MoE and MiMo-V2

- Link: https://github.com/sgl-project/sglang/pull/59893
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/mimo_v2.py`; associated commits `d567be5bf0bb`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +69/-9, 140 patch lines available.

- `python/sglang/srt/models/mimo_v2.py` modified +2/-4 (6 lines); hunks: -101,7 +101,7; -615,9 +615,7 @@ def forward_deepep(; symbols: forward_deepep, op_gate

```diff
diff -- python/sglang/srt/models/mimo_v2.py
@@ -101,7 +101,7 @@
-from sglang.srt.models.utils import configure_dflash_capture, is_non_idle_and_non_empty
+from sglang.srt.models.utils import configure_dflash_capture
@@ -615,9 +615,7 @@ def forward_deepep(
-        if is_non_idle_and_non_empty(
-            state.forward_batch.forward_mode, state.hidden_states_mlp_input
-        ):
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
