# SGLang Qwen3.5 Model PR Optimization History

## 2026-12-26 · How the Qwen draft model lost image positions

[PR #60336](https://github.com/sgl-project/sglang/pull/60336) merged on 2026-12-23 at 20:38:52 UTC. The [full diff](https://github.com/sgl-project/sglang/commit/6e842578fa109b96b98b37294b024b0d47fb38a0) touches 2 files (+16/−0).
The [target wrapper](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/models/qwen3_vl.py#L1776-L1804) already passed three rows of rotary positions to the language model. The MTP drafts called it directly and passed the linear token indices. [Qwen3.5](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/models/qwen3_5_mtp.py#L316-L324) and [Qwen4](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/models/qwen4_exp_mtp.py#L207-L223) now pick up `forward_batch.mrope_positions` when available and [enabled by the model config](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/models/qwen3_5_mtp.py#L154-L175).

Take the first request in the [existing batch test](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/test/registered/unit/model_executor/test_spec_mrope_positions.py#L57-L65). With an image offset of −4, positions `[10, 11]` become `[6, 7]` on each rotary axis. The [KV indices stay linear](https://github.com/sgl-project/sglang/blob/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3/python/sglang/srt/model_executor/forward_batch_info.py#L2760-L2779). The CPU check ran the config logic and both branches on Python lists. All six cases passed for each draft, including fallback to `[10, 11]` with `language_model_only`, a missing `mrope_section` or missing batch coordinates. This checks which argument reaches the model call. It does not exercise GPU inference.

## Implementation File Coverage

| File | Git-traced PRs |
| --- | --- |
| `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` | [#32945](https://github.com/sgl-project/sglang/pull/32945), [#34357](https://github.com/sgl-project/sglang/pull/34357), [#35194](https://github.com/sgl-project/sglang/pull/35194), [#36245](https://github.com/sgl-project/sglang/pull/36245), [#38374](https://github.com/sgl-project/sglang/pull/38374), [#39104](https://github.com/sgl-project/sglang/pull/39104), [#39358](https://github.com/sgl-project/sglang/pull/39358), [#39572](https://github.com/sgl-project/sglang/pull/39572), [#41849](https://github.com/sgl-project/sglang/pull/41849), [#43083](https://github.com/sgl-project/sglang/pull/43083), [#46017](https://github.com/sgl-project/sglang/pull/46017), [#46032](https://github.com/sgl-project/sglang/pull/46032), ... (20 total) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_122b.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_35b_a3b.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_397b.mdx` | [#47990](https://github.com/sgl-project/sglang/pull/47990) |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_5_122b.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_5_35b_a3b.mdx` | no retained PR matched this path |
| `docs/docs/hardware-platforms/ascend-npus/model-deployment/tutorials/qwen3_5_397b.mdx` | no retained PR matched this path |
| `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` | [#43083](https://github.com/sgl-project/sglang/pull/43083), [#44712](https://github.com/sgl-project/sglang/pull/44712), [#53253](https://github.com/sgl-project/sglang/pull/53253), [#53280](https://github.com/sgl-project/sglang/pull/53280) |
| `docs/src/snippets/configs/Qwen/qwen35.jsx` | no retained PR matched this path |
| `python/sglang/srt/arg_groups/model_overrides/qwen3_5.py` | [#57450](https://github.com/sgl-project/sglang/pull/57450) |
| `python/sglang/srt/configs/qwen3_5.py` | [#18489](https://github.com/sgl-project/sglang/pull/18489), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `python/sglang/srt/models/qwen3_5.py` | [#17784](https://github.com/sgl-project/sglang/pull/17784), [#18489](https://github.com/sgl-project/sglang/pull/18489), [#18538](https://github.com/sgl-project/sglang/pull/18538), [#18544](https://github.com/sgl-project/sglang/pull/18544), [#18860](https://github.com/sgl-project/sglang/pull/18860), [#18937](https://github.com/sgl-project/sglang/pull/18937), [#19070](https://github.com/sgl-project/sglang/pull/19070), [#19220](https://github.com/sgl-project/sglang/pull/19220), [#19411](https://github.com/sgl-project/sglang/pull/19411), [#19484](https://github.com/sgl-project/sglang/pull/19484), [#19670](https://github.com/sgl-project/sglang/pull/19670), [#19767](https://github.com/sgl-project/sglang/pull/19767), ... (159 total) |
| `python/sglang/srt/models/qwen3_5_mtp.py` | [#18489](https://github.com/sgl-project/sglang/pull/18489), [#18538](https://github.com/sgl-project/sglang/pull/18538), [#18860](https://github.com/sgl-project/sglang/pull/18860), [#18926](https://github.com/sgl-project/sglang/pull/18926), [#18937](https://github.com/sgl-project/sglang/pull/18937), [#19391](https://github.com/sgl-project/sglang/pull/19391), [#19767](https://github.com/sgl-project/sglang/pull/19767), [#20918](https://github.com/sgl-project/sglang/pull/20918), [#22822](https://github.com/sgl-project/sglang/pull/22822), [#23146](https://github.com/sgl-project/sglang/pull/23146), [#23331](https://github.com/sgl-project/sglang/pull/23331), [#23862](https://github.com/sgl-project/sglang/pull/23862), ... (47 total) |
| `python/sglang/srt/models/qwen3_5_text.py` | [#32401](https://github.com/sgl-project/sglang/pull/32401), [#33889](https://github.com/sgl-project/sglang/pull/33889), [#34771](https://github.com/sgl-project/sglang/pull/34771), [#35758](https://github.com/sgl-project/sglang/pull/35758), [#37193](https://github.com/sgl-project/sglang/pull/37193), [#40068](https://github.com/sgl-project/sglang/pull/40068), [#42002](https://github.com/sgl-project/sglang/pull/42002), [#44702](https://github.com/sgl-project/sglang/pull/44702), [#48781](https://github.com/sgl-project/sglang/pull/48781), [#50772](https://github.com/sgl-project/sglang/pull/50772), [#55790](https://github.com/sgl-project/sglang/pull/55790) |
| `rust/sglang-processor/tests/fixtures/mm_parity/qwen3.5-0.8b.json` | no retained PR matched this path |
| `test/lm_eval_configs/Qwen3.5-397B-A17B.yaml` | no retained PR matched this path |
| `test/manual/4-gpu-models/test_qwen35_fp4_triton.py` | no retained PR matched this path |
| `test/manual/4-gpu-models/test_qwen35_models_archived.py` | no retained PR matched this path |
| `test/manual/ep/test_qwen35_397b_a17b_sail_deepgemm_int8_ep.py` | no retained PR matched this path |
| `test/manual/quant/test_qwen35_397b_a17b_sail_deepgemm_int8_tp.py` | no retained PR matched this path |
| `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py` | [#21669](https://github.com/sgl-project/sglang/pull/21669) |
| `test/registered/amd/accuracy/mi35x/test_qwen35_eval_mi35x.py` | [#21669](https://github.com/sgl-project/sglang/pull/21669) |
| `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py` | [#21669](https://github.com/sgl-project/sglang/pull/21669) |
| `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py` | [#24651](https://github.com/sgl-project/sglang/pull/24651) |
| `test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py` | [#54380](https://github.com/sgl-project/sglang/pull/54380) |
| `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` | [#21669](https://github.com/sgl-project/sglang/pull/21669), [#55848](https://github.com/sgl-project/sglang/pull/55848) |
| `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py` | [#49534](https://github.com/sgl-project/sglang/pull/49534) |
| `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py` | [#54380](https://github.com/sgl-project/sglang/pull/54380) |
| `test/registered/amd/test_qwen35_gdn_online_mxfp4.py` | [#43839](https://github.com/sgl-project/sglang/pull/43839) |
| `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` | [#39902](https://github.com/sgl-project/sglang/pull/39902), [#50024](https://github.com/sgl-project/sglang/pull/50024) |
| `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` | [#39902](https://github.com/sgl-project/sglang/pull/39902), [#47899](https://github.com/sgl-project/sglang/pull/47899), [#50024](https://github.com/sgl-project/sglang/pull/50024), [#56813](https://github.com/sgl-project/sglang/pull/56813) |
| `test/registered/amd/test_qwen35_moe_softmax_topk.py` | [#39986](https://github.com/sgl-project/sglang/pull/39986) |
| `test/registered/attention/test_qwen35_deterministic.py` | [#27869](https://github.com/sgl-project/sglang/pull/27869) |
| `test/registered/cpu/test_qwen35_35b_a3b_gptq_int4.py` | no retained PR matched this path |
| `test/registered/cpu/test_qwen35_35b_fp8.py` | [#60271](https://github.com/sgl-project/sglang/pull/60271) |
| `test/registered/cpu/test_qwen35_4b_w8a8.py` | no retained PR matched this path |
| `test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py` | [#33922](https://github.com/sgl-project/sglang/pull/33922) |
| `test/registered/e2e/models/test_qwen35_9b_nvfp4_kv_cache_sm100.py` | [#48781](https://github.com/sgl-project/sglang/pull/48781) |
| `test/registered/e2e/models/test_qwen35_fp4_mtp.py` | no retained PR matched this path |
| `test/registered/e2e/models/test_qwen35_fp4_mtp_unified_memory.py` | [#49775](https://github.com/sgl-project/sglang/pull/49775) |
| `test/registered/hicache/test_qwen35_hicache.py` | [#34560](https://github.com/sgl-project/sglang/pull/34560), [#53774](https://github.com/sgl-project/sglang/pull/53774), [#53781](https://github.com/sgl-project/sglang/pull/53781) |
| `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` | [#23594](https://github.com/sgl-project/sglang/pull/23594), [#37210](https://github.com/sgl-project/sglang/pull/37210) |
| `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` | [#23594](https://github.com/sgl-project/sglang/pull/23594), [#37210](https://github.com/sgl-project/sglang/pull/37210) |
| `test/registered/npu/accuracy/qwen3_5_9b/test_npu_qwen3_5_9b_bf16_1p_gsm8k.py` | no retained PR matched this path |
| `test/registered/npu/basic_function/HiCache/mooncake/test_npu_qwen3_5_397b_w4a8_1p1d_16p_mooncake.py` | no retained PR matched this path |
| `test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py` | [#39047](https://github.com/sgl-project/sglang/pull/39047) |
| `test/registered/unit/layers/attention/test_flashinfer_multi_item_scoring.py` | [#46755](https://github.com/sgl-project/sglang/pull/46755) |
| `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` | [#39741](https://github.com/sgl-project/sglang/pull/39741), [#44702](https://github.com/sgl-project/sglang/pull/44702), [#56084](https://github.com/sgl-project/sglang/pull/56084), [#59086](https://github.com/sgl-project/sglang/pull/59086) |
| `test/registered/unit/models/test_qwen3_5_gdn_online_mxfp4_gate.py` | [#56410](https://github.com/sgl-project/sglang/pull/56410) |
| `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` | [#31220](https://github.com/sgl-project/sglang/pull/31220), [#44491](https://github.com/sgl-project/sglang/pull/44491), [#55842](https://github.com/sgl-project/sglang/pull/55842) |
| `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py` | [#39064](https://github.com/sgl-project/sglang/pull/39064), [#49775](https://github.com/sgl-project/sglang/pull/49775) |
| `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py` | [#23062](https://github.com/sgl-project/sglang/pull/23062), [#51579](https://github.com/sgl-project/sglang/pull/51579) |
| `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` | [#29753](https://github.com/sgl-project/sglang/pull/29753), [#34447](https://github.com/sgl-project/sglang/pull/34447), [#37471](https://github.com/sgl-project/sglang/pull/37471), [#55790](https://github.com/sgl-project/sglang/pull/55790) |
| `test/registered/xpu/llm_models/test_xpu_qwen3_5_35b_a3b.py` | no retained PR matched this path |
| `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` | [#33354](https://github.com/sgl-project/sglang/pull/33354), [#44017](https://github.com/sgl-project/sglang/pull/44017) |
| `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b_spec_decode.py` | [#44017](https://github.com/sgl-project/sglang/pull/44017) |

## PR Coverage Summary

- Git timeline checked through [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3) on 2026-12-26
- Git-traced PRs: 224
- Extra PRs preserved from existing docs: 44
- Total PRs in this document: 268
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-02-09 | [#18489](https://github.com/sgl-project/sglang/pull/18489) | merged | [MODEL] Adding Support for Qwen3.5 Models | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/configs/qwen3_5.py` |
| 2026-02-12 | [#18538](https://github.com/sgl-project/sglang/pull/18538) | merged | [Qwen3_5] Refactor `Qwen3_5ForCausalLMMTP` class implementation | `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-02-12 | [#18544](https://github.com/sgl-project/sglang/pull/18544) | merged | [Ascend]Support qwen3.5 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-02-15 | [#18860](https://github.com/sgl-project/sglang/pull/18860) | merged | update pre-commit config | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-02-18 | [#18926](https://github.com/sgl-project/sglang/pull/18926) | merged | feat: [Qwen3.5] Support block-wise FP8 quantization and model adaptation | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-02-19 | [#18937](https://github.com/sgl-project/sglang/pull/18937) | merged | [Qwen3.5] Enable nvfp4 checkpoint | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-02-25 | [#19070](https://github.com/sgl-project/sglang/pull/19070) | merged | fix(dense): fix Qwen3.5 dense model precision bug in TP_SIZE>1 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-02-26 | [#19220](https://github.com/sgl-project/sglang/pull/19220) | merged | [PCG] fix piecewise cuda graph for Qwen3.5 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-02-26 | [#19411](https://github.com/sgl-project/sglang/pull/19411) | merged | [Qwen3.5] Qwen3.5-27B inference repeat bug fix | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-04 | [#19391](https://github.com/sgl-project/sglang/pull/19391) | merged | [Qwen3.5] Enable MTP spec_v2 and add test for nvidia/Qwen3.5-397B-A17B-NVFP4 | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-03-06 | [#19906](https://github.com/sgl-project/sglang/pull/19906) | merged | Add Qwen3.5-397B-A17B nightly test (8-GPU) | `test/registered/8-gpu-models/test_qwen35.py` |
| 2026-03-07 | [#19670](https://github.com/sgl-project/sglang/pull/19670) | merged | [Qwen3.5] Support Qwen3.5 Pipeline Parallelism | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-09 | [#19767](https://github.com/sgl-project/sglang/pull/19767) | merged | Fix qwen3.5 mtp eplb related issues | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-03-12 | [#20386](https://github.com/sgl-project/sglang/pull/20386) | merged | perf(qwen3_5): replace einops rearrange with torch.flatten in GatedDe… | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-15 | [#20540](https://github.com/sgl-project/sglang/pull/20540) | merged | [CI]: Add CI For HiMambaRadixTree and qwen3.5 | `test/registered/4-gpu-models/test_qwen35_models.py`, `.github/workflows/pr-test.yml` |
| 2026-03-18 | [#19150](https://github.com/sgl-project/sglang/pull/19150) | merged | [NVIDIA] Integrate FlashInfer decode kernel (Blackwell) for Qwen3.5 | `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `test/registered/4-gpu-models/test_qwen35_models.py` |
| 2026-03-18 | [#19889](https://github.com/sgl-project/sglang/pull/19889) | merged | Use TRTLLM allreduce fusion for Qwen 3.5 | `python/sglang/srt/layers/layernorm.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py` |
| 2026-03-18 | [#19961](https://github.com/sgl-project/sglang/pull/19961) | merged | fix: change qwen 3.5 linear attention a_log to fp32 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-18 | [#17784](https://github.com/sgl-project/sglang/pull/17784) | merged | Upgrade transformers==5.3.0 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-20 | [#19321](https://github.com/sgl-project/sglang/pull/19321) | merged | [Qwen3-Next] Fuse Qwen3-Next GDN's qkvz_proj and ba_proj | `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/layers/linear.py` |
| 2026-03-21 | [#21070](https://github.com/sgl-project/sglang/pull/21070) | merged | [Qwen3.5] Fix broken pipeline parallelism layer splitting | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-21 | [#21081](https://github.com/sgl-project/sglang/pull/21081) | merged | Fix test_qwen35_models | `test/registered/4-gpu-models/test_qwen35_models.py` |
| 2026-03-23 | [#21019](https://github.com/sgl-project/sglang/pull/21019) | merged | [Qwen3.5] Fuse split/reshape/cat ops in GDN projection with Triton kernel | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-25 | [#21371](https://github.com/sgl-project/sglang/pull/21371) | merged | [CI] Fix TestQwen35WithHiCache | `test/registered/4-gpu-models/test_qwen35_hicache.py`, `test/registered/4-gpu-models/test_qwen35_models.py` |
| 2026-03-29 | [#21487](https://github.com/sgl-project/sglang/pull/21487) | merged | feat(ci): add GB300 nightly benchmark test suites | `python/sglang/test/accuracy_test_runner.py`, `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py` |
| 2026-03-30 | [#21234](https://github.com/sgl-project/sglang/pull/21234) | merged | [AMD] Support AMD MXFP4 Qwen3.5-397B-A17B model | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-30 | [#21448](https://github.com/sgl-project/sglang/pull/21448) | merged | [Fix] Fix Qwen3.5 MoE model loading and Mamba cache sharding in PP mode | `python/sglang/srt/models/qwen3_5.py` |
| 2026-03-31 | [#20864](https://github.com/sgl-project/sglang/pull/20864) | merged | [Perf]Remove H2D for Qwen3.5 SpecV2 | `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/speculative/eagle_info_v2.py` |
| 2026-04-01 | [#21347](https://github.com/sgl-project/sglang/pull/21347) | merged | [Bugfix] Fix PP tied embeddings weight loading for qwen3.5 4B dense model | `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-06 | [#21849](https://github.com/sgl-project/sglang/pull/21849) | merged | [VLM]: allow Qwen3.5 models for encoder disaggregation | `python/sglang/srt/multimodal/processors/qwen_vl.py`, `test/registered/distributed/test_epd_disaggregation.py`, `python/sglang/srt/disaggregation/encode_server.py` |
| 2026-04-07 | [#21669](https://github.com/sgl-project/sglang/pull/21669) | merged | [AMD] Add Qwen3.5-397B FP8 nightly perf benchmarks for MI30x and MI35x | `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py` |
| 2026-04-07 | [#22145](https://github.com/sgl-project/sglang/pull/22145) | merged | [Disagg][NIXL] Fix heterogeneous TP KV transfer for non-MLA models (same logic with mooncake, Step 1/2 for Qwen3.5 support) | `python/sglang/srt/disaggregation/nixl/conn.py` |
| 2026-04-07 | [#22240](https://github.com/sgl-project/sglang/pull/22240) | merged | [Disagg][NIXL] Support Mamba state slice transfer for heterogeneous TP (Step 2/2 for Qwen3.5) | `python/sglang/srt/disaggregation/nixl/conn.py` |
| 2026-04-08 | [#21692](https://github.com/sgl-project/sglang/pull/21692) | merged | [Bugfix] [NPU] Qwen3.5 with quantization fix | `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-09 | [#22358](https://github.com/sgl-project/sglang/pull/22358) | merged | Enable DFLASH support for additional model backends | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/kimi_k25.py`, `python/sglang/srt/models/qwen3_next.py` |
| 2026-04-09 | [#22399](https://github.com/sgl-project/sglang/pull/22399) | merged | [CI] Add GLM-5.1 nightly tests and update Qwen3.5 model | `test/registered/8-gpu-models/test_qwen35.py` |
| 2026-04-10 | [#22312](https://github.com/sgl-project/sglang/pull/22312) | merged | Make GDN support non-continuous B/A Tensor input to fix the accuracy regression of Qwen3.5-27B | `python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py`, `python/sglang/srt/layers/attention/fla/fused_gdn_gating.py`, `test/registered/attention/test_gdn_noncontiguous_stride.py` |
| 2026-04-15 | [#20736](https://github.com/sgl-project/sglang/pull/20736) | merged | [AMD] Enable share expert fusion with router experts for Qwen3.5 BF16 & FP8 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-16 | [#22948](https://github.com/sgl-project/sglang/pull/22948) | merged | [AMD] Qwen3.5 MXFP4 breaks after shared expert fusion is enabled | `python/sglang/srt/models/qwen2_moe.py` |
| 2026-04-17 | [#22913](https://github.com/sgl-project/sglang/pull/22913) | merged | test(4-gpu-b200): split test_qwen35_models.py + bump partitions 5→6 | `test/registered/4-gpu-models/test_qwen35_models.py`, `test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py`, `test/registered/4-gpu-models/test_qwen35_fp4_triton.py` |
| 2026-04-17 | [#23034](https://github.com/sgl-project/sglang/pull/23034) | merged | docs: fix links, add Qwen3.6, update Qwen3.5/GLM-5 docs | `docs_new/docs/advanced_features/separate_reasoning.mdx`, `docs_new/docs/advanced_features/tool_parser.mdx`, `docs_new/docs/advanced_features/dp_dpa_smg_guide.mdx` |
| 2026-04-18 | [#22431](https://github.com/sgl-project/sglang/pull/22431) | merged | Fix Qwen3.5 video processing when passing video_data in "processor_output" format | `python/sglang/srt/multimodal/processors/qwen_vl.py` |
| 2026-04-21 | [#22908](https://github.com/sgl-project/sglang/pull/22908) | merged | [AMD] Resolve Qwen3.5 MTP (speculative decoding) radix cache conflict. | `python/sglang/srt/server_args.py` |
| 2026-04-22 | [#22493](https://github.com/sgl-project/sglang/pull/22493) | merged | Add MambaPool kvcache offloading during retraction | `test/registered/unit/mem_cache/test_mamba_unittest.py`, `python/sglang/srt/mem_cache/memory_pool.py`, `python/sglang/srt/mem_cache/allocator.py` |
| 2026-04-22 | [#23467](https://github.com/sgl-project/sglang/pull/23467) | merged | fix: dot-boundary match in is_layer_skipped for FP8 modules_to_not_convert | `python/sglang/srt/layers/quantization/utils.py` |
| 2026-04-25 | [#23575](https://github.com/sgl-project/sglang/pull/23575) | merged | [AMD] fused qk gemma norm kernels to reduce four kernels | `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-26 | [#19484](https://github.com/sgl-project/sglang/pull/19484) | merged | [CPU] Add Qwen3.5 model optimization for CPU | `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-27 | [#20918](https://github.com/sgl-project/sglang/pull/20918) | merged | [NPU] Support MTP for Qwen3.5 | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-04-28 | [#23471](https://github.com/sgl-project/sglang/pull/23471) | merged | [Fix] NVFP4 qwen3.5 quant error fix by add packed_modules_mapping | `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-29 | [#23815](https://github.com/sgl-project/sglang/pull/23815) | merged | [NPU] Fix DeepEP LL dispatch BF16 flag and skip triton kernel on NPU for Qwen3.5 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-30 | [#23062](https://github.com/sgl-project/sglang/pull/23062) | merged | [bugfix]fix(qwen3_5): broadcast per-tensor scale in _make_packed_weight_loader for FP8 models | `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-04-30 | [#23594](https://github.com/sgl-project/sglang/pull/23594) | merged | LoRA support for qwen3.5 and nemotron3 | `python/sglang/srt/models/qwen3_5.py`, `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` |
| 2026-05-05 | [#23146](https://github.com/sgl-project/sglang/pull/23146) | merged | [AMD] Enable EAGLE speculative decoding for Qwen3.5 FP8 and MXFP4 models with aiter's unified attention | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-05-15 | [#24906](https://github.com/sgl-project/sglang/pull/24906) | merged | Support Qwen3.5 NVFP4 MTP DeepEP | `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` |
| 2026-05-18 | [#21668](https://github.com/sgl-project/sglang/pull/21668) | merged | [XPU] Enable qwen3.5 on XPU | `python/sglang/srt/layers/rotary_embedding/mrope.py`, `python/sglang/srt/layers/attention/fla/chunk.py`, `python/sglang/srt/layers/attention/fla/kda.py` |
| 2026-05-18 | [#25401](https://github.com/sgl-project/sglang/pull/25401) | merged | Add output_gate_type to Qwen3NextConfig and update models to utilize it | `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/configs/qwen3_next.py` |
| 2026-05-18 | [#22822](https://github.com/sgl-project/sglang/pull/22822) | merged | [Refactor] Refactor DeepEP dispatcher | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-05-19 | [#23331](https://github.com/sgl-project/sglang/pull/23331) | merged | [BugFix] Resolve adaptive speculative decoding conflicts for Qwen3.5 (hybrid GDN) | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-05-19 | [#25735](https://github.com/sgl-project/sglang/pull/25735) | merged | [NPU] [DOCS] Improved the usability of Ascend NPU documents | `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` |
| 2026-05-20 | [#23925](https://github.com/sgl-project/sglang/pull/23925) | merged | [NPU]use triton split_qkvgate_gemma_rmsnorm_rope for Qwen3.5 and Qwen3_next | `python/sglang/srt/models/qwen3_5.py` |
| 2026-05-23 | [#26069](https://github.com/sgl-project/sglang/pull/26069) | merged | [NPU]Ascend NPU Performance Profiling Guide and Ascend NPU Operator Development Guide | `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` |
| 2026-05-28 | [#26610](https://github.com/sgl-project/sglang/pull/26610) | merged | test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit) | `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py` |
| 2026-05-29 | [#26695](https://github.com/sgl-project/sglang/pull/26695) | merged | [docs] Qwen3.5 cookbook: multi-node, MTP TP overrides, dense mamba flag | `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-05-30 | [#26389](https://github.com/sgl-project/sglang/pull/26389) | merged | 【NPU】【bugfix】fix server error when mtp unquant | `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_next_mtp.py` |
| 2026-06-02 | [#25813](https://github.com/sgl-project/sglang/pull/25813) | merged | docs(cookbook): port popular model usage guides into cookbook pages | `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` |
| 2026-06-03 | [#27001](https://github.com/sgl-project/sglang/pull/27001) | merged | [AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests | `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` |
| 2026-06-04 | [#27296](https://github.com/sgl-project/sglang/pull/27296) | merged | Add --enable-symm-mem for Qwen3.5 | `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-06-05 | [#25885](https://github.com/sgl-project/sglang/pull/25885) | merged | [AMD] Support alt stream for Qwen3.5 on AMD platform | `python/sglang/srt/models/qwen3_5.py` |
| 2026-06-06 | [#27248](https://github.com/sgl-project/sglang/pull/27248) | merged | [Doc][CPU]Update Cookbook with Xeon support info | `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` |
| 2026-06-09 | [#27660](https://github.com/sgl-project/sglang/pull/27660) | merged | [AMD] Update amd qwen3.5 cookbook | `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-06-10 | [#23906](https://github.com/sgl-project/sglang/pull/23906) | merged | [Refactor] Cuda Graph Runner/Backend Refactor | `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` |
| 2026-06-10 | [#27656](https://github.com/sgl-project/sglang/pull/27656) | merged | [AMD][Perf] Fuse QK RMSNorm + gate extraction Triton kernel for Qwen3.5 on HIP | `python/sglang/srt/models/qwen3_5.py` |
| 2026-06-11 | [#27630](https://github.com/sgl-project/sglang/pull/27630) | merged | [AMD] Fuse sigmoid + mul attention output gate into single Triton kernel | `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py` |
| 2026-06-11 | [#27846](https://github.com/sgl-project/sglang/pull/27846) | merged | fix: per-sequence last-token embedding in EAGLE3/MTP draft for batched multimodal spec decoding | `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/llama_eagle3.py` |
| 2026-06-11 | [#27964](https://github.com/sgl-project/sglang/pull/27964) | merged | [Spec] Retire Spec V1 | `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py` |
| 2026-06-12 | [#23862](https://github.com/sgl-project/sglang/pull/23862) | merged | Fix --mem-fraction-static not accounting for EAGLE draft model KV cache | `python/sglang/srt/model_executor/model_runner.py`, `test/registered/unit/configs/test_model_config_shapes.py`, `python/sglang/srt/configs/model_config.py` |
| 2026-06-13 | [#26924](https://github.com/sgl-project/sglang/pull/26924) | merged | [4/N] Qwen3.5Opt: Overlap mamba verify update with draft extend | `python/sglang/srt/models/qwen3_5.py` |
| 2026-06-13 | [#27057](https://github.com/sgl-project/sglang/pull/27057) | merged | [AMD] move shared expert check function to quark | `python/sglang/srt/layers/quantization/quark/quark.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py` |
| 2026-06-13 | [#28129](https://github.com/sgl-project/sglang/pull/28129) | merged | [Spec] Remove deprecated EAGLE v1 DRAFT_EXTEND forward mode | `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/layers/attention/triton_backend.py` |
| 2026-06-14 | [#27869](https://github.com/sgl-project/sglang/pull/27869) | merged | Fix Qwen3.5 deterministic batch-invariant logprobs | `test/registered/attention/test_qwen35_deterministic.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py`, `python/sglang/srt/layers/attention/fla/layernorm_gated.py` |
| 2026-06-15 | [#27868](https://github.com/sgl-project/sglang/pull/27868) | merged | fix(qwen3.5): keep CUDA dual-stream overlap (regressed by #25885) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-06-16 | [#28293](https://github.com/sgl-project/sglang/pull/28293) | merged | [NPU] Add NPU fallback for fused Triton gating kernels | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py` |
| 2026-06-19 | [#28536](https://github.com/sgl-project/sglang/pull/28536) | merged | ci: run GB300 nightly suite in the standard Nvidia nightly workflow | `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_qwen35_fp8.py` |
| 2026-06-19 | [#28697](https://github.com/sgl-project/sglang/pull/28697) | merged | [docs] Add B300 cookbook deployment options | `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` |
| 2026-06-22 | [#27893](https://github.com/sgl-project/sglang/pull/27893) | merged | [NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU | `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` |
| 2026-06-24 | [#27870](https://github.com/sgl-project/sglang/pull/27870) | merged | [qwen3.5][XPU]Add XPU support for set_embed_and_head and fused QK RMSNorm kernel | `python/sglang/srt/models/qwen3_5.py` |
| 2026-06-25 | [#28103](https://github.com/sgl-project/sglang/pull/28103) | merged | Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test | `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_kimi_k25_nvfp4.py`, `.github/workflows/nightly-test-nvidia.yml` |
| 2026-06-25 | [#28320](https://github.com/sgl-project/sglang/pull/28320) | merged | Fused QK GemmaRMSNorm + RoPE + gate kernel for Qwen3.5 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-06-25 | [#29267](https://github.com/sgl-project/sglang/pull/29267) | merged | [CPU] add indices in chunk_gated_delta_rule | `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py`, `python/sglang/srt/model_executor/cpu_graph_runner.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py` |
| 2026-06-29 | [#29378](https://github.com/sgl-project/sglang/pull/29378) | merged | [CPU] enable fused_sigmoid_mul on CPU device | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-05 | [#30137](https://github.com/sgl-project/sglang/pull/30137) | merged | [refactor] Config resolution pipeline: full-stack review (10-PR series, review only) | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-07-06 | [#27906](https://github.com/sgl-project/sglang/pull/27906) | merged | [Model] Support Qwen3.6 ModelOpt mixed NVFP4 | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-07-07 | [#30216](https://github.com/sgl-project/sglang/pull/30216) | merged | [CPU] add fused_qk_gemma_norm and refactor norm kernel implementation | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-08 | [#30346](https://github.com/sgl-project/sglang/pull/30346) | merged | [refactor] Read resolved config from server_args fields; retire the flags mirror tier | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-07-08 | [#30348](https://github.com/sgl-project/sglang/pull/30348) | merged | [refactor] ctx.resources: named slots, stream leases, and workspace buffer leases | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-09 | [#30493](https://github.com/sgl-project/sglang/pull/30493) | merged | [refactor] Retire the legacy config accessor and the remaining process singletons | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-07-11 | [#30802](https://github.com/sgl-project/sglang/pull/30802) | merged | [refactor] Move MLP collective flags onto ForwardFlags | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-14 | [#30787](https://github.com/sgl-project/sglang/pull/30787) | merged | [Kernel] Migrate top-level srt/layers stray kernels to sglang.kernels (RFC #29630, Phase 2.5, 3/7) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-15 | [#31171](https://github.com/sgl-project/sglang/pull/31171) | merged | [CPU] add fused input proj for qwen3.5 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-15 | [#31258](https://github.com/sgl-project/sglang/pull/31258) | merged | [AMD] Update qwen3.5 cookbook | `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-07-15 | [#30795](https://github.com/sgl-project/sglang/pull/30795) | merged | [Kernel] Relocate vendored fla and mamba kernel trees to sglang.kernels (RFC #29630, Phase 2.5, 7/7) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-16 | [#31454](https://github.com/sgl-project/sglang/pull/31454) | merged | cookbook(qwen3.5): bump AMD ROCm docker images to v0.5.15.post1 | `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-07-17 | [#31174](https://github.com/sgl-project/sglang/pull/31174) | merged | fix: Qwen3.5-35B-A3B-AWQ w2_weight KeyError and related params for CPU | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-20 | [#31737](https://github.com/sgl-project/sglang/pull/31737) | merged | [AMD] Update qwen3.5 cookbook | `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-07-22 | [#24651](https://github.com/sgl-project/sglang/pull/24651) | merged | [AMD] Add fused all-reduce RMSNorm per-group quant for Qwen3.5 FP8 | `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py` |
| 2026-07-22 | [#31814](https://github.com/sgl-project/sglang/pull/31814) | merged | config: read resolved config via namespace accessors | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-07-22 | [#32045](https://github.com/sgl-project/sglang/pull/32045) | merged | [Kernel] Phase 4 batch-3: migrate tangled JIT subsystems + new groups into kernels.ops (RFC #29630) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-22 | [#32096](https://github.com/sgl-project/sglang/pull/32096) | merged | Fix get_server_args import lint error | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-22 | [#32100](https://github.com/sgl-project/sglang/pull/32100) | merged | Revert RuntimeContext config-namespace reads/roles (#31813–#31817) | `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-23 | [#32148](https://github.com/sgl-project/sglang/pull/32148) | merged | [Kernel] Classification cleanup: unify _jit_ naming, drop empty/model groups, add elementwise (RFC #29630) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-28 | [#32401](https://github.com/sgl-project/sglang/pull/32401) | merged | [Model] Support standalone text-only Qwen3.5 checkpoints | `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-07-29 | [#32022](https://github.com/sgl-project/sglang/pull/32022) | merged | fix(qwen3.5): restrict MoE weights to local PP layers | `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-30 | [#31220](https://github.com/sgl-project/sglang/pull/31220) | merged | Qwen3.5-MoE: support modelopt_fp4 checkpoints that quantize attention (+ load baked FP8 KV scales) | `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-07-31 | [#33013](https://github.com/sgl-project/sglang/pull/33013) | merged | config: read resolved config via namespace accessors | `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-06 | [#33772](https://github.com/sgl-project/sglang/pull/33772) | merged | [CI] Temporarily disable prefill cuda graph for qwen3.5 nightly test | `test/registered/8-gpu-models/test_qwen35.py` |
| 2026-08-06 | [#33115](https://github.com/sgl-project/sglang/pull/33115) | merged | [ModelOpt FP4] Support online MoE weight quantization | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-08-07 | [#32945](https://github.com/sgl-project/sglang/pull/32945) | merged | Qwen3.5 NVFP4 V2 | `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx` |
| 2026-08-08 | [#33889](https://github.com/sgl-project/sglang/pull/33889) | merged | moe: the shared-experts-fusion decision is a per-runner value the loader installs | `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-08-08 | [#32858](https://github.com/sgl-project/sglang/pull/32858) | merged | Fix DCP KV head mapping for GQA models | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-09 | [#22867](https://github.com/sgl-project/sglang/pull/22867) | merged | [feat] Add language_model_only parameter support for Qwen35 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-11 | [#34357](https://github.com/sgl-project/sglang/pull/34357) | merged | Update Qwen3.5 B200 NVFP4 MTP config | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-08-12 | [#34447](https://github.com/sgl-project/sglang/pull/34447) | merged | [Fix][Qwen]: fused shared-expert detection PP-safe protection | `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-13 | [#34421](https://github.com/sgl-project/sglang/pull/34421) | merged | [AMD][Perf] Fuse GatedDeltaNet QKVZBA split/reshape/cat into a single Triton kernel for Qwen3.5-architecture MoE on HIP | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-14 | [#34560](https://github.com/sgl-project/sglang/pull/34560) | merged | [Fix] Fix Qwen3.5 MTP startup with HiCache | `test/registered/hicache/test_qwen35_hicache.py`, `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` |
| 2026-08-15 | [#34771](https://github.com/sgl-project/sglang/pull/34771) | merged | [Spec] Wire DFLASH aux-hidden capture into the Qwen3.5 text-only wrapper | `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-08-16 | [#34474](https://github.com/sgl-project/sglang/pull/34474) | merged | [AMD] Qwen3.5: guard attn layers against empty DP-attention batch | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-18 | [#35194](https://github.com/sgl-project/sglang/pull/35194) | merged | Update Qwen3.5 H200 FP8 for AgentX HiCache MTP | `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-08-19 | [#35445](https://github.com/sgl-project/sglang/pull/35445) | merged | [AMD] cookbook: serve Qwen3.5 MXFP4 on MI355X with an fp8_e4m3 KV cache | `docs/src/snippets/autoregressive/qwen35-deployment.jsx` |
| 2026-08-19 | [#34859](https://github.com/sgl-project/sglang/pull/34859) | merged | Qwen3.8-27B Model Support | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-20 | [#35455](https://github.com/sgl-project/sglang/pull/35455) | merged | [Quant] Load compressed-tensors kv_cache_scheme scales | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-08-24 | [#33354](https://github.com/sgl-project/sglang/pull/33354) | merged | [XPU] Use a fused GDN kernel from sgl-kernel for Qwen3.5 | `python/sglang/srt/models/qwen3_5.py`, `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` |
| 2026-08-24 | [#35719](https://github.com/sgl-project/sglang/pull/35719) | merged | [AMD] Fix Qwen3.5 MTP dropping fused shared-expert weights | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-08-24 | [#35669](https://github.com/sgl-project/sglang/pull/35669) | merged | [CPU] Add check for fused_input_proj in TP=4 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-24 | [#35506](https://github.com/sgl-project/sglang/pull/35506) | merged | [CPU] Add graph register for fused_sigmoid_mul_cpu, fused_qk_gemma_rmsnorm | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-25 | [#36245](https://github.com/sgl-project/sglang/pull/36245) | merged | [AMD] cookbook: add HiCache host-DRAM KV tier for Qwen3.5 MXFP4 on MI355X | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-08-28 | [#35341](https://github.com/sgl-project/sglang/pull/35341) | merged | [AMD][Fix] Qwen3.5: make empty-batch guard tuple-aware on fused AR+quant path | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-29 | [#35758](https://github.com/sgl-project/sglang/pull/35758) | merged | qwen 3.8 rebase | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_text.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-08-30 | [#34446](https://github.com/sgl-project/sglang/pull/34446) | merged | [rotary] Fix the fused Qwen3.5 RoPE kernel discarding mrope height and width | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-31 | [#35805](https://github.com/sgl-project/sglang/pull/35805) | merged | [CPU] Fix weight missing issue in fused_input_proj_cpu for GPTQ INT4 for Qwen 3.5 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-08-31 | [#23474](https://github.com/sgl-project/sglang/pull/23474) | closed | [Bugfix] Try to fix --cpu-offload-gb on hybrid linear-attn models | `test/registered/unit/utils/test_offloader_tied_params.py`, `python/sglang/srt/utils/offloader.py` |
| 2026-09-01 | [#37360](https://github.com/sgl-project/sglang/pull/37360) | merged | docs(cookbook): enable FlashInfer GDN for Qwen3.5 B200 | `docs/src/snippets/autoregressive/qwen35-deployment.jsx` |
| 2026-09-01 | [#35120](https://github.com/sgl-project/sglang/pull/35120) | merged | [FlashInfer v0.6.18] add FlashInfer CuTe DSL NVFP4 W4A16 mode | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-02 | [#37471](https://github.com/sgl-project/sglang/pull/37471) | merged | [Bugfix] Load Qwen3.5 MTP embedding under PP | `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` |
| 2026-09-03 | [#37193](https://github.com/sgl-project/sglang/pull/37193) | merged | Xpu/weekly simple model enablement 2026 08 30 | `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-09-04 | [#36267](https://github.com/sgl-project/sglang/pull/36267) | merged | [Performance] Optimize Qwen3.5 GDN prefill projection layouts | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-08 | [#38374](https://github.com/sgl-project/sglang/pull/38374) | merged | docs(cookbook): Qwen3.5 FP8 on B200/B300 — trtllm-gen MoE + symm mem | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-09-08 | [#37500](https://github.com/sgl-project/sglang/pull/37500) | merged | support qwen 3.8 flash next | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-10 | [#33922](https://github.com/sgl-project/sglang/pull/33922) | merged | Fix Qwen3.5 GDN multi-item scoring | `test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` |
| 2026-09-12 | [#39104](https://github.com/sgl-project/sglang/pull/39104) | merged | [AMD] Update MI355X MXFP4 HiCache defaults and quick-reduce quantization for Qwen3.5 cookbook | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-09-13 | [#39126](https://github.com/sgl-project/sglang/pull/39126) | merged | [Qwen3.8] Enable NVIDIA NVFP4 on DGX Spark with file-backed PLE and PDL router fix | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-09-14 | [#39047](https://github.com/sgl-project/sglang/pull/39047) | merged | [NPU] Remove temperature/top_p from Qwen3.5-397B-A17B perf test | `test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py` |
| 2026-09-14 | [#39358](https://github.com/sgl-project/sglang/pull/39358) | merged | [AMD] Align Qwen3.5 MI355X cookbook with AttnFP8-V2 and HiCache direct / page_first_direct | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-09-16 | [#39572](https://github.com/sgl-project/sglang/pull/39572) | merged | [AMD] Align Qwen3.5 MI355X HiCache cookbook with kernel / page_first | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-09-17 | [#38878](https://github.com/sgl-project/sglang/pull/38878) | merged | [AMD] Load fused shared experts for Qwen4-Exp and Qwen3.5 MTP | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-09-19 | [#40068](https://github.com/sgl-project/sglang/pull/40068) | merged | Read process groups through the runtime context | `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-09-21 | [#39986](https://github.com/sgl-project/sglang/pull/39986) | merged | [AMD] Use Triton softmax routing for Qwen3.5 on gfx950 | `test/registered/amd/test_qwen35_moe_softmax_topk.py`, `python/sglang/srt/layers/moe/topk.py` |
| 2026-09-22 | [#39902](https://github.com/sgl-project/sglang/pull/39902) | merged | [AMD] Pack Qwen3.5 GDN input projections on ROCm | `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`, `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` |
| 2026-09-22 | [#40770](https://github.com/sgl-project/sglang/pull/40770) | merged | Add GB200/GB300 hardware to Qwen3.5 | `docs/src/snippets/autoregressive/qwen35-deployment.jsx` |
| 2026-09-23 | [#35958](https://github.com/sgl-project/sglang/pull/35958) | merged | [npu] decoding procedure optimization on qwen3.5/3.6 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-23 | [#28417](https://github.com/sgl-project/sglang/pull/28417) | merged | [NPU] Enable piecewise CUDA graph support on NPU | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-23 | [#40895](https://github.com/sgl-project/sglang/pull/40895) | merged | Revert " [NPU] Enable piecewise CUDA graph support on NPU" | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-24 | [#40754](https://github.com/sgl-project/sglang/pull/40754) | merged | [AMD] Critical fix enabling Qwen3.8 FP8: restore dropped fused shared-expert weights | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-24 | [#39816](https://github.com/sgl-project/sglang/pull/39816) | merged | Refactor the Cute-DSL AR fusion to support DeepseekV2 archs (GLM-5.3, etc.) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-24 | [#41079](https://github.com/sgl-project/sglang/pull/41079) | merged | [Fix] Complete the deferred FFN all-reduce before a pipeline-parallel send | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-24 | [#41080](https://github.com/sgl-project/sglang/pull/41080) | merged | [Fix] Complete the deferred FFN all-reduce before deepstack addition and aux hidden-state capture | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-24 | [#41081](https://github.com/sgl-project/sglang/pull/41081) | merged | [Refactor] Pass each layer stack's output through a communicator exit | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-25 | [#39064](https://github.com/sgl-project/sglang/pull/39064) | merged | [ROCm][Bugfix] Keep quantization for mixed Quark Qwen3.5 MTP checkpoints | `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-09-25 | [#41198](https://github.com/sgl-project/sglang/pull/41198) | merged | [Refactor] Move Step-3.5, GLM5-Next, Dots3, MiniMax-M3 and Qwen3.5 onto ffn_exit | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-25 | [#41196](https://github.com/sgl-project/sglang/pull/41196) | merged | [Refactor] Carry a deferred FFN all-reduce as UnreducedOutput and complete it in the next layer without the fused kernel | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-25 | [#41199](https://github.com/sgl-project/sglang/pull/41199) | merged | [Refactor] Take a layer's last-layer fact from its scatter-mode plan | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-27 | [#41431](https://github.com/sgl-project/sglang/pull/41431) | merged | [Refactor] Move CuTe DSL-fused layers onto the declared boundaries and FFN-exit kernel entries | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-27 | [#41442](https://github.com/sgl-project/sglang/pull/41442) | merged | [Refactor] Give a layer its CuTe DSL kernels at construction instead of a subclass | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-27 | [#41443](https://github.com/sgl-project/sglang/pull/41443) | merged | [Refactor] Replace LayerScatterModes with LayerFacts and remove ScatterMode | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41547](https://github.com/sgl-project/sglang/pull/41547) | merged | [Refactor] Group communicator fusion and CP adapters | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41548](https://github.com/sgl-project/sglang/pull/41548) | merged | [Refactor] Centralize decoder output access | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41549](https://github.com/sgl-project/sglang/pull/41549) | merged | [Refactor] Carry residual state across stage boundaries | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41550](https://github.com/sgl-project/sglang/pull/41550) | merged | [Refactor] Capture auxiliary states at residual reads | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41551](https://github.com/sgl-project/sglang/pull/41551) | merged | [Refactor] Select reduction fusion at the consumer | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41553](https://github.com/sgl-project/sglang/pull/41553) | merged | [Refactor] Migrate specialized decoder and overlap boundaries | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41554](https://github.com/sgl-project/sglang/pull/41554) | merged | [Refactor] Retire the layer facade and simplify boundary internals | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-29 | [#41555](https://github.com/sgl-project/sglang/pull/41555) | merged | [Refactor] Rename the module to layer_boundary | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-30 | [#41154](https://github.com/sgl-project/sglang/pull/41154) | merged | fix(spec): enable Qwen3.5 EAGLE3 capture and streaming overlap | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-30 | [#41849](https://github.com/sgl-project/sglang/pull/41849) | merged | [Docs] Add MI355X FP8 agentic recipe to the Qwen3.5 cookbook | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-09-30 | [#41750](https://github.com/sgl-project/sglang/pull/41750) | merged | [Refactor] Rename layer boundary protocols, contracts and helpers | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-30 | [#41816](https://github.com/sgl-project/sglang/pull/41816) | merged | [Refactor] Add make_pp_layers so models stop handing their PP position down | `python/sglang/srt/models/qwen3_5.py` |
| 2026-09-30 | [#41812](https://github.com/sgl-project/sglang/pull/41812) | merged | [Refactor] Drop model placement attributes and parameters nothing reads | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-10-02 | [#42002](https://github.com/sgl-project/sglang/pull/42002) | merged | [Spec] Fix Qwen3.5 text model EAGLE3/DFLASH aux-layer capture | `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-10-03 | [#42183](https://github.com/sgl-project/sglang/pull/42183) | merged | [Feature] Serve pplx-decider decision checkpoints on /v1/systemone | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-03 | [#42301](https://github.com/sgl-project/sglang/pull/42301) | merged | [Refactor] Let stage boundaries complete every stage-output sum | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-04 | [#42478](https://github.com/sgl-project/sglang/pull/42478) | merged | [Refactor] Build the Qwen4 experimental decoders from stage boundaries | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-07 | [#42587](https://github.com/sgl-project/sglang/pull/42587) | merged | [Refactor] Select parallel groups for remaining model projections | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-07 | [#42588](https://github.com/sgl-project/sglang/pull/42588) | merged | [Refactor] Retain process groups in parallel linear layers | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-08 | [#42645](https://github.com/sgl-project/sglang/pull/42645) | merged | [Feature] Serve pplx-decider-v1.1 and update the pplx-decider cookbooks | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-08 | [#41134](https://github.com/sgl-project/sglang/pull/41134) | merged | [AMD] Small-M W8A8 FP8 projection GEMM for Qwen3.5 AttnFP8 on gfx950 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-08 | [#39723](https://github.com/sgl-project/sglang/pull/39723) | merged | [Qwen3.8 CP 3/4] Collocated prefill CP integration | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-09 | [#43083](https://github.com/sgl-project/sglang/pull/43083) | merged | [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1 | `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-10-09 | [#42721](https://github.com/sgl-project/sglang/pull/42721) | merged | [Model] Support Clef and Clef-Flash decision models on /v1/systemone | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-10 | [#43460](https://github.com/sgl-project/sglang/pull/43460) | merged | [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-11 | [#43037](https://github.com/sgl-project/sglang/pull/43037) | merged | [Spec] Allow Qwen3.5 backends to opt into packed target verification | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-15 | [#29753](https://github.com/sgl-project/sglang/pull/29753) | merged | [NPU] [Bugfix] Fix rope sin cos pre-calculation for Qwen3.5 during Pipeline Parallelism | `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-16 | [#44712](https://github.com/sgl-project/sglang/pull/44712) | merged | [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.5 and DeepSeek-V4.1-Flash GB300 | `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` |
| 2026-10-19 | [#34535](https://github.com/sgl-project/sglang/pull/34535) | merged | [Fix] hybrid-SSM: DP attention failures at low concurrency | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-21 | [#32745](https://github.com/sgl-project/sglang/pull/32745) | merged | [Fix] [NPU] qwen3.5: Fix dense serving on Ascend 950 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-10-23 | [#46017](https://github.com/sgl-project/sglang/pull/46017) | merged | [Doc] cookbook: Qwen3.5 MI355X FP8 agentic uses HiCache write_through on the v0.5.22 image | `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx` |
| 2026-10-23 | [#46032](https://github.com/sgl-project/sglang/pull/46032) | merged | [Doc] cookbook: Qwen3.5 MI355X FP8 agentic adds scheduler/tokenizer tuning from the InferenceX recipe | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-10-27 | [#43839](https://github.com/sgl-project/sglang/pull/43839) | merged | [Perf] [AMD] qwen3_5: Quantize the BF16 GDN projections to MXFP4 online | `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_online_mxfp4.py` |
| 2026-10-28 | [#46757](https://github.com/sgl-project/sglang/pull/46757) | merged | [Doc] [AMD] cookbook: Add the Qwen3.5 MI355X FP8 agentic recipe covering the GPU-resident and HiCache bands | `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-10-30 | [#44302](https://github.com/sgl-project/sglang/pull/44302) | merged | [Perf] [AMD] Qwen3.8: Enable fused GDN packing for ratio-3 heads | `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-03 | [#47990](https://github.com/sgl-project/sglang/pull/47990) | merged | [Refactor] imports: Import names from where they are defined; remove re-export shims | `python/sglang/srt/models/qwen3_5.py`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_397b.mdx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-11-05 | [#44491](https://github.com/sgl-project/sglang/pull/44491) | merged | [Perf] qwen3: Fuse SiLU*mul with the NVFP4 quantization of down_proj in Qwen2MLP | `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-06 | [#48758](https://github.com/sgl-project/sglang/pull/48758) | merged | [Refactor] utils: Move domain-dependent modules out of `srt.utils` | `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-11-06 | [#48399](https://github.com/sgl-project/sglang/pull/48399) | merged | [Refactor] env: Dispatch on the GPU architecture instead of env vars that restate it | `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-07 | [#47695](https://github.com/sgl-project/sglang/pull/47695) | merged | [Feat] [AMD] quark: Quark int4 W4A16 on ROCm, and gfx1151 kernels for Strix Halo decode and prefill | `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-09 | [#47899](https://github.com/sgl-project/sglang/pull/47899) | merged | [Fix] qwen3.5: Keep CPU-offloaded GDN input projections separate | `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` |
| 2026-11-10 | [#48126](https://github.com/sgl-project/sglang/pull/48126) | merged | [Feat] [NPU] attention: Support Modelslim GQA mxfp8 kvcache for 950 NPU | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-11-11 | [#49534](https://github.com/sgl-project/sglang/pull/49534) | merged | [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX Qwen3.5 MXFP4 MTP curve on MI35x | `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py` |
| 2026-11-12 | [#44017](https://github.com/sgl-project/sglang/pull/44017) | merged | [Feat] [XPU] GDN: support speculative decoding | `python/sglang/srt/models/qwen3_5.py`, `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b_spec_decode.py`, `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` |
| 2026-11-13 | [#49775](https://github.com/sgl-project/sglang/pull/49775) | merged | [Fix] mem_cache: Size a fused draft's KV region in the dtype the draft resolves | `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/e2e/models/test_qwen35_fp4_mtp_unified_memory.py` |
| 2026-11-14 | [#34353](https://github.com/sgl-project/sglang/pull/34353) | merged | [Fix] [NPU] modelslime: Fix NEXTN startup and mamba scatter UB overflow | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-11-16 | [#39741](https://github.com/sgl-project/sglang/pull/39741) | merged | [Fix] quantization: Determine Qwen3.5 GDN dense vs. GPTQ init from checkpoint precision and dynamic exclusions (#38854) | `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-16 | [#50402](https://github.com/sgl-project/sglang/pull/50402) | merged | [Doc] [AMD] cookbook: Add the Qwen3.5 MI300X FP8 agentic recipe | `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-11-17 | [#41683](https://github.com/sgl-project/sglang/pull/41683) | merged | [Perf] [AMD] qwen3_5: use strided GDN prefill projection views on HIP | `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-18 | [#51152](https://github.com/sgl-project/sglang/pull/51152) | merged | [Doc] [AMD] cookbook: Qwen3.5 MI355X FP8 agentic sets SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 on the v0.5.23 image | `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx` |
| 2026-11-19 | [#49790](https://github.com/sgl-project/sglang/pull/49790) | merged | [Fix] [NPU] qwen3_5_mtp: adapt mtp.fc quantization as ReplicatedLinear | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-11-20 | [#49995](https://github.com/sgl-project/sglang/pull/49995) | merged | [Refactor] [NPU] operators: Migrate sgl-kernel-npu calls to public operators entry points | `python/sglang/srt/models/qwen3_5.py` |
| 2026-11-24 | [#52609](https://github.com/sgl-project/sglang/pull/52609) | merged | [Doc] cookbook: Document FP32 state for Qwen3.5-122B FP8 on two H200s | `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-11-26 | [#53253](https://github.com/sgl-project/sglang/pull/53253) | merged | [Doc] cookbook: Add Qwen3.5 GB300 PP2 AgentX deployments / 补充 Qwen3.5 GB300 PP2 AgentX 部署 | `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` |
| 2026-11-26 | [#53280](https://github.com/sgl-project/sglang/pull/53280) | merged | [Doc] cookbook: Pin the Qwen3.5 H200 AgentX lanes of InferenceX #5236 to its measured run | `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` |
| 2026-11-28 | [#53781](https://github.com/sgl-project/sglang/pull/53781) | merged | [CI] hicache: Set Qwen3.5 file-backend page size explicitly | `test/registered/hicache/test_qwen35_hicache.py` |
| 2026-11-29 | [#53774](https://github.com/sgl-project/sglang/pull/53774) | merged | [Test] hicache: Migrate Qwen3.5 accuracy evaluation to sgl-eval | `test/registered/hicache/test_qwen35_hicache.py` |
| 2026-12-03 | [#50024](https://github.com/sgl-project/sglang/pull/50024) | merged | [Perf] [AMD] Qwen3.8-Flash-Next: Pack the FP8 GDN input projections on ROCm | `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` |
| 2026-12-03 | [#54331](https://github.com/sgl-project/sglang/pull/54331) | merged | [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-03 | [#55051](https://github.com/sgl-project/sglang/pull/55051) | merged | [Refactor] attention: Resolve linear-attention kernels once per model | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-03 | [#55052](https://github.com/sgl-project/sglang/pull/55052) | merged | [Refactor] moe: Resolve MoE backends and the shared-expert layout once per model | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-05 | [#54380](https://github.com/sgl-project/sglang/pull/54380) | merged | [CI] [AMD] nightly-benchmark: Add a daily fixed-length serving benchmark for Qwen3.5 on MI35x | `test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py`, `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py` |
| 2026-12-06 | [#55790](https://github.com/sgl-project/sglang/pull/55790) | merged | [Refactor] qwen: Decide shared-expert fusion once per model | `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-12-06 | [#55787](https://github.com/sgl-project/sglang/pull/55787) | merged | [Refactor] model-execution: Bind each model's quantization method in its model scope | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-12-07 | [#55842](https://github.com/sgl-project/sglang/pull/55842) | merged | [Refactor] layers: Move shared helpers out of model modules to their owners | `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-07 | [#55847](https://github.com/sgl-project/sglang/pull/55847) | merged | [Refactor] aiter: Decide whether AITER is on in one use_aiter() helper | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-07 | [#51579](https://github.com/sgl-project/sglang/pull/51579) | merged | [Fix] qwen3_5: Map fused expert scale tensors in the VL MoE loader | `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-07 | [#54135](https://github.com/sgl-project/sglang/pull/54135) | merged | [Doc] [Ascend] cookbook: Add Atlas A3 deployment for Qwen3.5 | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-12-07 | [#55977](https://github.com/sgl-project/sglang/pull/55977) | merged | [Doc] [NPU] docs: pdate npu cookbook about qwen3.5 and mimo v2.5 pro | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-12-07 | [#46755](https://github.com/sgl-project/sglang/pull/46755) | merged | [Fix] attention: Synchronize Qwen3.5 text MIS MRoPE positions | `test/registered/unit/layers/attention/test_flashinfer_multi_item_scoring.py`, `python/sglang/srt/layers/attention/flashinfer_backend.py` |
| 2026-12-07 | [#55674](https://github.com/sgl-project/sglang/pull/55674) | merged | [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` |
| 2026-12-08 | [#56161](https://github.com/sgl-project/sglang/pull/56161) | merged | [Doc] [NPU] cookbook: add Qwen3.5 dense Atlas A3 recipes | `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` |
| 2026-12-09 | [#55848](https://github.com/sgl-project/sglang/pull/55848) | merged | [CI] [AMD] nightly: Drop the MI35x Qwen3.5 FP8 perf step covered by the fixed-length bench | `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` |
| 2026-12-09 | [#55193](https://github.com/sgl-project/sglang/pull/55193) | merged | [Perf] [AMD] qwen4-exp: Qwen4 Day0-4 Pack the BF16 GDN input projections and take tuned row-major small-M GEMMs on gfx950 | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-09 | [#55785](https://github.com/sgl-project/sglang/pull/55785) | merged | [Chore] model-execution: Trim redundant comments and tests | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-11 | [#44702](https://github.com/sgl-project/sglang/pull/44702) | merged | [Feat] model-loader: Add model-aware checkpoint shard selection for Qwen MTP | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` |
| 2026-12-11 | [#56813](https://github.com/sgl-project/sglang/pull/56813) | merged | [CI] [AMD] qwen3.5: Expect BF16 GDN in_proj packing for qwen4_exp on ROCm | `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` |
| 2026-12-15 | [#35441](https://github.com/sgl-project/sglang/pull/35441) | merged | [Feat] [Intel] quantization: Support AutoRound MXFP exports and loader for XPU | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-15 | [#44364](https://github.com/sgl-project/sglang/pull/44364) | merged | [Fix] [NPU] qwen3.5: :bug: Support ModelSlim mixed gate/up precision | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-16 | [#51581](https://github.com/sgl-project/sglang/pull/51581) | merged | [Perf] moe: Load fused expert tensors in one copy | `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-12-16 | [#50772](https://github.com/sgl-project/sglang/pull/50772) | merged | [Fix] models: Load Qwen3.5 text checkpoints with a VL prefix and skip RoPE-free layers in the Transformers backend | `python/sglang/srt/models/qwen3_5_text.py` |
| 2026-12-16 | [#56410](https://github.com/sgl-project/sglang/pull/56410) | merged | [Fix] [AMD] qwen3_5: Apply online MXFP4 GDN only to quantized checkpoints | `test/registered/unit/models/test_qwen3_5_gdn_online_mxfp4_gate.py`, `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-18 | [#45529](https://github.com/sgl-project/sglang/pull/45529) | merged | [Perf] [AMD] qwen3.5: Fuse self-attn prepare on gfx950 (norm+RoPE+gate) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/configs/qwen3_5.py` |
| 2026-12-21 | [#59333](https://github.com/sgl-project/sglang/pull/59333) | merged | [Perf] pd-decode: Skip unused vision tower and VLM cache reservation on pure PD decode | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-21 | [#59852](https://github.com/sgl-project/sglang/pull/59852) | merged | [Feat] ora: Support Amazon-FAR Ora (Real-time Omni Action Model) | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-21 | [#57450](https://github.com/sgl-project/sglang/pull/57450) | merged | [Fix] qwen3.5: resolve Mamba cache strategy before attention defaults | `python/sglang/srt/arg_groups/model_overrides/qwen3_5.py` |
| 2026-12-23 | [#60336](https://github.com/sgl-project/sglang/pull/60336) | merged | [Fix] qwen: Pass M-RoPE positions in multimodal Qwen 3.5 and Qwen 4 MTP | `python/sglang/srt/models/qwen3_5_mtp.py` |
| 2026-12-24 | [#57340](https://github.com/sgl-project/sglang/pull/57340) | merged | [Fix] qwen3_5: Use z.shape[0] instead of len(z) in GatedDeltaNet | `python/sglang/srt/models/qwen3_5.py` |
| 2026-12-24 | [#60271](https://github.com/sgl-project/sglang/pull/60271) | merged | [Refactor] env: Remove redundant runtime switches and unused private arguments | `python/sglang/srt/models/qwen3_5.py`, `test/registered/cpu/test_qwen35_35b_fp8.py` |

## Per-PR Diff Audit Cards

### PR #18489 - [MODEL] Adding Support for Qwen3.5 Models

- Link: https://github.com/sgl-project/sglang/pull/18489
- Status/date: merged / 2026-02-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/qwen3_5.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `27c447653d9c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 17 files, +1923/-9, 2159 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[MODEL] Adding Support for Qwen3.5 Models"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/configs/qwen3_5.py`; technical summary: Covers "[MODEL] Adding Support for Qwen3.5 Models"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/configs/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` added +1310/-0 (1310 lines); hunks: -0,0 +1,1310; symbols: Qwen3_5GatedDeltaNet, __init__, fix_query_key_value_ordering, forward, touching `Qwen3_5GatedDeltaNet, __init__, fix_query_key_value_ordering`; `python/sglang/srt/models/qwen3_5_mtp.py` added +415/-0 (415 lines); hunks: -0,0 +1,415; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward, touching `Qwen3_5MultiTokenPredictor, __init__, embed_input_ids`; `python/sglang/srt/configs/qwen3_5.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: Qwen3_5VisionConfig, Qwen3_5TextConfig, __init__, Qwen3_5Config, touching `Qwen3_5VisionConfig, Qwen3_5TextConfig, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` added +1310/-0 (1310 lines); hunks: -0,0 +1,1310; symbols: Qwen3_5GatedDeltaNet, __init__, fix_query_key_value_ordering, forward
  - `python/sglang/srt/models/qwen3_5_mtp.py` added +415/-0 (415 lines); hunks: -0,0 +1,415; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward
  - `python/sglang/srt/configs/qwen3_5.py` added +113/-0 (113 lines); hunks: -0,0 +1,113; symbols: Qwen3_5VisionConfig, Qwen3_5TextConfig, __init__, Qwen3_5Config
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -0,0 +1,1310 @@
+# Copyright 2025 Qwen Team
+# Copyright 2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -0,0 +1,415 @@
+# Copyright 2023-2024 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/configs/qwen3_5.py
@@ -0,0 +1,113 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` added +1310/-0; `python/sglang/srt/models/qwen3_5_mtp.py` added +415/-0; `python/sglang/srt/configs/qwen3_5.py` added +113/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/__init__.py`, `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/configs/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18538 - [Qwen3_5] Refactor `Qwen3_5ForCausalLMMTP` class implementation

- Link: https://github.com/sgl-project/sglang/pull/18538
- Status/date: merged / 2026-02-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `4ed2548427a0`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +62/-118, 275 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3_5] Refactor `Qwen3_5ForCausalLMMTP` class implementation"; model line: Qwen3.5; category: model implementation change; main diff: `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Qwen3_5] Refactor `Qwen3_5ForCausalLMMTP` class implementation"; the main implementation surface is `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_mtp.py` modified +44/-112 (156 lines); hunks: -24,114 +24,15; -140,7 +41,7 @@ def __init__(; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward, touching `Qwen3_5MultiTokenPredictor, __init__, embed_input_ids`; `python/sglang/srt/models/qwen3_5.py` modified +18/-6 (24 lines); hunks: -330,6 +330,9 @@ def __init__(; -338,15 +341,18 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +44/-112 (156 lines); hunks: -24,114 +24,15; -140,7 +41,7 @@ def __init__(; symbols: Qwen3_5MultiTokenPredictor, __init__, embed_input_ids, forward
  - `python/sglang/srt/models/qwen3_5.py` modified +18/-6 (24 lines); hunks: -330,6 +330,9 @@ def __init__(; -338,15 +341,18 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -24,114 +24,15 @@
-from sglang.srt.layers.vocab_parallel_embedding import (
-    ParallelLMHead,
-    VocabParallelEmbedding,
-)
+from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
-from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer
diff -- python/sglang/srt/models/qwen3_5.py
@@ -330,6 +330,9 @@ def __init__(
+            is_layer_sparse = True
+            is_previous_layer_sparse = True
+            is_next_layer_sparse = True
@@ -338,15 +341,18 @@ def __init__(
+            is_layer_sparse = False
+            is_previous_layer_sparse = False
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +44/-112; `python/sglang/srt/models/qwen3_5.py` modified +18/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18544 - [Ascend]Support qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/18544
- Status/date: merged / 2026-02-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `1edc69be0854`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +23/-4, 75 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Ascend]Support qwen3.5"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Ascend]Support qwen3.5"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +12/-2 (14 lines); hunks: -34,6 +34,7; -328,15 +329,15 @@ def __init__(; symbols: __init__, load_fused_expert_weights, get_model_config_for_expert_location, touching `__init__, load_fused_expert_weights, get_model_config_for_expert_location`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +12/-2 (14 lines); hunks: -34,6 +34,7; -328,15 +329,15 @@ def __init__(; symbols: __init__, load_fused_expert_weights, get_model_config_for_expert_location
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -34,6 +34,7 @@
+from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
@@ -328,15 +329,15 @@ def __init__(
-                prefix=add_prefix("mlp", prefix.replace(".self_attn", "")),
+                prefix=add_prefix("mlp", prefix.replace(".linear_attn", "")),
-                prefix=add_prefix("mlp", prefix.replace(".self_attn", "")),
+                prefix=add_prefix("mlp", prefix.replace(".linear_attn", "")),
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +12/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/quantization/modelslim/modelslim.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18860 - update pre-commit config

- Link: https://github.com/sgl-project/sglang/pull/18860
- Status/date: merged / 2026-02-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `07a24f1a3846`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 135 files, +239/-198, 1632 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -13,6 +13,7; `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-0 (1 lines); hunks: -13,6 +13,7.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -13,6 +13,7
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-0 (1 lines); hunks: -13,6 +13,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -13,6 +13,7 @@
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -13,6 +13,7 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-0; `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18926 - feat: [Qwen3.5] Support block-wise FP8 quantization and model adaptation

- Link: https://github.com/sgl-project/sglang/pull/18926
- Status/date: merged / 2026-02-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `fa5698d79164`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +57/-12, 131 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "feat: [Qwen3.5] Support block-wise FP8 quantization and model adaptation"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5_mtp.py`; technical summary: Covers "feat: [Qwen3.5] Support block-wise FP8 quantization and model adaptation"; the main implementation surface is `python/sglang/srt/models/qwen3_5_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-6 (7 lines); hunks: -64,7 +64,7 @@ def __init__(; -214,16 +214,11 @@ def load_fused_expert_weights(; symbols: __init__, load_fused_expert_weights, touching `__init__, load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-6 (7 lines); hunks: -64,7 +64,7 @@ def __init__(; -214,16 +214,11 @@ def load_fused_expert_weights(; symbols: __init__, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -64,7 +64,7 @@ def __init__(
-            prefix=add_prefix("model", prefix),
+            prefix=add_prefix("mtp", prefix),
@@ -214,16 +214,11 @@ def load_fused_expert_weights(
-            # Some checkpoints use model.language_model.mtp.* prefix
-            if "language_model" in name:
-                name = name.replace(r"model.language_model.", r"model.")
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/linear.py`, `python/sglang/srt/layers/quantization/fp8.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #18937 - [Qwen3.5] Enable nvfp4 checkpoint

- Link: https://github.com/sgl-project/sglang/pull/18937
- Status/date: merged / 2026-02-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `bba2fc49a170`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +26/-8, 98 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3.5] Enable nvfp4 checkpoint"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; technical summary: Covers "[Qwen3.5] Enable nvfp4 checkpoint"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +19/-7 (26 lines); hunks: -318,8 +318,14 @@ def __init__(; -458,13 +464,19 @@ def __init__(; symbols: __init__, load_weights, load_fused_expert_weights, touching `__init__, load_weights, load_fused_expert_weights`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +4/-0 (4 lines); hunks: -48,6 +48,10 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +19/-7 (26 lines); hunks: -318,8 +318,14 @@ def __init__(; -458,13 +464,19 @@ def __init__(; symbols: __init__, load_weights, load_fused_expert_weights
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +4/-0 (4 lines); hunks: -48,6 +48,10 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -318,8 +318,14 @@ def __init__(
+        linear_attn_quant_config = (
+            None
+            if quant_config and quant_config.get_name() == "modelopt_fp4"
+            else quant_config
+        )
-            config, layer_id, quant_config, alt_stream, prefix
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -48,6 +48,10 @@ def __init__(
+        # The MTP model is unquantized in the nvfp4 checkpoint.
+        if quant_config and quant_config.get_name() == "modelopt_fp4":
+            quant_config = None
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +19/-7; `python/sglang/srt/models/qwen3_5_mtp.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/rotary_embedding.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19070 - fix(dense): fix Qwen3.5 dense model precision bug in TP_SIZE>1

- Link: https://github.com/sgl-project/sglang/pull/19070
- Status/date: merged / 2026-02-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `d38c0e537d95`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +32/-6, 56 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(dense): fix Qwen3.5 dense model precision bug in TP_SIZE>1"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "fix(dense): fix Qwen3.5 dense model precision bug in TP_SIZE>1"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +32/-6 (38 lines); hunks: -400,11 +400,24 @@ def forward(; -633,11 +646,24 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +32/-6 (38 lines); hunks: -400,11 +400,24 @@ def forward(; -633,11 +646,24 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -400,11 +400,24 @@ def forward(
-        hidden_states = self.mlp(hidden_states, forward_batch, use_reduce_scatter)
-        hidden_states, residual = self.layer_communicator.postprocess_layer(
-            hidden_states, residual, forward_batch
+        should_allreduce_fusion = (
+            self.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(
+                forward_batch
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +32/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19220 - [PCG] fix piecewise cuda graph for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/19220
- Status/date: merged / 2026-02-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `b3202fe6d072`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +9/-46, 115 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[PCG] fix piecewise cuda graph for Qwen3.5"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[PCG] fix piecewise cuda graph for Qwen3.5"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +1/-21 (22 lines); hunks: -22,9 +22,6; -72,7 +69,6; symbols: forward, _forward, touching `forward, _forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-21 (22 lines); hunks: -22,9 +22,6; -72,7 +69,6; symbols: forward, _forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -22,9 +22,6 @@
-# Model Executor
-from sglang.srt.compilation.piecewise_context_manager import get_forward_context
@@ -72,7 +69,6 @@
-from sglang.srt.models.qwen3_next import gdn_with_output
@@ -253,22 +249,6 @@ def forward(
-    ):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-21
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/quantization/fp8_utils.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_next.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19411 - [Qwen3.5] Qwen3.5-27B inference repeat bug fix

- Link: https://github.com/sgl-project/sglang/pull/19411
- Status/date: merged / 2026-02-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `bdc1e46e5ac9`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +2/-0, 16 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3.5] Qwen3.5-27B inference repeat bug fix"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Qwen3.5] Qwen3.5-27B inference repeat bug fix"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +2/-0 (2 lines); hunks: -352,6 +352,7 @@ def __init__(; -542,6 +543,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-0 (2 lines); hunks: -352,6 +352,7 @@ def __init__(; -542,6 +543,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -352,6 +352,7 @@ def __init__(
+            is_last_layer=(layer_id == config.num_hidden_layers - 1),
@@ -542,6 +543,7 @@ def __init__(
+            is_last_layer=(layer_id == config.num_hidden_layers - 1),
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19391 - [Qwen3.5] Enable MTP spec_v2 and add test for nvidia/Qwen3.5-397B-A17B-NVFP4

- Link: https://github.com/sgl-project/sglang/pull/19391
- Status/date: merged / 2026-03-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `9457c049e19e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +252/-16, 332 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3.5] Enable MTP spec_v2 and add test for nvidia/Qwen3.5-397B-A17B-NVFP4"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5_mtp.py`; technical summary: Covers "[Qwen3.5] Enable MTP spec_v2 and add test for nvidia/Qwen3.5-397B-A17B-NVFP4"; the main implementation surface is `python/sglang/srt/models/qwen3_5_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-1 (2 lines); hunks: -111,7 +111,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-1 (2 lines); hunks: -111,7 +111,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -111,7 +111,7 @@ def forward(
-            and not forward_batch.forward_mode.is_draft_extend()
+            and not forward_batch.forward_mode.is_draft_extend(include_v2=True)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/registered/4-gpu-models/test_qwen35_models.py`, `test/registered/4-gpu-models/test_qwen3_next_models_mtp.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19906 - Add Qwen3.5-397B-A17B nightly test (8-GPU)

- Link: https://github.com/sgl-project/sglang/pull/19906
- Status/date: merged / 2026-03-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/8-gpu-models/test_qwen35.py`; associated commits `ac453b253f58`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +74/-0, 75 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add Qwen3.5-397B-A17B nightly test (8-GPU)"; model line: Qwen3.5; category: docs/tests/CI; main diff: `test/registered/8-gpu-models/test_qwen35.py`; technical summary: Covers "Add Qwen3.5-397B-A17B nightly test (8-GPU)"; the main implementation surface is `test/registered/8-gpu-models/test_qwen35.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/8-gpu-models/test_qwen35.py` added +74/-0 (74 lines); hunks: -0,0 +1,74; symbols: TestQwen35, for, test_qwen35, touching `TestQwen35, for, test_qwen35`.
- Code diff details:
  - `test/registered/8-gpu-models/test_qwen35.py` added +74/-0 (74 lines); hunks: -0,0 +1,74; symbols: TestQwen35, for, test_qwen35
- Key code excerpts:

```diff
diff -- test/registered/8-gpu-models/test_qwen35.py
@@ -0,0 +1,74 @@
+import unittest
+from sglang.test.accuracy_test_runner import AccuracyTestParams
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.performance_test_runner import PerformanceTestParams
+from sglang.test.run_combined_tests import run_combined_tests
+from sglang.test.test_utils import ModelLaunchSettings
```

- Reviewed files:
  - tests: `test/registered/8-gpu-models/test_qwen35.py` added +74/-0
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_qwen35.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19670 - [Qwen3.5] Support Qwen3.5 Pipeline Parallelism

- Link: https://github.com/sgl-project/sglang/pull/19670
- Status/date: merged / 2026-03-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `7da590d4d069`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +114/-13, 194 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3.5] Support Qwen3.5 Pipeline Parallelism"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Qwen3.5] Support Qwen3.5 Pipeline Parallelism"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +60/-13 (73 lines); hunks: -30,7 +30,7; -59,6 +59,7; symbols: __init__, get_layer, get_input_embeddings, touching `__init__, get_layer, get_input_embeddings`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +60/-13 (73 lines); hunks: -30,7 +30,7; -59,6 +59,7; symbols: __init__, get_layer, get_input_embeddings
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -30,7 +30,7 @@
-from sglang.srt.distributed import get_pp_group
+from sglang.srt.distributed import get_pp_group, get_pp_indices
@@ -59,6 +59,7 @@
+from sglang.srt.layers.utils import PPMissingLayer
@@ -680,6 +681,8 @@ def __init__(
+        else:
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +60/-13
- Risk and verification: The diff ships test coverage in `test/registered/distributed/test_pp_single_node.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19767 - Fix qwen3.5 mtp eplb related issues

- Link: https://github.com/sgl-project/sglang/pull/19767
- Status/date: merged / 2026-03-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `cabe171b6ce3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +79/-16, 272 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix qwen3.5 mtp eplb related issues"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; technical summary: Covers "Fix qwen3.5 mtp eplb related issues"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +34/-1 (35 lines); hunks: -72,7 +72,14; -294,6 +301,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +19/-6 (25 lines); hunks: -22,6 +22,8; -69,6 +71,7 @@ def __init__(; symbols: __init__, get_model_config_for_expert_location, get_embed_and_head, forward, touching `__init__, get_model_config_for_expert_location, get_embed_and_head`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +34/-1 (35 lines); hunks: -72,7 +72,14; -294,6 +301,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +19/-6 (25 lines); hunks: -22,6 +22,8; -69,6 +71,7 @@ def __init__(; symbols: __init__, get_model_config_for_expert_location, get_embed_and_head, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -72,7 +72,14 @@
-from sglang.srt.utils import add_prefix, is_cuda, is_npu, make_layers, set_weight_attrs
+from sglang.srt.utils import (
+    LazyValue,
+    add_prefix,
+    is_cuda,
+    is_npu,
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -22,6 +22,8 @@
+from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
+from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
@@ -69,6 +71,7 @@ def __init__(
+            is_nextn=True,
@@ -84,6 +87,15 @@ def __init__(
+    @classmethod
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +34/-1; `python/sglang/srt/models/qwen3_5_mtp.py` modified +19/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen2_moe.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20386 - perf(qwen3_5): replace einops rearrange with torch.flatten in GatedDe…

- Link: https://github.com/sgl-project/sglang/pull/20386
- Status/date: merged / 2026-03-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `9b55a98a6705`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-2, 17 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "perf(qwen3_5): replace einops rearrange with torch.flatten in GatedDe…"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "perf(qwen3_5): replace einops rearrange with torch.flatten in GatedDe…"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -20,7 +20,6; -287,7 +286,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -20,7 +20,6; -287,7 +286,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -20,7 +20,6 @@
-from einops import rearrange
@@ -287,7 +286,7 @@ def forward(
-        core_attn_out = rearrange(core_attn_out, "... h d -> ... (h d)")
+        core_attn_out = core_attn_out.flatten(-2)  # ... h d -> ... (h d)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #20540 - [CI]: Add CI For HiMambaRadixTree and qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/20540
- Status/date: merged / 2026-03-15
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +80/-7, 120 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CI]: Add CI For HiMambaRadixTree and qwen3.5"; model line: Qwen3.5; category: docs/tests/CI; main diff: `test/registered/4-gpu-models/test_qwen35_models.py`, `.github/workflows/pr-test.yml`; technical summary: Covers "[CI]: Add CI For HiMambaRadixTree and qwen3.5"; the main implementation surface is `test/registered/4-gpu-models/test_qwen35_models.py`, `.github/workflows/pr-test.yml`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/4-gpu-models/test_qwen35_models.py` modified +78/-5 (83 lines); hunks: -1,3 +1,5; -17,13 +19,11; symbols: TestQwen35FP4, test_gsm8k, TestQwen35WithHiCache, setUpClass, touching `TestQwen35FP4, test_gsm8k, TestQwen35WithHiCache`; `.github/workflows/pr-test.yml` modified +2/-2 (4 lines); hunks: -1664,7 +1664,7 @@ jobs:; -1693,7 +1693,7 @@ jobs:.
- Code diff details:
  - `test/registered/4-gpu-models/test_qwen35_models.py` modified +78/-5 (83 lines); hunks: -1,3 +1,5; -17,13 +19,11; symbols: TestQwen35FP4, test_gsm8k, TestQwen35WithHiCache, setUpClass
  - `.github/workflows/pr-test.yml` modified +2/-2 (4 lines); hunks: -1664,7 +1664,7 @@ jobs:; -1693,7 +1693,7 @@ jobs:
- Key code excerpts:

```diff
diff -- test/registered/4-gpu-models/test_qwen35_models.py
@@ -1,3 +1,5 @@
+import shutil
+import tempfile
@@ -17,13 +19,11 @@
-register_cuda_ci(est_time=1000, suite="stage-c-test-4-gpu-b200")
+register_cuda_ci(est_time=1400, suite="stage-c-test-4-gpu-b200")
-ACC_THRESHOLDS = {
diff -- .github/workflows/pr-test.yml
@@ -1664,7 +1664,7 @@ jobs:
-        part: [0, 1, 2]
+        part: [0, 1, 2, 3]
@@ -1693,7 +1693,7 @@ jobs:
-          IS_BLACKWELL=1 python3 run_suite.py --hw cuda --suite stage-c-test-4-gpu-b200 --auto-partition-id ${{ matrix.part }} --auto-partition-size 3 --timeout-per-file 1800 $CON
+          IS_BLACKWELL=1 python3 run_suite.py --hw cuda --suite stage-c-test-4-gpu-b200 --auto-partition-id ${{ matrix.part }} --auto-partition-size 4 --timeout-per-file 1800 $CON
```

- Reviewed files:
  - tests: `test/registered/4-gpu-models/test_qwen35_models.py` modified +78/-5
  - ci: `.github/workflows/pr-test.yml` modified +2/-2
- Risk and verification: The diff ships test coverage in `test/registered/4-gpu-models/test_qwen35_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19150 - [NVIDIA] Integrate FlashInfer decode kernel (Blackwell) for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/19150
- Status/date: merged / 2026-03-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +160/-127, 492 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NVIDIA] Integrate FlashInfer decode kernel (Blackwell) for Qwen3.5"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `test/registered/4-gpu-models/test_qwen35_models.py`; technical summary: Covers "[NVIDIA] Integrate FlashInfer decode kernel (Blackwell) for Qwen3.5"; the main implementation surface is `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `test/registered/4-gpu-models/test_qwen35_models.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py` modified +66/-71 (137 lines); hunks: -1,16 +1,11; -52,17 +47,12 @@ def _get_flashinfer_gdn_kernels():; symbols: _get_flashinfer_gdn_kernels, FlashInferGDNKernel, __init__, touching `_get_flashinfer_gdn_kernels, FlashInferGDNKernel, __init__`; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +3/-2 (5 lines); hunks: -72,7 +72,7 @@ def __init__(; -91,7 +91,7 @@ def __init__(; symbols: __init__, forward_extend, touching `__init__, forward_extend`; `test/registered/4-gpu-models/test_qwen35_models.py` modified +53/-53 (106 lines); hunks: -7,15 +7,18; -26,62 +29,59; symbols: TestQwen35FP4, setUpClass, test_gsm8k, tearDownClass, touching `TestQwen35FP4, setUpClass, test_gsm8k`; `python/sglang/srt/server_args.py` modified +31/-0 (31 lines); hunks: -767,6 +767,7 @@ def __post_init__(self):; -2031,6 +2032,19 @@ def _handle_mamba_radix_cache(; symbols: __post_init__, _handle_mamba_radix_cache, _handle_mamba_backend, _handle_linear_attn_backend, touching `__post_init__, _handle_mamba_radix_cache, _handle_mamba_backend`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py` modified +66/-71 (137 lines); hunks: -1,16 +1,11; -52,17 +47,12 @@ def _get_flashinfer_gdn_kernels():; symbols: _get_flashinfer_gdn_kernels, FlashInferGDNKernel, __init__
  - `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +3/-2 (5 lines); hunks: -72,7 +72,7 @@ def __init__(; -91,7 +91,7 @@ def __init__(; symbols: __init__, forward_extend
  - `test/registered/4-gpu-models/test_qwen35_models.py` modified +53/-53 (106 lines); hunks: -7,15 +7,18; -26,62 +29,59; symbols: TestQwen35FP4, setUpClass, test_gsm8k, tearDownClass
  - `python/sglang/srt/server_args.py` modified +31/-0 (31 lines); hunks: -767,6 +767,7 @@ def __post_init__(self):; -2031,6 +2032,19 @@ def _handle_mamba_radix_cache(; symbols: __post_init__, _handle_mamba_radix_cache, _handle_mamba_backend, _handle_linear_attn_backend
  - `python/sglang/test/accuracy_test_runner.py` modified +7/-1 (8 lines); hunks: -27,6 +27,7 @@ class AccuracyTestParams:; -83,6 +84,7 @@ def _run_simple_eval(; symbols: AccuracyTestParams, _run_simple_eval, run_accuracy_test
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py
@@ -1,16 +1,11 @@
-Provides K-last SSM layout support using FlashInfer CUTLASS kernels (SM90+).
-The K-last layout stores SSM states as [pool, HV, V, K] instead of V-last
-[pool, HV, K, V], enabling more efficient memory access patterns for decode.
+Both SM90 and SM100+ use the same pool layout: [pool, HV, V, K] (K-last).
-Requires ``flashinfer`` with GDN kernel support to be installed, e.g.
-``pip install -e ".[cutlass]"`` from the FlashInfer repo.
diff -- python/sglang/srt/layers/attention/linear/gdn_backend.py
@@ -72,7 +72,7 @@ def __init__(
-                raise ValueError("FlashInfer backend requires CUDA")
+                raise ValueError("FlashInfer GDN backend requires CUDA")
@@ -91,7 +91,7 @@ def __init__(
-                raise ValueError("FlashInfer backend requires CUDA")
+                raise ValueError("FlashInfer GDN backend requires CUDA")
@@ -399,6 +399,7 @@ def forward_extend(
diff -- test/registered/4-gpu-models/test_qwen35_models.py
@@ -7,15 +7,18 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py` modified +66/-71; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +3/-2; `python/sglang/srt/server_args.py` modified +31/-0
  - tests: `test/registered/4-gpu-models/test_qwen35_models.py` modified +53/-53; `python/sglang/test/accuracy_test_runner.py` modified +7/-1
- Risk and verification: The diff ships test coverage in `python/sglang/test/accuracy_test_runner.py`, `test/registered/4-gpu-models/test_qwen35_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #19889 - Use TRTLLM allreduce fusion for Qwen 3.5

- Link: https://github.com/sgl-project/sglang/pull/19889
- Status/date: merged / 2026-03-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +88/-52, 210 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Use TRTLLM allreduce fusion for Qwen 3.5"; model line: Qwen3.5; category: model implementation change; main diff: `python/sglang/srt/layers/layernorm.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py`; technical summary: Covers "Use TRTLLM allreduce fusion for Qwen 3.5"; the main implementation surface is `python/sglang/srt/layers/layernorm.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/layernorm.py` modified +63/-48 (111 lines); hunks: -86,6 +86,53; -303,53 +350,10 @@ def forward_with_allreduce_fusion(; symbols: _forward_with_allreduce_fusion, RMSNorm, __init__, forward_with_allreduce_fusion, touching `_forward_with_allreduce_fusion, RMSNorm, __init__`; `python/sglang/srt/models/qwen3_5.py` modified +12/-2 (14 lines); hunks: -397,7 +397,12 @@ def forward(; -646,7 +651,12 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/qwen2_moe.py` modified +11/-2 (13 lines); hunks: -54,7 +54,10; -310,6 +313,7 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/server_args.py` modified +2/-0 (2 lines); hunks: -1978,6 +1978,8 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments, touching `_handle_model_specific_adjustments`.
- Code diff details:
  - `python/sglang/srt/layers/layernorm.py` modified +63/-48 (111 lines); hunks: -86,6 +86,53; -303,53 +350,10 @@ def forward_with_allreduce_fusion(; symbols: _forward_with_allreduce_fusion, RMSNorm, __init__, forward_with_allreduce_fusion
  - `python/sglang/srt/models/qwen3_5.py` modified +12/-2 (14 lines); hunks: -397,7 +397,12 @@ def forward(; -646,7 +651,12 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/qwen2_moe.py` modified +11/-2 (13 lines); hunks: -54,7 +54,10; -310,6 +313,7 @@ def forward(; symbols: forward
  - `python/sglang/srt/server_args.py` modified +2/-0 (2 lines); hunks: -1978,6 +1978,8 @@ def _handle_model_specific_adjustments(self):; symbols: _handle_model_specific_adjustments
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/layernorm.py
@@ -86,6 +86,53 @@
+def _forward_with_allreduce_fusion(
+    norm_module,
+    x: torch.Tensor,
+    residual: Optional[torch.Tensor],
+    post_residual_addition: Optional[torch.Tensor],
+    weight: torch.Tensor,
diff -- python/sglang/srt/models/qwen3_5.py
@@ -397,7 +397,12 @@ def forward(
-            hidden_states = self.mlp(hidden_states, forward_batch, use_reduce_scatter)
+            hidden_states = self.mlp(
+                hidden_states,
+                forward_batch,
+                use_reduce_scatter,
+                should_allreduce_fusion,
diff -- python/sglang/srt/models/qwen2_moe.py
@@ -54,7 +54,10 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/layernorm.py` modified +63/-48; `python/sglang/srt/models/qwen3_5.py` modified +12/-2; `python/sglang/srt/models/qwen2_moe.py` modified +11/-2; `python/sglang/srt/server_args.py` modified +2/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/layernorm.py`, `python/sglang/srt/models/qwen2_moe.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19961 - fix: change qwen 3.5 linear attention a_log to fp32

- Link: https://github.com/sgl-project/sglang/pull/19961
- Status/date: merged / 2026-03-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix: change qwen 3.5 linear attention a_log to fp32"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "fix: change qwen 3.5 linear attention a_log to fp32"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -186,7 +186,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -186,7 +186,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -186,7 +186,7 @@ def __init__(
-            torch.empty(self.num_v_heads // self.attn_tp_size),
+            torch.empty(self.num_v_heads // self.attn_tp_size, dtype=torch.float32),
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #17784 - Upgrade transformers==5.3.0

- Link: https://github.com/sgl-project/sglang/pull/17784
- Status/date: merged / 2026-03-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `d1e95af28206`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 95 files, +1136/-343, 2752 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +8/-9 (17 lines); hunks: -80,7 +80,7; -444,15 +444,14 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +8/-9 (17 lines); hunks: -80,7 +80,7; -444,15 +444,14 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -80,7 +80,7 @@
-from sglang.srt.utils.hf_transformers_utils import get_processor
+from sglang.srt.utils.hf_transformers_utils import get_processor, get_rope_config
@@ -444,15 +444,14 @@ def __init__(
-        if hasattr(config, "rope_parameters"):
-            self.rope_scaling = getattr(config, "rope_parameters", None)
-        else:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +8/-9
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19321 - [Qwen3-Next] Fuse Qwen3-Next GDN's qkvz_proj and ba_proj

- Link: https://github.com/sgl-project/sglang/pull/19321
- Status/date: merged / 2026-03-20
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +107/-17, 207 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3-Next] Fuse Qwen3-Next GDN's qkvz_proj and ba_proj"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/layers/linear.py`; technical summary: Covers "[Qwen3-Next] Fuse Qwen3-Next GDN's qkvz_proj and ba_proj"; the main implementation surface is `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/layers/linear.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_next.py` modified +83/-11 (94 lines); hunks: -20,6 +20,7; -245,28 +246,38 @@ def __init__(; symbols: __init__, fix_query_key_value_ordering, _make_packed_weight_loader, weight_loader, touching `__init__, fix_query_key_value_ordering, _make_packed_weight_loader`; `python/sglang/srt/layers/linear.py` modified +24/-6 (30 lines); hunks: -531,8 +531,15 @@ def weight_loader(; -699,7 +706,10 @@ def weight_loader(; symbols: weight_loader, _load_fused_module_from_checkpoint, weight_loader_v2, touching `weight_loader, _load_fused_module_from_checkpoint, weight_loader_v2`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_next.py` modified +83/-11 (94 lines); hunks: -20,6 +20,7; -245,28 +246,38 @@ def __init__(; symbols: __init__, fix_query_key_value_ordering, _make_packed_weight_loader, weight_loader
  - `python/sglang/srt/layers/linear.py` modified +24/-6 (30 lines); hunks: -531,8 +531,15 @@ def weight_loader(; -699,7 +706,10 @@ def weight_loader(; symbols: weight_loader, _load_fused_module_from_checkpoint, weight_loader_v2
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_next.py
@@ -20,6 +20,7 @@
+    MergedColumnParallelLinear,
@@ -245,28 +246,38 @@ def __init__(
-        projection_size_qkvz = self.key_dim * 2 + self.value_dim * 2
-        projection_size_ba = self.num_v_heads * 2
-        self.in_proj_qkvz = ColumnParallelLinear(
-            input_size=self.hidden_size,
diff -- python/sglang/srt/layers/linear.py
@@ -531,8 +531,15 @@ def weight_loader(
-        loaded_shard_id: Optional[int] = None,
+        loaded_shard_id: tuple[int, ...] | int | None = None,
+        if isinstance(loaded_shard_id, tuple):
+            if hasattr(param, "load_merged_column_weight"):
+                return self.weight_loader_v2(param, loaded_weight, loaded_shard_id)
+            raise NotImplementedError(
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_next.py` modified +83/-11; `python/sglang/srt/layers/linear.py` modified +24/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/linear.py`, `python/sglang/srt/models/qwen3_next.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21070 - [Qwen3.5] Fix broken pipeline parallelism layer splitting

- Link: https://github.com/sgl-project/sglang/pull/21070
- Status/date: merged / 2026-03-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `852e112ebf00`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +15/-20, 94 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3.5] Fix broken pipeline parallelism layer splitting"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Qwen3.5] Fix broken pipeline parallelism layer splitting"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +8/-15 (23 lines); hunks: -29,7 +29,7; -721,25 +721,14 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer, load_fused_expert_weights, touching `get_layer, load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +8/-15 (23 lines); hunks: -29,7 +29,7; -721,25 +721,14 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -29,7 +29,7 @@
-from sglang.srt.distributed import get_pp_group, get_pp_indices
+from sglang.srt.distributed import get_pp_group
@@ -721,25 +721,14 @@ def get_layer(idx: int, prefix: str):
-        self.layers = make_layers(
+        self.layers, self._start_layer, self._end_layer = make_layers(
+            pp_rank=self.pp_group.rank_in_group,
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +8/-15
- Risk and verification: The diff ships test coverage in `test/registered/distributed/test_pp_single_node.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21081 - Fix test_qwen35_models

- Link: https://github.com/sgl-project/sglang/pull/21081
- Status/date: merged / 2026-03-21
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +6/-5, 18 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix test_qwen35_models"; model line: Qwen3.5; category: bug fix; main diff: `test/registered/4-gpu-models/test_qwen35_models.py`; technical summary: Covers "Fix test_qwen35_models"; the main implementation surface is `test/registered/4-gpu-models/test_qwen35_models.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/4-gpu-models/test_qwen35_models.py` modified +6/-5 (11 lines); hunks: -60,11 +60,12 @@ def test_gsm8k(self):; symbols: test_gsm8k, touching `test_gsm8k`.
- Code diff details:
  - `test/registered/4-gpu-models/test_qwen35_models.py` modified +6/-5 (11 lines); hunks: -60,11 +60,12 @@ def test_gsm8k(self):; symbols: test_gsm8k
- Key code excerpts:

```diff
diff -- test/registered/4-gpu-models/test_qwen35_models.py
@@ -60,11 +60,12 @@ def test_gsm8k(self):
-            ModelLaunchSettings(
-                QWEN35_FP4_MODEL,
-                extra_args=base_args + ["--linear-attn-decode-backend", "flashinfer"],
-                variant="FlashInfer",
-            ),
+            # TODO: Fix this and re-enable it
```

- Reviewed files:
  - tests: `test/registered/4-gpu-models/test_qwen35_models.py` modified +6/-5
- Risk and verification: The diff ships test coverage in `test/registered/4-gpu-models/test_qwen35_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21019 - [Qwen3.5] Fuse split/reshape/cat ops in GDN projection with Triton kernel

- Link: https://github.com/sgl-project/sglang/pull/21019
- Status/date: merged / 2026-03-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `5bdc07d974f6`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +597/-202, 953 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Qwen3.5] Fuse split/reshape/cat ops in GDN projection with Triton kernel"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Qwen3.5] Fuse split/reshape/cat ops in GDN projection with Triton kernel"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +285/-65 (350 lines); hunks: -20,6 +20,11; -54,6 +59,10; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +285/-65 (350 lines); hunks: -20,6 +20,11; -54,6 +59,10; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -20,6 +20,11 @@
+import triton
+from sglang.jit_kernel.triton.gdn_fused_proj import (
+    fused_qkvzba_split_reshape_cat_contiguous,
+)
@@ -54,6 +59,10 @@
+from sglang.srt.layers.parameter import (
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +285/-65
- Risk and verification: Runtime changes concentrate in `python/sglang/jit_kernel/triton/gdn_fused_proj.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_next.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21371 - [CI] Fix TestQwen35WithHiCache

- Link: https://github.com/sgl-project/sglang/pull/21371
- Status/date: merged / 2026-03-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +128/-103, 249 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CI] Fix TestQwen35WithHiCache"; model line: Qwen3.5; category: bug fix; main diff: `test/registered/4-gpu-models/test_qwen35_hicache.py`, `test/registered/4-gpu-models/test_qwen35_models.py`; technical summary: Covers "[CI] Fix TestQwen35WithHiCache"; the main implementation surface is `test/registered/4-gpu-models/test_qwen35_hicache.py`, `test/registered/4-gpu-models/test_qwen35_models.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/4-gpu-models/test_qwen35_hicache.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestQwen35WithHiCache, setUpClass, tearDownClass, _run_gsm8k, touching `TestQwen35WithHiCache, setUpClass, tearDownClass`; `test/registered/4-gpu-models/test_qwen35_models.py` modified +1/-103 (104 lines); hunks: -1,6 +1,3; -26,8 +23,7; symbols: TestQwen35FP4, test_gsm8k, TestQwen35WithHiCache, setUpClass, touching `TestQwen35FP4, test_gsm8k, TestQwen35WithHiCache`.
- Code diff details:
  - `test/registered/4-gpu-models/test_qwen35_hicache.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestQwen35WithHiCache, setUpClass, tearDownClass, _run_gsm8k
  - `test/registered/4-gpu-models/test_qwen35_models.py` modified +1/-103 (104 lines); hunks: -1,6 +1,3; -26,8 +23,7; symbols: TestQwen35FP4, test_gsm8k, TestQwen35WithHiCache, setUpClass
- Key code excerpts:

```diff
diff -- test/registered/4-gpu-models/test_qwen35_hicache.py
@@ -0,0 +1,127 @@
+import shutil
+import tempfile
+import time
+import unittest
+from types import SimpleNamespace
+import requests
diff -- test/registered/4-gpu-models/test_qwen35_models.py
@@ -1,6 +1,3 @@
-import shutil
-import tempfile
-import time
@@ -26,8 +23,7 @@
-QWEN35_27B_MODEL = "Qwen/Qwen3.5-27B"
-ACC_THRESHOLDS = {QWEN35_FP4_MODEL: {"gsm8k": 0.95}, QWEN35_27B_MODEL: {"gsm8k": 0.8}}
```

- Reviewed files:
  - tests: `test/registered/4-gpu-models/test_qwen35_hicache.py` added +127/-0; `test/registered/4-gpu-models/test_qwen35_models.py` modified +1/-103
- Risk and verification: The diff ships test coverage in `test/registered/4-gpu-models/test_qwen35_hicache.py`, `test/registered/4-gpu-models/test_qwen35_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21487 - feat(ci): add GB300 nightly benchmark test suites

- Link: https://github.com/sgl-project/sglang/pull/21487
- Status/date: merged / 2026-03-29
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +874/-4, 926 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "feat(ci): add GB300 nightly benchmark test suites"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/test/accuracy_test_runner.py`, `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`; technical summary: Covers "feat(ci): add GB300 nightly benchmark test suites"; the main implementation surface is `python/sglang/test/accuracy_test_runner.py`, `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/test/accuracy_test_runner.py` modified +296/-3 (299 lines); hunks: -150,6 +150,288 @@ def _run_simple_eval(; -224,13 +506,24 @@ def run_accuracy_test(; symbols: _run_simple_eval, _get_nemo_venv, _ensure_nemo_data_prepared, _run_nemo_skills_eval, touching `_run_simple_eval, _get_nemo_venv, _ensure_nemo_data_prepared`; `test/registered/gb300/test_deepseek_v32_nvfp4.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4, touching `TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4`; `test/registered/gb300/test_deepseek_v32.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: TestDeepseekV32, test_deepseek_v32, touching `TestDeepseekV32, test_deepseek_v32`; `test/registered/gb300/test_qwen35_nvfp4.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: TestQwen35Nvfp4, test_qwen35_nvfp4, touching `TestQwen35Nvfp4, test_qwen35_nvfp4`.
- Code diff details:
  - `python/sglang/test/accuracy_test_runner.py` modified +296/-3 (299 lines); hunks: -150,6 +150,288 @@ def _run_simple_eval(; -224,13 +506,24 @@ def run_accuracy_test(; symbols: _run_simple_eval, _get_nemo_venv, _ensure_nemo_data_prepared, _run_nemo_skills_eval
  - `test/registered/gb300/test_deepseek_v32_nvfp4.py` added +82/-0 (82 lines); hunks: -0,0 +1,82; symbols: TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4
  - `test/registered/gb300/test_deepseek_v32.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: TestDeepseekV32, test_deepseek_v32
  - `test/registered/gb300/test_qwen35_nvfp4.py` added +79/-0 (79 lines); hunks: -0,0 +1,79; symbols: TestQwen35Nvfp4, test_qwen35_nvfp4
  - `test/registered/gb300/test_qwen35_fp8.py` added +75/-0 (75 lines); hunks: -0,0 +1,75; symbols: TestQwen35Fp8, test_qwen35_fp8
- Key code excerpts:

```diff
diff -- python/sglang/test/accuracy_test_runner.py
@@ -150,6 +150,288 @@ def _run_simple_eval(
+# Cached uv venv for NeMo Skills (persists across variants within a process).
+_nemo_venv_dir: Optional[str] = None
+_nemo_data_prepared: set = set()
+def _get_nemo_venv() -> Tuple[str, dict]:
+    """Get or create a uv venv with nemo_skills installed.
+    Returns (venv_python_path, env_dict) reusable across calls.
diff -- test/registered/gb300/test_deepseek_v32_nvfp4.py
@@ -0,0 +1,82 @@
+import unittest
+from sglang.test.accuracy_test_runner import AccuracyTestParams
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.performance_test_runner import PerformanceTestParams
+from sglang.test.run_combined_tests import run_combined_tests
+from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/gb300/test_deepseek_v32.py
@@ -0,0 +1,79 @@
```

- Reviewed files:
  - tests: `python/sglang/test/accuracy_test_runner.py` modified +296/-3; `test/registered/gb300/test_deepseek_v32_nvfp4.py` added +82/-0; `test/registered/gb300/test_deepseek_v32.py` added +79/-0; `test/registered/gb300/test_qwen35_nvfp4.py` added +79/-0; `test/registered/gb300/test_qwen35_fp8.py` added +75/-0; `test/registered/gb300/test_glm5_nvfp4.py` added +71/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/accuracy_test_runner.py`, `python/sglang/test/run_combined_tests.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_deepseek_v32_nvfp4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21234 - [AMD] Support AMD MXFP4 Qwen3.5-397B-A17B model

- Link: https://github.com/sgl-project/sglang/pull/21234
- Status/date: merged / 2026-03-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `e6071e60c097`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +18/-0, 53 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Support AMD MXFP4 Qwen3.5-397B-A17B model"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[AMD] Support AMD MXFP4 Qwen3.5-397B-A17B model"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +18/-0 (18 lines); hunks: -88,6 +88,7; -98,6 +99,7; symbols: forward, Qwen3_5ForCausalLM, __init__, load_fused_expert_weights, touching `forward, Qwen3_5ForCausalLM, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +18/-0 (18 lines); hunks: -88,6 +88,7; -98,6 +99,7; symbols: forward, Qwen3_5ForCausalLM, __init__, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -88,6 +88,7 @@
+    is_gfx95_supported,
@@ -98,6 +99,7 @@
+_is_gfx95 = is_gfx95_supported()
@@ -879,6 +881,14 @@ def forward(
+    if _is_gfx95:
+        packed_modules_mapping = {
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +18/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21448 - [Fix] Fix Qwen3.5 MoE model loading and Mamba cache sharding in PP mode

- Link: https://github.com/sgl-project/sglang/pull/21448
- Status/date: merged / 2026-03-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `9b4dd274787c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +78/-8, 262 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Fix] Fix Qwen3.5 MoE model loading and Mamba cache sharding in PP mode"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Fix] Fix Qwen3.5 MoE model loading and Mamba cache sharding in PP mode"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +31/-1 (32 lines); hunks: -67,7 +67,7; -1038,6 +1038,13 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; symbols: load_weights, load_fused_expert_weights, touching `load_weights, load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +31/-1 (32 lines); hunks: -67,7 +67,7; -1038,6 +1038,13 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; symbols: load_weights, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -67,7 +67,7 @@
-from sglang.srt.layers.utils import PPMissingLayer
+from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
@@ -1038,6 +1038,13 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            layer_id = get_layer_id(name)
+            if (
+                layer_id is not None
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +31/-1
- Risk and verification: The diff ships test coverage in `test/registered/unit/mem_cache/test_mamba_unittest.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20864 - [Perf]Remove H2D for Qwen3.5 SpecV2

- Link: https://github.com/sgl-project/sglang/pull/20864
- Status/date: merged / 2026-03-31
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +17/-13, 48 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Perf]Remove H2D for Qwen3.5 SpecV2"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/speculative/eagle_info_v2.py`; technical summary: Covers "[Perf]Remove H2D for Qwen3.5 SpecV2"; the main implementation surface is `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/speculative/eagle_info_v2.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/model_executor/forward_batch_info.py` modified +14/-8 (22 lines); hunks: -715,15 +715,21 @@ def _compute_spec_mrope_positions(; symbols: _compute_spec_mrope_positions, touching `_compute_spec_mrope_positions`; `python/sglang/srt/speculative/eagle_info_v2.py` modified +3/-5 (8 lines); hunks: -234,14 +234,12 @@ def prepare_for_v2_verify(; symbols: prepare_for_v2_verify, touching `prepare_for_v2_verify`.
- Code diff details:
  - `python/sglang/srt/model_executor/forward_batch_info.py` modified +14/-8 (22 lines); hunks: -715,15 +715,21 @@ def _compute_spec_mrope_positions(; symbols: _compute_spec_mrope_positions
  - `python/sglang/srt/speculative/eagle_info_v2.py` modified +3/-5 (8 lines); hunks: -234,14 +234,12 @@ def prepare_for_v2_verify(; symbols: prepare_for_v2_verify
- Key code excerpts:

```diff
diff -- python/sglang/srt/model_executor/forward_batch_info.py
@@ -715,15 +715,21 @@ def _compute_spec_mrope_positions(
-            mrope_deltas = [
-                (
-                    torch.tensor([0], dtype=torch.int64)
-                    if mm_inputs[i] is None
-                    else mm_inputs[i].mrope_position_delta.squeeze(0)
+            # Split text-only and mixed batches here because SpecV2 text-only batches can avoid an extra D2H.
diff -- python/sglang/srt/speculative/eagle_info_v2.py
@@ -234,14 +234,12 @@ def prepare_for_v2_verify(
-                batch.mamba_track_indices = torch.tensor(
+                batch.mamba_track_indices = torch.stack(
-                    ],
-                    dtype=torch.int64,
-                    device=device,
-                )
```

- Reviewed files:
  - runtime: `python/sglang/srt/model_executor/forward_batch_info.py` modified +14/-8; `python/sglang/srt/speculative/eagle_info_v2.py` modified +3/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/speculative/eagle_info_v2.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21347 - [Bugfix] Fix PP tied embeddings weight loading for qwen3.5 4B dense model

- Link: https://github.com/sgl-project/sglang/pull/21347
- Status/date: merged / 2026-04-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `2861596fc683`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +22/-0, 36 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] Fix PP tied embeddings weight loading for qwen3.5 4B dense model"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Bugfix] Fix PP tied embeddings weight loading for qwen3.5 4B dense model"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +22/-0 (22 lines); hunks: -1384,6 +1384,17 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; -1549,6 +1560,17 @@ def load_fused_expert_weights(; symbols: load_weights, load_fused_expert_weights, touching `load_weights, load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +22/-0 (22 lines); hunks: -1384,6 +1384,17 @@ def load_weights(self, weights: Iterable[Tuple[str, torch...; -1549,6 +1560,17 @@ def load_fused_expert_weights(; symbols: load_weights, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1384,6 +1384,17 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            if (
+                self.config.tie_word_embeddings
+                and self.pp_group.is_last_rank
+                and "model.embed_tokens.weight" in name
+            ):
+                if "lm_head.weight" in params_dict:
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +22/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21849 - [VLM]: allow Qwen3.5 models for encoder disaggregation

- Link: https://github.com/sgl-project/sglang/pull/21849
- Status/date: merged / 2026-04-06
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +190/-3, 230 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[VLM]: allow Qwen3.5 models for encoder disaggregation"; model line: Qwen3.5; category: docs/tests/CI; main diff: `python/sglang/srt/multimodal/processors/qwen_vl.py`, `test/registered/distributed/test_epd_disaggregation.py`, `python/sglang/srt/disaggregation/encode_server.py`; technical summary: Covers "[VLM]: allow Qwen3.5 models for encoder disaggregation"; the main implementation surface is `python/sglang/srt/multimodal/processors/qwen_vl.py`, `test/registered/distributed/test_epd_disaggregation.py`, `python/sglang/srt/disaggregation/encode_server.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/qwen_vl.py` modified +1/-1 (2 lines); hunks: -422,7 +422,7 @@ def get_mm_data(self, prompt, embeddings, **kwargs):; symbols: get_mm_data, touching `get_mm_data`; `test/registered/distributed/test_epd_disaggregation.py` modified +184/-0 (184 lines); hunks: -33,6 +33,7; -813,6 +814,189 @@ def test_mmmu(self):; symbols: test_mmmu, TestEPDDisaggregationQwen35, setUpClass, start_encode, touching `test_mmmu, TestEPDDisaggregationQwen35, setUpClass`; `python/sglang/srt/disaggregation/encode_server.py` modified +3/-2 (5 lines); hunks: -867,10 +867,11 @@ async def _process_mm_items(self, mm_items, modality):; symbols: _process_mm_items, touching `_process_mm_items`; `python/sglang/srt/server_args.py` modified +2/-0 (2 lines); hunks: -3326,6 +3326,8 @@ def _handle_encoder_disaggregation(self):; symbols: _handle_encoder_disaggregation, touching `_handle_encoder_disaggregation`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/qwen_vl.py` modified +1/-1 (2 lines); hunks: -422,7 +422,7 @@ def get_mm_data(self, prompt, embeddings, **kwargs):; symbols: get_mm_data
  - `test/registered/distributed/test_epd_disaggregation.py` modified +184/-0 (184 lines); hunks: -33,6 +33,7; -813,6 +814,189 @@ def test_mmmu(self):; symbols: test_mmmu, TestEPDDisaggregationQwen35, setUpClass, start_encode
  - `python/sglang/srt/disaggregation/encode_server.py` modified +3/-2 (5 lines); hunks: -867,10 +867,11 @@ async def _process_mm_items(self, mm_items, modality):; symbols: _process_mm_items
  - `python/sglang/srt/server_args.py` modified +2/-0 (2 lines); hunks: -3326,6 +3326,8 @@ def _handle_encoder_disaggregation(self):; symbols: _handle_encoder_disaggregation
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/qwen_vl.py
@@ -422,7 +422,7 @@ def get_mm_data(self, prompt, embeddings, **kwargs):
-            self.model_type in ["qwen3_vl", "qwen3_vl_moe"]
+            self.model_type in ["qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"]
diff -- test/registered/distributed/test_epd_disaggregation.py
@@ -33,6 +33,7 @@
+QWEN35_27B_MODEL = "Qwen/Qwen3.5-27B"
@@ -813,6 +814,189 @@ def test_mmmu(self):
+@unittest.skipIf(
+    is_in_ci(),
+    "Qwen3.5 EPD image/video test runs locally only",
+)
diff -- python/sglang/srt/disaggregation/encode_server.py
@@ -867,10 +867,11 @@ async def _process_mm_items(self, mm_items, modality):
-                self.model_type in ["qwen3_vl", "qwen3_vl_moe"]
+                self.model_type
+                in ["qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"]
-                # For qwen3-vl models, we need to store the video timestamps
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/qwen_vl.py` modified +1/-1; `python/sglang/srt/disaggregation/encode_server.py` modified +3/-2; `python/sglang/srt/server_args.py` modified +2/-0
  - tests: `test/registered/distributed/test_epd_disaggregation.py` modified +184/-0
- Risk and verification: The diff ships test coverage in `test/registered/distributed/test_epd_disaggregation.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21669 - [AMD] Add Qwen3.5-397B FP8 nightly perf benchmarks for MI30x and MI35x

- Link: https://github.com/sgl-project/sglang/pull/21669
- Status/date: merged / 2026-04-07
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_qwen35_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py`; associated commits `ba78f6e0efb9`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 6 files, +408/-8, 538 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Add Qwen3.5-397B FP8 nightly perf benchmarks for MI30x and MI35x"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py`; technical summary: Covers "[AMD] Add Qwen3.5-397B FP8 nightly perf benchmarks for MI30x and MI35x"; the main implementation surface is `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py`, `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: generate_simple_markdown_report, TestNightlyQwen35Fp8Performance, setUpClass, test_bench_qwen35_fp8, touching `generate_simple_markdown_report, TestNightlyQwen35Fp8Performance, setUpClass`; `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: generate_simple_markdown_report, TestQwen35Fp8PerfMI35x, setUpClass, test_qwen35_fp8_perf, touching `generate_simple_markdown_report, TestQwen35Fp8PerfMI35x, setUpClass`; `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py` modified +42/-1 (43 lines); hunks: -8,14 +8,20; -38,7 +44,7 @@ def setUpClass(cls):; symbols: setUpClass, tearDownClass, test_lm_eval, touching `setUpClass, tearDownClass, test_lm_eval`; `test/registered/amd/accuracy/mi35x/test_qwen35_eval_mi35x.py` modified +36/-3 (39 lines); hunks: -8,16 +8,21; -40,12 +45,12 @@ def setUpClass(cls):; symbols: setUpClass, test_lm_eval, touching `setUpClass, test_lm_eval`.
- Code diff details:
  - `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: generate_simple_markdown_report, TestNightlyQwen35Fp8Performance, setUpClass, test_bench_qwen35_fp8
  - `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` added +139/-0 (139 lines); hunks: -0,0 +1,139; symbols: generate_simple_markdown_report, TestQwen35Fp8PerfMI35x, setUpClass, test_qwen35_fp8_perf
  - `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py` modified +42/-1 (43 lines); hunks: -8,14 +8,20; -38,7 +44,7 @@ def setUpClass(cls):; symbols: setUpClass, tearDownClass, test_lm_eval
  - `test/registered/amd/accuracy/mi35x/test_qwen35_eval_mi35x.py` modified +36/-3 (39 lines); hunks: -8,16 +8,21; -40,12 +45,12 @@ def setUpClass(cls):; symbols: setUpClass, test_lm_eval
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py
@@ -0,0 +1,139 @@
+"""Nightly performance benchmark for Qwen3.5-397B-A17B FP8.
+Tests Qwen3.5-397B-A17B-FP8 (MoE, Hybrid Attention with Gated Delta Networks)
+on 8 GPUs with triton attention backend.
+Model path can be configured via environment variable:
+- QWEN35_FP8_MODEL_PATH: Path to Qwen3.5-FP8 model
+  (default: Qwen/Qwen3.5-397B-A17B-FP8)
diff -- test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py
@@ -0,0 +1,139 @@
+"""MI35x Nightly performance benchmark for Qwen3.5-397B-A17B FP8.
+Tests Qwen3.5-397B-A17B-FP8 (MoE, Hybrid Attention with Gated Delta Networks)
+on 8 GPUs with triton attention backend.
+Registry: nightly-perf-8-gpu-mi35x-qwen35-fp8 suite
+"""
+import os
diff -- test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py
@@ -8,14 +8,20 @@
```

- Reviewed files:
  - tests: `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py` added +139/-0; `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` added +139/-0; `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py` modified +42/-1; `test/registered/amd/accuracy/mi35x/test_qwen35_eval_mi35x.py` modified +36/-3
- Risk and verification: The diff ships test coverage in `test/registered/amd/accuracy/mi30x/test_qwen35_eval_amd.py`, `test/registered/amd/accuracy/mi35x/test_qwen35_eval_mi35x.py`, `test/registered/amd/perf/mi30x/test_qwen35_fp8_perf_amd.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22145 - [Disagg][NIXL] Fix heterogeneous TP KV transfer for non-MLA models (same logic with mooncake, Step 1/2 for Qwen3.5 support)

- Link: https://github.com/sgl-project/sglang/pull/22145
- Status/date: merged / 2026-04-07
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +20/-8, 62 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Disagg][NIXL] Fix heterogeneous TP KV transfer for non-MLA models (same logic with mooncake, Step 1/2 for Qwen3.5 support)"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/disaggregation/nixl/conn.py`; technical summary: Covers "[Disagg][NIXL] Fix heterogeneous TP KV transfer for non-MLA models (same logic with mooncake, Step 1/2 for Qwen3.5 support)"; the main implementation surface is `python/sglang/srt/disaggregation/nixl/conn.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/disaggregation/nixl/conn.py` modified +20/-8 (28 lines); hunks: -477,25 +477,35 @@ def send_kvcache_slice(; -748,7 +758,9 @@ def add_transfer_request(; symbols: send_kvcache_slice, add_transfer_request, touching `send_kvcache_slice, add_transfer_request`.
- Code diff details:
  - `python/sglang/srt/disaggregation/nixl/conn.py` modified +20/-8 (28 lines); hunks: -477,25 +477,35 @@ def send_kvcache_slice(; -748,7 +758,9 @@ def add_transfer_request(; symbols: send_kvcache_slice, add_transfer_request
- Key code excerpts:

```diff
diff -- python/sglang/srt/disaggregation/nixl/conn.py
@@ -477,25 +477,35 @@ def send_kvcache_slice(
-        num_kv_heads = self.kv_args.kv_head_num
-        # Calculate head distribution
-        src_heads_per_rank = num_kv_heads
-        dst_heads_per_rank = num_kv_heads * prefill_tp_size // decode_tp_size
+        # Use total KV head count (not per-rank) for correct head distribution.
+        # Per-rank kv_head_num is max(1, total//tp) which loses info when total < tp.
```

- Reviewed files:
  - runtime: `python/sglang/srt/disaggregation/nixl/conn.py` modified +20/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/disaggregation/nixl/conn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22240 - [Disagg][NIXL] Support Mamba state slice transfer for heterogeneous TP (Step 2/2 for Qwen3.5)

- Link: https://github.com/sgl-project/sglang/pull/22240
- Status/date: merged / 2026-04-07
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +143/-2, 207 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Disagg][NIXL] Support Mamba state slice transfer for heterogeneous TP (Step 2/2 for Qwen3.5)"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/disaggregation/nixl/conn.py`; technical summary: Covers "[Disagg][NIXL] Support Mamba state slice transfer for heterogeneous TP (Step 2/2 for Qwen3.5)"; the main implementation surface is `python/sglang/srt/disaggregation/nixl/conn.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/disaggregation/nixl/conn.py` modified +143/-2 (145 lines); hunks: -84,6 +84,8 @@ class KVArgsRegisterInfo:; -93,6 +95,15 @@ def from_zmq(cls, msg: List[bytes]):; symbols: KVArgsRegisterInfo, from_zmq, _send_mamba_state, touching `KVArgsRegisterInfo, from_zmq, _send_mamba_state`.
- Code diff details:
  - `python/sglang/srt/disaggregation/nixl/conn.py` modified +143/-2 (145 lines); hunks: -84,6 +84,8 @@ class KVArgsRegisterInfo:; -93,6 +95,15 @@ def from_zmq(cls, msg: List[bytes]):; symbols: KVArgsRegisterInfo, from_zmq, _send_mamba_state
- Key code excerpts:

```diff
diff -- python/sglang/srt/disaggregation/nixl/conn.py
@@ -84,6 +84,8 @@ class KVArgsRegisterInfo:
+    dst_state_item_lens: list[int] = dataclasses.field(default_factory=list)
+    dst_state_dim_per_tensor: list[int] = dataclasses.field(default_factory=list)
@@ -93,6 +95,15 @@ def from_zmq(cls, msg: List[bytes]):
+        dst_state_item_lens = []
+        dst_state_dim_per_tensor = []
+        if len(msg) > 12 and len(msg[12]) > 0:
```

- Reviewed files:
  - runtime: `python/sglang/srt/disaggregation/nixl/conn.py` modified +143/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/disaggregation/nixl/conn.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21692 - [Bugfix] [NPU] Qwen3.5 with quantization fix

- Link: https://github.com/sgl-project/sglang/pull/21692
- Status/date: merged / 2026-04-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `cd373667cdfa`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +29/-42, 147 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Bugfix] [NPU] Qwen3.5 with quantization fix"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Bugfix] [NPU] Qwen3.5 with quantization fix"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -881,7 +881,7 @@ def forward(; -1310,7 +1310,7 @@ def load_fused_expert_weights(; symbols: forward, Qwen3_5ForCausalLM, load_fused_expert_weights, Qwen3_5ForConditionalGeneration, touching `forward, Qwen3_5ForCausalLM, load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -881,7 +881,7 @@ def forward(; -1310,7 +1310,7 @@ def load_fused_expert_weights(; symbols: forward, Qwen3_5ForCausalLM, load_fused_expert_weights, Qwen3_5ForConditionalGeneration
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -881,7 +881,7 @@ def forward(
-    if _is_gfx95:
+    if _is_gfx95 or _is_npu:
@@ -1310,7 +1310,7 @@ def load_fused_expert_weights(
-    if _is_gfx95:
+    if _is_gfx95 or _is_npu:
@@ -1447,7 +1447,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/quantization/modelslim/modelslim.py`, `python/sglang/srt/model_loader/loader.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22358 - Enable DFLASH support for additional model backends

- Link: https://github.com/sgl-project/sglang/pull/22358
- Status/date: merged / 2026-04-09
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +152/-5, 299 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Enable DFLASH support for additional model backends"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/kimi_k25.py`, `python/sglang/srt/models/qwen3_next.py`; technical summary: Covers "Enable DFLASH support for additional model backends"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/kimi_k25.py`, `python/sglang/srt/models/qwen3_next.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +34/-5 (39 lines); hunks: -574,8 +574,15 @@ def forward(; -825,10 +832,16 @@ def forward(; symbols: forward, get_layer, get_input_embeddings, set_dflash_layers_to_capture, touching `forward, get_layer, get_input_embeddings`; `python/sglang/srt/models/kimi_k25.py` modified +24/-0 (24 lines); hunks: -849,6 +849,30 @@ def set_eagle3_layers_to_capture(; symbols: set_eagle3_layers_to_capture, set_dflash_layers_to_capture, get_input_embeddings, lm_head, touching `set_eagle3_layers_to_capture, set_dflash_layers_to_capture, get_input_embeddings`; `python/sglang/srt/models/qwen3_next.py` modified +20/-0 (20 lines); hunks: -813,6 +813,11 @@ def set_eagle3_layers_to_capture(self, layers_to_capture: l...; -947,6 +952,9 @@ def forward(; symbols: set_eagle3_layers_to_capture, set_dflash_layers_to_capture, forward, get_embed_and_head, touching `set_eagle3_layers_to_capture, set_dflash_layers_to_capture, forward`; `python/sglang/srt/models/qwen3_moe.py` modified +17/-0 (17 lines); hunks: -924,6 +924,11 @@ def __init__(; -1079,6 +1084,18 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optiona...; symbols: __init__, set_dflash_layers_to_capture, Qwen3MoeForCausalLM, set_eagle3_layers_to_capture, touching `__init__, set_dflash_layers_to_capture, Qwen3MoeForCausalLM`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +34/-5 (39 lines); hunks: -574,8 +574,15 @@ def forward(; -825,10 +832,16 @@ def forward(; symbols: forward, get_layer, get_input_embeddings, set_dflash_layers_to_capture
  - `python/sglang/srt/models/kimi_k25.py` modified +24/-0 (24 lines); hunks: -849,6 +849,30 @@ def set_eagle3_layers_to_capture(; symbols: set_eagle3_layers_to_capture, set_dflash_layers_to_capture, get_input_embeddings, lm_head
  - `python/sglang/srt/models/qwen3_next.py` modified +20/-0 (20 lines); hunks: -813,6 +813,11 @@ def set_eagle3_layers_to_capture(self, layers_to_capture: l...; -947,6 +952,9 @@ def forward(; symbols: set_eagle3_layers_to_capture, set_dflash_layers_to_capture, forward, get_embed_and_head
  - `python/sglang/srt/models/qwen3_moe.py` modified +17/-0 (17 lines); hunks: -924,6 +924,11 @@ def __init__(; -1079,6 +1084,18 @@ def set_eagle3_layers_to_capture(self, layer_ids: Optiona...; symbols: __init__, set_dflash_layers_to_capture, Qwen3MoeForCausalLM, set_eagle3_layers_to_capture
  - `python/sglang/srt/models/qwen3_vl.py` modified +16/-0 (16 lines); hunks: -1122,6 +1122,7 @@ def __init__(; -1246,19 +1247,34 @@ def forward(; symbols: __init__, forward, set_dflash_layers_to_capture, load_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -574,8 +574,15 @@ def forward(
-        hidden_states, residual = self.layer_communicator.prepare_attn(
-            hidden_states, residual, forward_batch
+        hidden_states, residual = (
+            self.layer_communicator.prepare_attn_and_capture_last_layer_outputs(
+                hidden_states,
+                residual,
diff -- python/sglang/srt/models/kimi_k25.py
@@ -849,6 +849,30 @@ def set_eagle3_layers_to_capture(
+    def set_dflash_layers_to_capture(self, layer_ids: List[int]) -> None:
+        """Set the layers to capture for DFLASH draft model training."""
+        if not hasattr(self.language_model, "set_dflash_layers_to_capture"):
+            raise AttributeError(
+                "language_model does not support DFLASH layer capture."
+            )
diff -- python/sglang/srt/models/qwen3_next.py
@@ -813,6 +813,11 @@ def set_eagle3_layers_to_capture(self, layers_to_capture: list[int]):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +34/-5; `python/sglang/srt/models/kimi_k25.py` modified +24/-0; `python/sglang/srt/models/qwen3_next.py` modified +20/-0; `python/sglang/srt/models/qwen3_moe.py` modified +17/-0; `python/sglang/srt/models/qwen3_vl.py` modified +16/-0; `python/sglang/srt/models/gpt_oss.py` modified +15/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/gpt_oss.py`, `python/sglang/srt/models/kimi_k25.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22399 - [CI] Add GLM-5.1 nightly tests and update Qwen3.5 model

- Link: https://github.com/sgl-project/sglang/pull/22399
- Status/date: merged / 2026-04-09
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/8-gpu-models/test_qwen35.py`; associated commits `46c2b7762765`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +82/-6, 131 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CI] Add GLM-5.1 nightly tests and update Qwen3.5 model"; model line: Qwen3.5; category: docs/tests/CI; main diff: `test/registered/8-gpu-models/test_qwen35.py`; technical summary: Covers "[CI] Add GLM-5.1 nightly tests and update Qwen3.5 model"; the main implementation surface is `test/registered/8-gpu-models/test_qwen35.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/8-gpu-models/test_qwen35.py` modified +10/-3 (13 lines); hunks: -9,7 +9,7; -30,6 +30,7 @@ def test_qwen35(self):; symbols: TestQwen35, test_qwen35, touching `TestQwen35, test_qwen35`.
- Code diff details:
  - `test/registered/8-gpu-models/test_qwen35.py` modified +10/-3 (13 lines); hunks: -9,7 +9,7; -30,6 +30,7 @@ def test_qwen35(self):; symbols: TestQwen35, test_qwen35
- Key code excerpts:

```diff
diff -- test/registered/8-gpu-models/test_qwen35.py
@@ -9,7 +9,7 @@
-QWEN35_MODEL_PATH = "Qwen/Qwen3.5-397B-A17B"
+QWEN35_MODEL_PATH = "Qwen/Qwen3.5-397B-A17B-FP8"
@@ -30,6 +30,7 @@ def test_qwen35(self):
+        dp_args = ["--dp=8", "--enable-dp-attention"]
@@ -48,8 +49,14 @@ def test_qwen35(self):
-                extra_args=base_args + mtp_args,
```

- Reviewed files:
  - tests: `test/registered/8-gpu-models/test_qwen35.py` modified +10/-3
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_glm_51_fp8.py`, `test/registered/8-gpu-models/test_qwen35.py`, `test/registered/gb300/test_glm5_fp8.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22312 - Make GDN support non-continuous B/A Tensor input to fix the accuracy regression of Qwen3.5-27B

- Link: https://github.com/sgl-project/sglang/pull/22312
- Status/date: merged / 2026-04-10
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +272/-8, 346 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Make GDN support non-continuous B/A Tensor input to fix the accuracy regression of Qwen3.5-27B"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py`, `python/sglang/srt/layers/attention/fla/fused_gdn_gating.py`, `test/registered/attention/test_gdn_noncontiguous_stride.py`; technical summary: Covers "Make GDN support non-continuous B/A Tensor input to fix the accuracy regression of Qwen3.5-27B"; the main implementation surface is `python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py`, `python/sglang/srt/layers/attention/fla/fused_gdn_gating.py`, `test/registered/attention/test_gdn_noncontiguous_stride.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py` modified +9/-6 (15 lines); hunks: -30,6 +30,7 @@ def fused_sigmoid_gating_delta_rule_update_kernel(; -81,10 +82,10 @@ def fused_sigmoid_gating_delta_rule_update_kernel(; symbols: fused_sigmoid_gating_delta_rule_update_kernel, fused_sigmoid_gating_delta_rule_update, touching `fused_sigmoid_gating_delta_rule_update_kernel, fused_sigmoid_gating_delta_rule_update`; `python/sglang/srt/layers/attention/fla/fused_gdn_gating.py` modified +8/-2 (10 lines); hunks: -16,6 +16,8 @@ def fused_gdn_gating_kernel(; -26,8 +28,8 @@ def fused_gdn_gating_kernel(; symbols: fused_gdn_gating_kernel, fused_gdn_gating, touching `fused_gdn_gating_kernel, fused_gdn_gating`; `test/registered/attention/test_gdn_noncontiguous_stride.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: _make_noncontiguous_ab, TestFusedGdnGatingNonContiguous, _run_test, test_small, touching `_make_noncontiguous_ab, TestFusedGdnGatingNonContiguous, _run_test`.
- Code diff details:
  - `python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py` modified +9/-6 (15 lines); hunks: -30,6 +30,7 @@ def fused_sigmoid_gating_delta_rule_update_kernel(; -81,10 +82,10 @@ def fused_sigmoid_gating_delta_rule_update_kernel(; symbols: fused_sigmoid_gating_delta_rule_update_kernel, fused_sigmoid_gating_delta_rule_update
  - `python/sglang/srt/layers/attention/fla/fused_gdn_gating.py` modified +8/-2 (10 lines); hunks: -16,6 +16,8 @@ def fused_gdn_gating_kernel(; -26,8 +28,8 @@ def fused_gdn_gating_kernel(; symbols: fused_gdn_gating_kernel, fused_gdn_gating
  - `test/registered/attention/test_gdn_noncontiguous_stride.py` added +255/-0 (255 lines); hunks: -0,0 +1,255; symbols: _make_noncontiguous_ab, TestFusedGdnGatingNonContiguous, _run_test, test_small
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py
@@ -30,6 +30,7 @@ def fused_sigmoid_gating_delta_rule_update_kernel(
+    stride_a,
@@ -81,10 +82,10 @@ def fused_sigmoid_gating_delta_rule_update_kernel(
-        p_a = a + (bos * HV + i_hv) * K + o_k
+        p_a = a + bos * stride_a + i_hv * K + o_k
-        p_a = a + bos * HV + i_hv
+        p_a = a + bos * stride_a + i_hv
diff -- python/sglang/srt/layers/attention/fla/fused_gdn_gating.py
@@ -16,6 +16,8 @@ def fused_gdn_gating_kernel(
+    stride_a,
+    stride_b,
@@ -26,8 +28,8 @@ def fused_gdn_gating_kernel(
-    blk_a = tl.load(a + off, mask=mask)
-    blk_b = tl.load(b + off, mask=mask)
+    blk_a = tl.load(a + i_b * stride_a + head_off, mask=mask)
diff -- test/registered/attention/test_gdn_noncontiguous_stride.py
@@ -0,0 +1,255 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/attention/fla/fused_sigmoid_gating_recurrent.py` modified +9/-6; `python/sglang/srt/layers/attention/fla/fused_gdn_gating.py` modified +8/-2
  - tests: `test/registered/attention/test_gdn_noncontiguous_stride.py` added +255/-0
- Risk and verification: The diff ships test coverage in `test/registered/attention/test_gdn_noncontiguous_stride.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20736 - [AMD] Enable share expert fusion with router experts for Qwen3.5 BF16 & FP8

- Link: https://github.com/sgl-project/sglang/pull/20736
- Status/date: merged / 2026-04-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `ea05ea5abed1`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +218/-8, 383 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Enable share expert fusion with router experts for Qwen3.5 BF16 & FP8"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[AMD] Enable share expert fusion with router experts for Qwen3.5 BF16 & FP8"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +110/-3 (113 lines); hunks: -86,9 +86,11; -100,6 +102,8; symbols: __init__, _get_num_fused_shared_experts, get_embed_and_head, touching `__init__, _get_num_fused_shared_experts, get_embed_and_head`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +110/-3 (113 lines); hunks: -86,9 +86,11; -100,6 +102,8; symbols: __init__, _get_num_fused_shared_experts, get_embed_and_head
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -86,9 +86,11 @@
+    get_bool_env_var,
+    is_hip,
@@ -100,6 +102,8 @@
+_is_hip = is_hip()
+_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
@@ -528,6 +532,7 @@ def __init__(
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +110/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen2_moe.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22948 - [AMD] Qwen3.5 MXFP4 breaks after shared expert fusion is enabled

- Link: https://github.com/sgl-project/sglang/pull/22948
- Status/date: merged / 2026-04-16
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +17/-1, 39 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Qwen3.5 MXFP4 breaks after shared expert fusion is enabled"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen2_moe.py`; technical summary: Covers "[AMD] Qwen3.5 MXFP4 breaks after shared expert fusion is enabled"; the main implementation surface is `python/sglang/srt/models/qwen2_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen2_moe.py` modified +17/-1 (18 lines); hunks: -108,6 +108,7; -120,6 +121,20 @@ def can_fuse_shared_expert(; symbols: can_fuse_shared_expert, __init__, touching `can_fuse_shared_expert, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen2_moe.py` modified +17/-1 (18 lines); hunks: -108,6 +108,7; -120,6 +121,20 @@ def can_fuse_shared_expert(; symbols: can_fuse_shared_expert, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen2_moe.py
@@ -108,6 +108,7 @@
+    quant_config: Optional[QuantizationConfig],
@@ -120,6 +121,20 @@ def can_fuse_shared_expert(
+    # If the shared expert is excluded from quantization (stored as FP32 in the
+    # checkpoint), fusing it into the quantized MoE weight tensor requires online
+    # quantization which is not supported. Disable fusion in this case.
+    if quant_config is not None:
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen2_moe.py` modified +17/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen2_moe.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22913 - test(4-gpu-b200): split test_qwen35_models.py + bump partitions 5→6

- Link: https://github.com/sgl-project/sglang/pull/22913
- Status/date: merged / 2026-04-17
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +184/-247, 448 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "test(4-gpu-b200): split test_qwen35_models.py + bump partitions 5→6"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/4-gpu-models/test_qwen35_models.py`, `test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py`, `test/registered/4-gpu-models/test_qwen35_fp4_triton.py`; technical summary: Covers "test(4-gpu-b200): split test_qwen35_models.py + bump partitions 5→6"; the main implementation surface is `test/registered/4-gpu-models/test_qwen35_models.py`, `test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py`, `test/registered/4-gpu-models/test_qwen35_fp4_triton.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/4-gpu-models/test_qwen35_models.py` removed +0/-245 (245 lines); hunks: -1,245 +0,0; symbols: TestQwen35FP4, test_gsm8k, TestQwen35FP4MTP, setUpClass, touching `TestQwen35FP4, test_gsm8k, TestQwen35FP4MTP`; `test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: TestQwen35FP4MTPV2, setUpClass, tearDownClass, test_gsm8k, touching `TestQwen35FP4MTPV2, setUpClass, tearDownClass`; `test/registered/4-gpu-models/test_qwen35_fp4_triton.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: TestQwen35FP4, test_gsm8k, touching `TestQwen35FP4, test_gsm8k`; `.github/workflows/pr-test.yml` modified +2/-2 (4 lines); hunks: -1232,7 +1232,7 @@ jobs:; -1263,7 +1263,7 @@ jobs:.
- Code diff details:
  - `test/registered/4-gpu-models/test_qwen35_models.py` removed +0/-245 (245 lines); hunks: -1,245 +0,0; symbols: TestQwen35FP4, test_gsm8k, TestQwen35FP4MTP, setUpClass
  - `test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: TestQwen35FP4MTPV2, setUpClass, tearDownClass, test_gsm8k
  - `test/registered/4-gpu-models/test_qwen35_fp4_triton.py` added +77/-0 (77 lines); hunks: -0,0 +1,77; symbols: TestQwen35FP4, test_gsm8k
  - `.github/workflows/pr-test.yml` modified +2/-2 (4 lines); hunks: -1232,7 +1232,7 @@ jobs:; -1263,7 +1263,7 @@ jobs:
- Key code excerpts:

```diff
diff -- test/registered/4-gpu-models/test_qwen35_models.py
@@ -1,245 +0,0 @@
-import unittest
-from types import SimpleNamespace
-import requests
-from sglang.srt.environ import envs
-from sglang.srt.utils import kill_process_tree
-from sglang.test.accuracy_test_runner import AccuracyTestParams
diff -- test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py
@@ -0,0 +1,105 @@
+import unittest
+from types import SimpleNamespace
+import requests
+from sglang.srt.environ import envs
+from sglang.srt.utils import kill_process_tree
+from sglang.test.ci.ci_register import register_cuda_ci
diff -- test/registered/4-gpu-models/test_qwen35_fp4_triton.py
@@ -0,0 +1,77 @@
```

- Reviewed files:
  - tests: `test/registered/4-gpu-models/test_qwen35_models.py` removed +0/-245; `test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py` added +105/-0; `test/registered/4-gpu-models/test_qwen35_fp4_triton.py` added +77/-0
  - ci: `.github/workflows/pr-test.yml` modified +2/-2
- Risk and verification: The diff ships test coverage in `test/registered/4-gpu-models/test_qwen35_fp4_mtp_v2.py`, `test/registered/4-gpu-models/test_qwen35_fp4_triton.py`, `test/registered/4-gpu-models/test_qwen35_models.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23034 - docs: fix links, add Qwen3.6, update Qwen3.5/GLM-5 docs

- Link: https://github.com/sgl-project/sglang/pull/23034
- Status/date: merged / 2026-04-17
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 73 files, +2214/-215, 3198 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs: fix links, add Qwen3.6, update Qwen3.5/GLM-5 docs"; model line: Qwen3.5; category: bug fix; main diff: `docs_new/docs/advanced_features/separate_reasoning.mdx`, `docs_new/docs/advanced_features/tool_parser.mdx`, `docs_new/docs/advanced_features/dp_dpa_smg_guide.mdx`; technical summary: Covers "docs: fix links, add Qwen3.6, update Qwen3.5/GLM-5 docs"; the main implementation surface is `docs_new/docs/advanced_features/separate_reasoning.mdx`, `docs_new/docs/advanced_features/tool_parser.mdx`, `docs_new/docs/advanced_features/dp_dpa_smg_guide.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/docs/advanced_features/separate_reasoning.mdx` modified +2/-3 (5 lines); hunks: -207,7 +207,7 @@ print_highlight("==== Text ===="); -226,7 +226,7 @@ print_highlight("==== Original Output ===="); `docs_new/docs/advanced_features/tool_parser.mdx` modified +1/-2 (3 lines); hunks: -718,7 +718,7 @@ for tool_call in tool_calls:; -738,4 +738,3 @@ terminate_process(server_process); symbols: NewModelDetector, that, touching `NewModelDetector, that`; `docs_new/docs/advanced_features/dp_dpa_smg_guide.mdx` added +509/-0 (509 lines); hunks: -0,0 +1,509; `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` added +471/-0 (471 lines); hunks: -0,0 +1,471.
- Code diff details:
  - `docs_new/docs/advanced_features/separate_reasoning.mdx` modified +2/-3 (5 lines); hunks: -207,7 +207,7 @@ print_highlight("==== Text ===="); -226,7 +226,7 @@ print_highlight("==== Original Output ====")
  - `docs_new/docs/advanced_features/tool_parser.mdx` modified +1/-2 (3 lines); hunks: -718,7 +718,7 @@ for tool_call in tool_calls:; -738,4 +738,3 @@ terminate_process(server_process); symbols: NewModelDetector, that
  - `docs_new/docs/advanced_features/dp_dpa_smg_guide.mdx` added +509/-0 (509 lines); hunks: -0,0 +1,509
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` added +471/-0 (471 lines); hunks: -0,0 +1,471
  - `docs_new/docs/advanced_features/piecewise_cuda_graph.mdx` added +299/-0 (299 lines); hunks: -0,0 +1,299; symbols: per_token_group_quant_8bit, add
- Key code excerpts:

```diff
diff -- docs_new/docs/advanced_features/separate_reasoning.mdx
@@ -207,7 +207,7 @@ print_highlight("==== Text ====")
-The reasoning separation is enable by default when specify .
+The reasoning separation is enable by default when specify .
@@ -226,7 +226,7 @@ print_highlight("==== Original Output ====")
-### SGLang Native API
+### SGLang Native API
@@ -315,4 +315,3 @@ llm.shutdown()
diff -- docs_new/docs/advanced_features/tool_parser.mdx
@@ -718,7 +718,7 @@ for tool_call in tool_calls:
-> **Note:**
+> **Note:**
@@ -738,4 +738,3 @@ terminate_process(server_process)
diff -- docs_new/docs/advanced_features/dp_dpa_smg_guide.mdx
@@ -0,0 +1,509 @@
+---
+title: "DP, DPA and SGLang DP Router"
+metatags:
```

- Reviewed files:
  - docs: `docs_new/docs/advanced_features/separate_reasoning.mdx` modified +2/-3; `docs_new/docs/advanced_features/tool_parser.mdx` modified +1/-2; `docs_new/docs/advanced_features/dp_dpa_smg_guide.mdx` added +509/-0; `docs_new/cookbook/autoregressive/Qwen/Qwen3.6.mdx` added +471/-0; `docs_new/docs/advanced_features/piecewise_cuda_graph.mdx` added +299/-0; `docs_new/docs/advanced_features/server_arguments.mdx` modified +241/-45
- Risk and verification: This is mostly docs/examples in `docs_new/.gitignore`, `docs_new/cookbook/autoregressive/GLM/GLM-5.mdx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #22431 - Fix Qwen3.5 video processing when passing video_data in "processor_output" format

- Link: https://github.com/sgl-project/sglang/pull/22431
- Status/date: merged / 2026-04-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Qwen3.5 video processing when passing video_data in "processor_output" format"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/multimodal/processors/qwen_vl.py`; technical summary: Covers "Fix Qwen3.5 video processing when passing video_data in "processor_output" format"; the main implementation surface is `python/sglang/srt/multimodal/processors/qwen_vl.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/multimodal/processors/qwen_vl.py` modified +1/-1 (2 lines); hunks: -162,7 +162,7 @@ async def preprocess_video(; symbols: preprocess_video, touching `preprocess_video`.
- Code diff details:
  - `python/sglang/srt/multimodal/processors/qwen_vl.py` modified +1/-1 (2 lines); hunks: -162,7 +162,7 @@ async def preprocess_video(; symbols: preprocess_video
- Key code excerpts:

```diff
diff -- python/sglang/srt/multimodal/processors/qwen_vl.py
@@ -162,7 +162,7 @@ async def preprocess_video(
-        return vr
+        return vr, None
```

- Reviewed files:
  - runtime: `python/sglang/srt/multimodal/processors/qwen_vl.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/multimodal/processors/qwen_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22908 - [AMD] Resolve Qwen3.5 MTP (speculative decoding) radix cache conflict.

- Link: https://github.com/sgl-project/sglang/pull/22908
- Status/date: merged / 2026-04-21
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +14/-4, 25 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Resolve Qwen3.5 MTP (speculative decoding) radix cache conflict."; model line: Qwen3.5; category: model implementation change; main diff: `python/sglang/srt/server_args.py`; technical summary: Covers "[AMD] Resolve Qwen3.5 MTP (speculative decoding) radix cache conflict."; the main implementation surface is `python/sglang/srt/server_args.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/server_args.py` modified +14/-4 (18 lines); hunks: -2326,10 +2326,20 @@ def _handle_mamba_radix_cache(; symbols: _handle_mamba_radix_cache, _handle_sampling_backend, touching `_handle_mamba_radix_cache, _handle_sampling_backend`.
- Code diff details:
  - `python/sglang/srt/server_args.py` modified +14/-4 (18 lines); hunks: -2326,10 +2326,20 @@ def _handle_mamba_radix_cache(; symbols: _handle_mamba_radix_cache, _handle_sampling_backend
- Key code excerpts:

```diff
diff -- python/sglang/srt/server_args.py
@@ -2326,10 +2326,20 @@ def _handle_mamba_radix_cache(
-                    raise ValueError(
-                        f"Speculative decoding for {model_arch} is not compatible with radix cache when using --mamba-scheduler-strategy no_buffer."
-                        "To use radix cache with speculative decoding, please use --mamba-scheduler-strategy extra_buffer and set SGLANG_ENABLE_SPEC_V2=1."
-                    )
+                    if is_hip():
+                        # On ROCm, extra_buffer is unsupported.
```

- Reviewed files:
  - runtime: `python/sglang/srt/server_args.py` modified +14/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/server_args.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22493 - Add MambaPool kvcache offloading during retraction

- Link: https://github.com/sgl-project/sglang/pull/22493
- Status/date: merged / 2026-04-22
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +193/-16, 311 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add MambaPool kvcache offloading during retraction"; model line: Qwen3.5; category: docs/tests/CI; main diff: `test/registered/unit/mem_cache/test_mamba_unittest.py`, `python/sglang/srt/mem_cache/memory_pool.py`, `python/sglang/srt/mem_cache/allocator.py`; technical summary: Covers "Add MambaPool kvcache offloading during retraction"; the main implementation surface is `test/registered/unit/mem_cache/test_mamba_unittest.py`, `python/sglang/srt/mem_cache/memory_pool.py`, `python/sglang/srt/mem_cache/allocator.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/unit/mem_cache/test_mamba_unittest.py` modified +123/-0 (123 lines); hunks: -388,6 +388,129 @@ def make_dummy_req():; symbols: make_dummy_req, test_mamba_pool_cpu_offload, test_hybrid_kv_pool_cpu_offload, test_insert_prev_prefix_len, touching `make_dummy_req, test_mamba_pool_cpu_offload, test_hybrid_kv_pool_cpu_offload`; `python/sglang/srt/mem_cache/memory_pool.py` modified +43/-6 (49 lines); hunks: -388,6 +388,28 @@ def fork_from(self, src_index: torch.Tensor) -> Optional[to...; -728,10 +750,10 @@ def set_kv_buffer(; symbols: fork_from, get_cpu_copy, load_cpu_copy, get_contiguous_buf_infos, touching `fork_from, get_cpu_copy, load_cpu_copy`; `python/sglang/srt/mem_cache/allocator.py` modified +8/-8 (16 lines); hunks: -164,11 +164,11 @@ def free(self, free_index: torch.Tensor):; -512,8 +512,8 @@ def clear(self):; symbols: free, get_cpu_copy, load_cpu_copy, touching `free, get_cpu_copy, load_cpu_copy`; `python/sglang/srt/managers/scheduler.py` modified +11/-0 (11 lines); hunks: -2681,11 +2681,20 @@ def update_running_batch(self, batch: ScheduleBatch) ->...; -2715,6 +2724,8 @@ def update_running_batch(self, batch: ScheduleBatch) -> Op...; symbols: update_running_batch, touching `update_running_batch`.
- Code diff details:
  - `test/registered/unit/mem_cache/test_mamba_unittest.py` modified +123/-0 (123 lines); hunks: -388,6 +388,129 @@ def make_dummy_req():; symbols: make_dummy_req, test_mamba_pool_cpu_offload, test_hybrid_kv_pool_cpu_offload, test_insert_prev_prefix_len
  - `python/sglang/srt/mem_cache/memory_pool.py` modified +43/-6 (49 lines); hunks: -388,6 +388,28 @@ def fork_from(self, src_index: torch.Tensor) -> Optional[to...; -728,10 +750,10 @@ def set_kv_buffer(; symbols: fork_from, get_cpu_copy, load_cpu_copy, get_contiguous_buf_infos
  - `python/sglang/srt/mem_cache/allocator.py` modified +8/-8 (16 lines); hunks: -164,11 +164,11 @@ def free(self, free_index: torch.Tensor):; -512,8 +512,8 @@ def clear(self):; symbols: free, get_cpu_copy, load_cpu_copy
  - `python/sglang/srt/managers/scheduler.py` modified +11/-0 (11 lines); hunks: -2681,11 +2681,20 @@ def update_running_batch(self, batch: ScheduleBatch) ->...; -2715,6 +2724,8 @@ def update_running_batch(self, batch: ScheduleBatch) -> Op...; symbols: update_running_batch
  - `python/sglang/srt/managers/schedule_batch.py` modified +8/-2 (10 lines); hunks: -1241,13 +1241,19 @@ def offload_kv_cache(self, req_to_token_pool, token_to_k...; symbols: offload_kv_cache, load_kv_cache, log_time_stats
- Key code excerpts:

```diff
diff -- test/registered/unit/mem_cache/test_mamba_unittest.py
@@ -388,6 +388,129 @@ def make_dummy_req():
+    def test_mamba_pool_cpu_offload(self):
+        """MambaPool.get_cpu_copy / load_cpu_copy round-trips conv and temporal state."""
+        _, _, req_to_token_pool, _ = self._setup_tree_and_allocator()
+        mamba_pool = req_to_token_pool.mamba_pool
+        n = 3
+        indices = mamba_pool.alloc(n)
diff -- python/sglang/srt/mem_cache/memory_pool.py
@@ -388,6 +388,28 @@ def fork_from(self, src_index: torch.Tensor) -> Optional[torch.Tensor]:
+    def get_cpu_copy(self, indices, **kwargs):
+        torch.cuda.synchronize()
+        conv_cpu = [
+            conv[:, indices].to("cpu", non_blocking=True)
+            for conv in self.mamba_cache.conv
+        ]
diff -- python/sglang/srt/mem_cache/allocator.py
@@ -164,11 +164,11 @@ def free(self, free_index: torch.Tensor):
```

- Reviewed files:
  - tests: `test/registered/unit/mem_cache/test_mamba_unittest.py` modified +123/-0
  - runtime: `python/sglang/srt/mem_cache/memory_pool.py` modified +43/-6; `python/sglang/srt/mem_cache/allocator.py` modified +8/-8; `python/sglang/srt/managers/scheduler.py` modified +11/-0; `python/sglang/srt/managers/schedule_batch.py` modified +8/-2
- Risk and verification: The diff ships test coverage in `test/registered/unit/mem_cache/test_mamba_unittest.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23467 - fix: dot-boundary match in is_layer_skipped for FP8 modules_to_not_convert

- Link: https://github.com/sgl-project/sglang/pull/23467
- Status/date: merged / 2026-04-22
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +31/-4, 63 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix: dot-boundary match in is_layer_skipped for FP8 modules_to_not_convert"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/layers/quantization/utils.py`; technical summary: Covers "fix: dot-boundary match in is_layer_skipped for FP8 modules_to_not_convert"; the main implementation surface is `python/sglang/srt/layers/quantization/utils.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/quantization/utils.py` modified +31/-4 (35 lines); hunks: -43,6 +43,28 @@ def __getattr__(self, name):; -56,16 +78,19 @@ def is_layer_skipped(; symbols: __getattr__, _module_path_match, is_layer_skipped, touching `__getattr__, _module_path_match, is_layer_skipped`.
- Code diff details:
  - `python/sglang/srt/layers/quantization/utils.py` modified +31/-4 (35 lines); hunks: -43,6 +43,28 @@ def __getattr__(self, name):; -56,16 +78,19 @@ def is_layer_skipped(; symbols: __getattr__, _module_path_match, is_layer_skipped
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/quantization/utils.py
@@ -43,6 +43,28 @@ def __getattr__(self, name):
+def _module_path_match(ignored: str, prefix: str) -> bool:
+    # Match on dotted module-path boundaries so that `mlp.gate` does NOT
+    # match `mlp.gate_up_proj`. Needed for quant configs (e.g. Qwen3.6-FP8)
+    # whose `modules_to_not_convert` lists MoE-template names like `mlp.gate`
+    # that collide with fused dense MLP names by plain substring.
+    if ignored == prefix:
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/quantization/utils.py` modified +31/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/quantization/utils.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23575 - [AMD] fused qk gemma norm kernels to reduce four kernels

- Link: https://github.com/sgl-project/sglang/pull/23575
- Status/date: merged / 2026-04-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `393252f5141c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +105/-1, 140 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +10/-1 (11 lines); hunks: -79,6 +79,7; -106,7 +107,6; symbols: _apply_qk_norm, touching `_apply_qk_norm`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +10/-1 (11 lines); hunks: -79,6 +79,7; -106,7 +107,6; symbols: _apply_qk_norm
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -79,6 +79,7 @@
+from sglang.srt.models.utils import fused_qk_gemma_rmsnorm
@@ -106,7 +107,6 @@
@@ -791,6 +791,15 @@ def _apply_qk_norm(
+        elif _is_hip:
+            q_by_head, k_by_head = fused_qk_gemma_rmsnorm(
+                q,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +10/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #19484 - [CPU] Add Qwen3.5 model optimization for CPU

- Link: https://github.com/sgl-project/sglang/pull/19484
- Status/date: merged / 2026-04-26
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `10fd0faccd85`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 20 files, +768/-209, 1454 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CPU] Add Qwen3.5 model optimization for CPU"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[CPU] Add Qwen3.5 model optimization for CPU"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +37/-4 (41 lines); hunks: -124,8 +124,16 @@ def __init__(; -321,7 +329,20 @@ def weight_loader(param, loaded_weight, loaded_shard_id=None):; symbols: __init__, weight_loader, forward, load_weights, touching `__init__, weight_loader, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +37/-4 (41 lines); hunks: -124,8 +124,16 @@ def __init__(; -321,7 +329,20 @@ def weight_loader(param, loaded_weight, loaded_shard_id=None):; symbols: __init__, weight_loader, forward, load_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -124,8 +124,16 @@ def __init__(
-        self.num_v_heads = config.linear_num_value_heads
-        self.num_k_heads = config.linear_num_key_heads
+        self.num_v_heads = (
+            config.linear_num_value_heads
+            if not _is_cpu
+            else config.linear_num_value_heads_cpu
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +37/-4
- Risk and verification: The diff ships test coverage in `test/srt/cpu/test_mamba.py`, `test/srt/cpu/test_qwen3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #20918 - [NPU] Support MTP for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/20918
- Status/date: merged / 2026-04-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `32c3513816b0`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 10 files, +809/-10, 963 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] Support MTP for Qwen3.5"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_5_mtp.py`; technical summary: Covers "[NPU] Support MTP for Qwen3.5"; the main implementation surface is `python/sglang/srt/models/qwen3_5_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_mtp.py` modified +23/-1 (24 lines); hunks: -15,13 +15,15; -31,7 +33,8; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +23/-1 (24 lines); hunks: -15,13 +15,15; -31,7 +33,8; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -15,13 +15,15 @@
+from contextlib import ExitStack
+from sglang.srt.environ import envs
@@ -31,7 +33,8 @@
-from sglang.srt.utils import add_prefix
+from sglang.srt.server_args import get_global_server_args
+from sglang.srt.utils import add_prefix, is_npu
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +23/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/environ.py`, `python/sglang/srt/hardware_backend/npu/attention/ascend_gdn_backend.py`, `python/sglang/srt/hardware_backend/npu/attention/ascend_hybrid_linear_attn_backend.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23471 - [Fix] NVFP4 qwen3.5 quant error fix by add packed_modules_mapping

- Link: https://github.com/sgl-project/sglang/pull/23471
- Status/date: merged / 2026-04-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `9814cc89ce03`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +11/-13, 45 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Fix] NVFP4 qwen3.5 quant error fix by add packed_modules_mapping"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[Fix] NVFP4 qwen3.5 quant error fix by add packed_modules_mapping"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +11/-13 (24 lines); hunks: -900,13 +900,12 @@ def forward(; -1345,9 +1344,9 @@ def load_fused_expert_weights(; symbols: forward, Qwen3_5ForCausalLM, __init__, load_fused_expert_weights, touching `forward, Qwen3_5ForCausalLM, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +11/-13 (24 lines); hunks: -900,13 +900,12 @@ def forward(; -1345,9 +1344,9 @@ def load_fused_expert_weights(; symbols: forward, Qwen3_5ForCausalLM, __init__, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -900,13 +900,12 @@ def forward(
-    if _is_gfx95 or _is_npu:
-        packed_modules_mapping = {
-            "qkv_proj": ["q_proj", "k_proj", "v_proj"],
-            "gate_up_proj": ["gate_proj", "up_proj"],
-            "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
-            "in_proj_ba": ["in_proj_b", "in_proj_a"],
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +11/-13
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23815 - [NPU] Fix DeepEP LL dispatch BF16 flag and skip triton kernel on NPU for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/23815
- Status/date: merged / 2026-04-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `08699bb1b2d3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +12/-2, 37 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] Fix DeepEP LL dispatch BF16 flag and skip triton kernel on NPU for Qwen3.5"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[NPU] Fix DeepEP LL dispatch BF16 flag and skip triton kernel on NPU for Qwen3.5"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +7/-1 (8 lines); hunks: -464,7 +464,11 @@ def forward(; -488,6 +492,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +7/-1 (8 lines); hunks: -464,7 +464,11 @@ def forward(; -488,6 +492,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -464,7 +464,11 @@ def forward(
-        if self.num_v_heads // self.num_k_heads in [1, 2, 4] and not _is_cpu:
+        if (
+            self.num_v_heads // self.num_k_heads in [1, 2, 4]
+            and not _is_cpu
+            and not _is_npu
+        ):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +7/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23062 - [bugfix]fix(qwen3_5): broadcast per-tensor scale in _make_packed_weight_loader for FP8 models

- Link: https://github.com/sgl-project/sglang/pull/23062
- Status/date: merged / 2026-04-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`; associated commits `936c9c235596`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +220/-7, 235 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[bugfix]fix(qwen3_5): broadcast per-tensor scale in _make_packed_weight_loader for FP8 models"; model line: Qwen3.5; category: bug fix; main diff: `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`, `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[bugfix]fix(qwen3_5): broadcast per-tensor scale in _make_packed_weight_loader for FP8 models"; the main implementation surface is `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`, `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: _make_mock_module, _make_per_tensor_scale_param, TestMakePackedWeightLoader, test_scalar_weight_broadcast, touching `_make_mock_module, _make_per_tensor_scale_param, TestMakePackedWeightLoader`; `python/sglang/srt/models/qwen3_5.py` modified +4/-7 (11 lines); hunks: -320,13 +320,10 @@ def weight_loader(param, loaded_weight, loaded_shard_id=No...; symbols: weight_loader, touching `weight_loader`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py` added +216/-0 (216 lines); hunks: -0,0 +1,216; symbols: _make_mock_module, _make_per_tensor_scale_param, TestMakePackedWeightLoader, test_scalar_weight_broadcast
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-7 (11 lines); hunks: -320,13 +320,10 @@ def weight_loader(param, loaded_weight, loaded_shard_id=No...; symbols: weight_loader
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_packed_weight_loader.py
@@ -0,0 +1,216 @@
+"""
+Unit tests for Qwen3_5GatedDeltaNet._make_packed_weight_loader.
+Validates that per-tensor FP8 scales (scalar or single-element tensors)
+are broadcast to every logical shard, while normal multi-element weights
+are split correctly.
+Regression test for https://github.com/sgl-project/sglang/issues/23051
diff -- python/sglang/srt/models/qwen3_5.py
@@ -320,13 +320,10 @@ def weight_loader(param, loaded_weight, loaded_shard_id=None):
-                if len(loaded_weight.shape) == 0:
-                    # Scalar only makes sense for a single logical shard.
-                    assert len(split_sizes) == 1 and split_sizes[0] == 1, (
-                        f"Unexpected scalar for tuple shard load: "
-                        f"{loaded_shard_id=}, {split_sizes=}"
-                    )
```

- Reviewed files:
  - tests: `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py` added +216/-0
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-7
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23594 - LoRA support for qwen3.5 and nemotron3

- Link: https://github.com/sgl-project/sglang/pull/23594
- Status/date: merged / 2026-04-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py`; associated commits `c8c1c9261d72`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 21 files, +1131/-127, 1734 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "LoRA support for qwen3.5 and nemotron3"; model line: Qwen3.5; category: docs/tests/CI; main diff: `python/sglang/srt/models/qwen3_5.py`, `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py`; technical summary: Covers "LoRA support for qwen3.5 and nemotron3"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`, `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +76/-0 (76 lines); hunks: -945,6 +945,65 @@ class Qwen3_5ForCausalLM(nn.Module):; -1386,6 +1445,8 @@ class Qwen3_5ForConditionalGeneration(Qwen3VLForConditiona...; symbols: Qwen3_5ForCausalLM, get_hidden_dim, __init__, Qwen3_5ForConditionalGeneration, touching `Qwen3_5ForCausalLM, get_hidden_dim, __init__`; `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: kl_v2, get_prompt_logprobs, TestLoRAQwen3_5_35B_A3B_LogprobDiff, test_lora_qwen3_5_35b_a3b_logprob_accuracy, touching `kl_v2, get_prompt_logprobs, TestLoRAQwen3_5_35B_A3B_LogprobDiff`; `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: kl_v2, get_prompt_logprobs, TestLoRAQwen3_5_4BLogprobDiff, test_lora_qwen3_5_4b_logprob_accuracy, touching `kl_v2, get_prompt_logprobs, TestLoRAQwen3_5_4BLogprobDiff`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +76/-0 (76 lines); hunks: -945,6 +945,65 @@ class Qwen3_5ForCausalLM(nn.Module):; -1386,6 +1445,8 @@ class Qwen3_5ForConditionalGeneration(Qwen3VLForConditiona...; symbols: Qwen3_5ForCausalLM, get_hidden_dim, __init__, Qwen3_5ForConditionalGeneration
  - `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: kl_v2, get_prompt_logprobs, TestLoRAQwen3_5_35B_A3B_LogprobDiff, test_lora_qwen3_5_35b_a3b_logprob_accuracy
  - `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` added +146/-0 (146 lines); hunks: -0,0 +1,146; symbols: kl_v2, get_prompt_logprobs, TestLoRAQwen3_5_4BLogprobDiff, test_lora_qwen3_5_4b_logprob_accuracy
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -945,6 +945,65 @@ class Qwen3_5ForCausalLM(nn.Module):
+    supported_lora_modules = [
+        "qkv_proj",
+        "o_proj",
+        "out_proj",
+        "in_proj_qkvz",
+        "gate_up_proj",
diff -- test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py
@@ -0,0 +1,157 @@
+# Copyright 2023-2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py
@@ -0,0 +1,146 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +76/-0
  - tests: `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` added +157/-0; `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` added +146/-0
- Risk and verification: The diff ships test coverage in `test/registered/lora/test_chunked_sgmv_backend.py`, `test/registered/lora/test_lora_nemotron_3_super_120b_a12b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23146 - [AMD] Enable EAGLE speculative decoding for Qwen3.5 FP8 and MXFP4 models with aiter's unified attention

- Link: https://github.com/sgl-project/sglang/pull/23146
- Status/date: merged / 2026-05-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `c2db19ffa40e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +588/-148, 964 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Enable EAGLE speculative decoding for Qwen3.5 FP8 and MXFP4 models with aiter's unified attention"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5_mtp.py`; technical summary: Covers "[AMD] Enable EAGLE speculative decoding for Qwen3.5 FP8 and MXFP4 models with aiter's unified attention"; the main implementation surface is `python/sglang/srt/models/qwen3_5_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_mtp.py` modified +12/-0 (12 lines); hunks: -62,6 +62,18 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +12/-0 (12 lines); hunks: -62,6 +62,18 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -62,6 +62,18 @@ def __init__(
+        # Quark-quantized Qwen3.5 MXFP4 checkpoints ship the MTP module in
+        # bf16; every `mtp.*` layer appears under the quantization exclude
+        # list. Detect that and skip quantization here so linear/MoE weight
+        # loaders allocate bf16 shapes (see sgl-project/sglang#23113).
+        if quant_config and quant_config.get_name() == "quark":
+            exclude_layers = getattr(quant_config, "exclude_layers", [])
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +12/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/layers/attention/triton_ops/aiter_unified_attention.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #24906 - Support Qwen3.5 NVFP4 MTP DeepEP

- Link: https://github.com/sgl-project/sglang/pull/24906
- Status/date: merged / 2026-05-15
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +58/-5, 137 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Support Qwen3.5 NVFP4 MTP DeepEP"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`; technical summary: Covers "Support Qwen3.5 NVFP4 MTP DeepEP"; the main implementation surface is `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +47/-2 (49 lines); hunks: -4,6 +4,7; -137,17 +138,23 @@ def __init__(; symbols: __init__, run_moe_core, forward_aiter, forward_unquantized_deepep_ll, touching `__init__, run_moe_core, forward_aiter`; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +6/-2 (8 lines); hunks: -105,8 +105,12 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +4/-1 (5 lines); hunks: -625,16 +625,19 @@ def _dispatch_core(; symbols: _dispatch_core, touching `_dispatch_core`; `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py` modified +1/-0 (1 lines); hunks: -98,6 +98,7 @@ def __init__(self):; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +47/-2 (49 lines); hunks: -4,6 +4,7; -137,17 +138,23 @@ def __init__(; symbols: __init__, run_moe_core, forward_aiter, forward_unquantized_deepep_ll
  - `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +6/-2 (8 lines); hunks: -105,8 +105,12 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +4/-1 (5 lines); hunks: -625,16 +625,19 @@ def _dispatch_core(; symbols: _dispatch_core
  - `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py` modified +1/-0 (1 lines); hunks: -98,6 +98,7 @@ def __init__(self):; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/moe/ep_moe/layer.py
@@ -4,6 +4,7 @@
+import torch.nn.functional as F
@@ -137,17 +138,23 @@ def __init__(
+        if quant_config is None and hasattr(self.dispatcher, "set_quant_config"):
+            self.dispatcher.set_quant_config({"bf16_dispatch": True})
+                and self.quant_config is not None
+            and quant_config is not None
diff -- python/sglang/srt/layers/attention/linear/gdn_backend.py
@@ -105,8 +105,12 @@ def __init__(
-        # Verify kernel: use FlashInfer if either decode or prefill selected it
-        if decode_backend.is_flashinfer() or prefill_backend.is_flashinfer():
+        # Verify kernel: use FlashInfer only when the selected FlashInfer kernel
+        # supports MTP verify. On SM100+ FlashInfer GDN decode is supported, but
+        # its MTP verify path is not, so keep Triton as the verify fallback.
+        if (
diff -- python/sglang/srt/layers/moe/token_dispatcher/deepep.py
@@ -625,16 +625,19 @@ def _dispatch_core(
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +47/-2; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +6/-2; `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +4/-1; `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py`, `python/sglang/srt/layers/moe/ep_moe/layer.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #21668 - [XPU] Enable qwen3.5 on XPU

- Link: https://github.com/sgl-project/sglang/pull/21668
- Status/date: merged / 2026-05-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 14 files, +757/-13, 895 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[XPU] Enable qwen3.5 on XPU"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/layers/rotary_embedding/mrope.py`, `python/sglang/srt/layers/attention/fla/chunk.py`, `python/sglang/srt/layers/attention/fla/kda.py`; technical summary: Covers "[XPU] Enable qwen3.5 on XPU"; the main implementation surface is `python/sglang/srt/layers/rotary_embedding/mrope.py`, `python/sglang/srt/layers/attention/fla/chunk.py`, `python/sglang/srt/layers/attention/fla/kda.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/rotary_embedding/mrope.py` modified +12/-0 (12 lines); hunks: -278,6 +278,18 @@ def forward_npu(; symbols: forward_npu, forward_xpu, get_rope_index, touching `forward_npu, forward_xpu, get_rope_index`; `python/sglang/srt/layers/attention/fla/chunk.py` modified +9/-0 (9 lines); hunks: -19,8 +19,17; `python/sglang/srt/layers/attention/fla/kda.py` modified +7/-0 (7 lines); hunks: -26,8 +26,15; `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +5/-1 (6 lines); hunks: -3,7 +3,7; -29,6 +29,10; symbols: TritonGDNKernel, touching `TritonGDNKernel`.
- Code diff details:
  - `python/sglang/srt/layers/rotary_embedding/mrope.py` modified +12/-0 (12 lines); hunks: -278,6 +278,18 @@ def forward_npu(; symbols: forward_npu, forward_xpu, get_rope_index
  - `python/sglang/srt/layers/attention/fla/chunk.py` modified +9/-0 (9 lines); hunks: -19,8 +19,17
  - `python/sglang/srt/layers/attention/fla/kda.py` modified +7/-0 (7 lines); hunks: -26,8 +26,15
  - `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +5/-1 (6 lines); hunks: -3,7 +3,7; -29,6 +29,10; symbols: TritonGDNKernel
  - `python/sglang/srt/layers/attention/fla/layernorm_gated.py` modified +3/-0 (3 lines); hunks: -172,6 +172,9 @@ def _layer_norm_fwd_1pass_kernel(; symbols: _layer_norm_fwd_1pass_kernel, _get_sm_count
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/rotary_embedding/mrope.py
@@ -278,6 +278,18 @@ def forward_npu(
+    def forward_xpu(
+        self,
+        positions: torch.Tensor,
+        query: torch.Tensor,
+        key: torch.Tensor,
+        fused_set_kv_buffer_arg=None,
diff -- python/sglang/srt/layers/attention/fla/chunk.py
@@ -19,8 +19,17 @@
+    is_intel,
+if is_intel:
+    from sglang.srt.hardware_backend.xpu.kernels.fla.chunk_delta_h import (
+        chunk_gated_delta_rule_fwd_h,
+    )
+    from sglang.srt.hardware_backend.xpu.kernels.fla.chunk_fwd import (
diff -- python/sglang/srt/layers/attention/fla/kda.py
@@ -26,8 +26,15 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/rotary_embedding/mrope.py` modified +12/-0; `python/sglang/srt/layers/attention/fla/chunk.py` modified +9/-0; `python/sglang/srt/layers/attention/fla/kda.py` modified +7/-0; `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +5/-1; `python/sglang/srt/layers/attention/fla/layernorm_gated.py` modified +3/-0; `python/sglang/srt/hardware_backend/xpu/kernels/fla/chunk_fwd.py` added +315/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/ci/ci_register.py`, `test/registered/attention/test_chunk_gated_delta_rule.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25401 - Add output_gate_type to Qwen3NextConfig and update models to utilize it

- Link: https://github.com/sgl-project/sglang/pull/25401
- Status/date: merged / 2026-05-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +21/-1, 76 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add output_gate_type to Qwen3NextConfig and update models to utilize it"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/configs/qwen3_next.py`; technical summary: Covers "Add output_gate_type to Qwen3NextConfig and update models to utilize it"; the main implementation surface is `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/configs/qwen3_next.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_next.py` modified +11/-1 (12 lines); hunks: -106,6 +106,7 @@ def __init__(; -186,12 +187,21 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/qwen3_5.py` modified +6/-0 (6 lines); hunks: -143,6 +143,7 @@ def __init__(; -237,6 +238,11 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/configs/qwen3_next.py` modified +4/-0 (4 lines); hunks: -68,6 +68,8 @@ class Qwen3NextConfig(PretrainedConfig):; -186,6 +188,7 @@ def __init__(; symbols: Qwen3NextConfig, __init__, touching `Qwen3NextConfig, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_next.py` modified +11/-1 (12 lines); hunks: -106,6 +106,7 @@ def __init__(; -186,12 +187,21 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-0 (6 lines); hunks: -143,6 +143,7 @@ def __init__(; -237,6 +238,11 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/configs/qwen3_next.py` modified +4/-0 (4 lines); hunks: -68,6 +68,8 @@ class Qwen3NextConfig(PretrainedConfig):; -186,6 +188,7 @@ def __init__(; symbols: Qwen3NextConfig, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_next.py
@@ -106,6 +106,7 @@ def __init__(
+        self.output_gate_type = config.output_gate_type
@@ -186,12 +187,21 @@ def __init__(
+                **(
+                    {"activation": self.output_gate_type}
+                    if self.output_gate_type is not None
+                    else {}
diff -- python/sglang/srt/models/qwen3_5.py
@@ -143,6 +143,7 @@ def __init__(
+        self.output_gate_type = config.output_gate_type
@@ -237,6 +238,11 @@ def __init__(
+            **(
+                {"activation": self.output_gate_type}
+                if self.output_gate_type is not None
+                else {}
diff -- python/sglang/srt/configs/qwen3_next.py
@@ -68,6 +68,8 @@ class Qwen3NextConfig(PretrainedConfig):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_next.py` modified +11/-1; `python/sglang/srt/models/qwen3_5.py` modified +6/-0; `python/sglang/srt/configs/qwen3_next.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/qwen3_next.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_next.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22822 - [Refactor] Refactor DeepEP dispatcher

- Link: https://github.com/sgl-project/sglang/pull/22822
- Status/date: merged / 2026-05-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `a080358cac7d`
- Generated inventory (not a manual audit): GitHub files API, 30 files, +302/-182, 1332 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +0/-15 (15 lines); hunks: -15,15 +15,13; -138,17 +136,6 @@ def forward(; symbols: forward

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -15,15 +15,13 @@
-from contextlib import ExitStack
-from sglang.srt.environ import envs
@@ -138,17 +136,6 @@ def forward(
-        exit_stack = ExitStack()
-        if (
-            is_npu()
```

### PR #23331 - [BugFix] Resolve adaptive speculative decoding conflicts for Qwen3.5 (hybrid GDN)

- Link: https://github.com/sgl-project/sglang/pull/23331
- Status/date: merged / 2026-05-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `b9c2bf717ba4`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +156/-68, 444 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[BugFix] Resolve adaptive speculative decoding conflicts for Qwen3.5 (hybrid GDN)"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5_mtp.py`; technical summary: Covers "[BugFix] Resolve adaptive speculative decoding conflicts for Qwen3.5 (hybrid GDN)"; the main implementation surface is `python/sglang/srt/models/qwen3_5_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_mtp.py` modified +4/-0 (4 lines); hunks: -14,6 +14,7; -51,6 +52,9 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +4/-0 (4 lines); hunks: -14,6 +14,7; -51,6 +52,9 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -14,6 +14,7 @@
+import copy
@@ -51,6 +52,9 @@ def __init__(
+        # Deep-copy so MTP mutations below don't leak into the target's config.
+        config = copy.deepcopy(config)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +4/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/spec/test_adaptive_spec_params.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25735 - [NPU] [DOCS] Improved the usability of Ascend NPU documents

- Link: https://github.com/sgl-project/sglang/pull/25735
- Status/date: merged / 2026-05-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +468/-49, 743 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] [DOCS] Improved the usability of Ascend NPU documents"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`; technical summary: Covers "[NPU] [DOCS] Improved the usability of Ascend NPU documents"; the main implementation surface is `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +222/-22 (244 lines); hunks: -53,19 +53,29 @@ You can install SGLang using any of the methods below. Pleas...; -142,14 +152,42 @@ pip install -e python[all_npu]; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx` modified +60/-0 (60 lines); hunks: -221,3 +221,63 @@ python -c "import sgl_kernel_npu; print(sgl_kernel_npu.__pa...; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +48/-11 (59 lines); hunks: -7,15 +7,18 @@ metatags:; -42,9 +45,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM...; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5_examples.mdx` modified +48/-7 (55 lines); hunks: -11,22 +11,29 @@ The GLM (General Language Model) series is an open-source bi...; -53,9 +60,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM....
- Code diff details:
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +222/-22 (244 lines); hunks: -53,19 +53,29 @@ You can install SGLang using any of the methods below. Pleas...; -142,14 +152,42 @@ pip install -e python[all_npu]
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx` modified +60/-0 (60 lines); hunks: -221,3 +221,63 @@ python -c "import sgl_kernel_npu; print(sgl_kernel_npu.__pa...
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +48/-11 (59 lines); hunks: -7,15 +7,18 @@ metatags:; -42,9 +45,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM...
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5_examples.mdx` modified +48/-7 (55 lines); hunks: -11,22 +11,29 @@ The GLM (General Language Model) series is an open-source bi...; -53,9 +60,39 @@ docker run -itd --shm-size=16g --privileged=true --name ${NAM...
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_quick_start.mdx` modified +42/-5 (47 lines); hunks: -13,14 +13,23 @@ metatags:; -39,6 +48,34 @@ docker run -it --rm --privileged --network=host --ipc=host --...
- Key code excerpts:

```diff
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx
@@ -53,19 +53,29 @@ You can install SGLang using any of the methods below. Please go through `System
+<Warning>
+Ensure sufficient disk space before pulling images. Each Docker image requires at least **30 GB** of free space.
+</Warning>
-<Note>
-CANN images and SGLang images are hosted at different registry addresses. Make sure to pull them from the correct location.
-</Note>
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx
@@ -221,3 +221,63 @@ python -c "import sgl_kernel_npu; print(sgl_kernel_npu.__path__)"
+## 6. `[Errno 101] Network is unreachable` when downloading HuggingFace datasets
+### Error message
+'''text highlight=1-2
+'[Errno 101] Network is unreachable' thrown while requesting HEAD https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cle
+Retrying in 1s [Retry 1/5].
+Traceback (most recent call last):
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx
@@ -7,15 +7,18 @@ metatags:
```

- Reviewed files:
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +222/-22; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_faq.mdx` modified +60/-0; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +48/-11; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_glm5_examples.mdx` modified +48/-7; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_quick_start.mdx` modified +42/-5; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_accuracy_evaluation.mdx` modified +31/-3
- Risk and verification: This is mostly docs/examples in `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_accuracy_evaluation.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #23925 - [NPU]use triton split_qkvgate_gemma_rmsnorm_rope for Qwen3.5 and Qwen3_next

- Link: https://github.com/sgl-project/sglang/pull/23925
- Status/date: merged / 2026-05-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `55ba03db6a46`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +194/-19, 284 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU]use triton split_qkvgate_gemma_rmsnorm_rope for Qwen3.5 and Qwen3_next"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[NPU]use triton split_qkvgate_gemma_rmsnorm_rope for Qwen3.5 and Qwen3_next"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +52/-8 (60 lines); hunks: -109,6 +109,11; -841,15 +846,8 @@ def _apply_qk_norm(; symbols: Qwen3_5GatedDeltaNet, __init__, _apply_qk_norm, self_attention, touching `Qwen3_5GatedDeltaNet, __init__, _apply_qk_norm`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +52/-8 (60 lines); hunks: -109,6 +109,11; -841,15 +846,8 @@ def _apply_qk_norm(; symbols: Qwen3_5GatedDeltaNet, __init__, _apply_qk_norm, self_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -109,6 +109,11 @@
+if _is_npu:
+    from sgl_kernel_npu.norm.split_qkv_rmsnorm_rope import (
+        split_qkvgate_gemma_rmsnorm_rope,
+    )
@@ -841,15 +846,8 @@ def _apply_qk_norm(
-    def self_attention(
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +52/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/rotary_embedding/mrope.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_next.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #26069 - [NPU]Ascend NPU Performance Profiling Guide and Ascend NPU Operator Development Guide

- Link: https://github.com/sgl-project/sglang/pull/26069
- Status/date: merged / 2026-05-23
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +92/-1, 113 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU]Ascend NPU Performance Profiling Guide and Ascend NPU Operator Development Guide"; model line: Qwen3.5; category: performance/backend optimization; main diff: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`; technical summary: Covers "[NPU]Ascend NPU Performance Profiling Guide and Ascend NPU Operator Development Guide"; the main implementation surface is `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +71/-0 (71 lines); hunks: -271,6 +271,77 @@ python3 -m sglang.launch_server \; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +21/-1 (22 lines); hunks: -82,13 +82,33 @@ docker pull quay.io/ascend/cann:8.5.0-910b-ubuntu22.04-py3.11.
- Code diff details:
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +71/-0 (71 lines); hunks: -271,6 +271,77 @@ python3 -m sglang.launch_server \
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +21/-1 (22 lines); hunks: -82,13 +82,33 @@ docker pull quay.io/ascend/cann:8.5.0-910b-ubuntu22.04-py3.11
- Key code excerpts:

```diff
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx
@@ -271,6 +271,77 @@ python3 -m sglang.launch_server \
+### Multi-node Deployment
+<Tip>
+Recommended model: [`Qwen/Qwen3.5-35B-A3B`](https://www.modelscope.cn/models/Qwen/Qwen3.5-35B-A3B)
+Other Qwen3.5 series models can also be deployed in multi-node configurations following this workflow. Simply change `--model-path` to the corresponding model, and adjust paramete
+</Tip>
+**A2 series**
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx
@@ -82,13 +82,33 @@ docker pull quay.io/ascend/cann:8.5.0-910b-ubuntu22.04-py3.11
-Only `python==3.11` is supported currently. If you don't want to break system pre-installed python, try installing with [conda](https://github.com/conda/conda).
+**Only `python==3.11` is supported currently**. If you don't want to break system pre-installed python, try installing with [conda](https://github.com/conda/conda).
+Note on Anaconda repository restrictions
+If you encounter an error like “Terms of Service have not been accepted” during the conda create step, the default Anaconda repository is blocking package downloads. To resolve th
+'''bash Command
+# Add Tsinghua mirrors
```

- Reviewed files:
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` modified +71/-0; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx` modified +21/-1
- Risk and verification: This is mostly docs/examples in `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #26610 - test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)

- Link: https://github.com/sgl-project/sglang/pull/26610
- Status/date: merged / 2026-05-28
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 26 files, +611/-816, 1566 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py`; technical summary: Covers "test/registered: cleanup pure model e2e tests (moves, splits, dedup, kit)"; the main implementation surface is `test/registered/quant/test_deepseek_v32_fp4_mtp_4gpu.py`, `python/sglang/test/kits/unified_radix_cache_kit.py`, `test/registered/models_e2e/test_step3p5_flash_chain_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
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

### PR #26695 - [docs] Qwen3.5 cookbook: multi-node, MTP TP overrides, dense mamba flag

- Link: https://github.com/sgl-project/sglang/pull/26695
- Status/date: merged / 2026-05-29
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +77/-18, 188 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[docs] Qwen3.5 cookbook: multi-node, MTP TP overrides, dense mamba flag"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "[docs] Qwen3.5 cookbook: multi-node, MTP TP overrides, dense mamba flag"; the main implementation surface is `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +76/-17 (93 lines); hunks: -8,14 +8,15 @@ export const Qwen35Deployment = () => {; -142,7 +143,7 @@ export const Qwen35Deployment = () => {; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -95,7 +95,7 @@ SGLang from the main branch is required for Qwen3.5. You can i....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +76/-17 (93 lines); hunks: -8,14 +8,15 @@ export const Qwen35Deployment = () => {; -142,7 +143,7 @@ export const Qwen35Deployment = () => {
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -95,7 +95,7 @@ SGLang from the main branch is required for Qwen3.5. You can i...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -8,14 +8,15 @@ export const Qwen35Deployment = () => {
-  //   397B-A17B: H100 tp=16, H200 tp=8, B200 tp=8, B300 tp=4, MI300X tp=8, MI325X tp=4, MI355X tp=4
-  //   122B-A10B: H100 tp=4,  H200 tp=2, B200 tp=2, B300 tp=1, MI300X tp=2, MI325X tp=1, MI355X tp=1
-  //   35B-A3B:   H100 tp=1,  H200 tp=1, B200 tp=1, B300 tp=1, MI300X tp=1, MI325X tp=1, MI355X tp=1
-  //   27B/9B/4B/2B/0.8B: tp=1 on all hardware (including MI300X, MI325X, MI355X)
+  //   397B-A17B: H100 tp=16 (2 nodes), H200 tp=8, B200 tp=8, B300 tp=4, MI300X tp=8, MI325X tp=4, MI355X tp=4
+  //   122B-A10B: H100 tp=4,  H200 tp=4, B200 tp=2, B300 tp=2, MI300X tp=2, MI325X tp=1, MI355X tp=1
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -95,7 +95,7 @@ SGLang from the main branch is required for Qwen3.5. You can install from source
-docker pull lmsysorg/sglang:nightly-dev-20260216-d3bae71e
+docker pull lmsysorg/sglang:latest
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +76/-17; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #26389 - 【NPU】【bugfix】fix server error when mtp unquant

- Link: https://github.com/sgl-project/sglang/pull/26389
- Status/date: merged / 2026-05-30
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +148/-98, 346 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "【NPU】【bugfix】fix server error when mtp unquant"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_next_mtp.py`; technical summary: Covers "【NPU】【bugfix】fix server error when mtp unquant"; the main implementation surface is `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_next_mtp.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/deepseek_nextn.py` modified +69/-51 (120 lines); hunks: -16,6 +16,7; -169,70 +170,87 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +43/-24 (67 lines); hunks: -16,13 +16,15; -140,38 +142,55 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/qwen3_next_mtp.py` modified +33/-17 (50 lines); hunks: -16,13 +16,15; -94,25 +96,39 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +2/-6 (8 lines); hunks: -1,7 +1,6; -437,11 +436,8 @@ def _validate_and_adjust_dtype(self) -> None:; symbols: _validate_and_adjust_dtype, _update_int8_quant_env, set_overlap_args, touching `_validate_and_adjust_dtype, _update_int8_quant_env, set_overlap_args`.
- Code diff details:
  - `python/sglang/srt/models/deepseek_nextn.py` modified +69/-51 (120 lines); hunks: -16,6 +16,7; -169,70 +170,87 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +43/-24 (67 lines); hunks: -16,13 +16,15; -140,38 +142,55 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/qwen3_next_mtp.py` modified +33/-17 (50 lines); hunks: -16,13 +16,15; -94,25 +96,39 @@ def forward(; symbols: forward
  - `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +2/-6 (8 lines); hunks: -1,7 +1,6; -437,11 +436,8 @@ def _validate_and_adjust_dtype(self) -> None:; symbols: _validate_and_adjust_dtype, _update_int8_quant_env, set_overlap_args
  - `test/registered/ascend/basic_function/parallel_strategy/expert_parallelism/test_npu_deepep.py` modified +1/-0 (1 lines); hunks: -60,6 +60,7 @@ def setUpClass(cls):; symbols: setUpClass
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/deepseek_nextn.py
@@ -16,6 +16,7 @@
+from contextlib import ExitStack
@@ -169,70 +170,87 @@ def forward(
-        zero_allocator = BumpAllocator(
-            buffer_size=2,
-            dtype=torch.float32,
-            device=(
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -16,13 +16,15 @@
+from contextlib import ExitStack
+from sglang.srt.environ import envs
@@ -140,38 +142,55 @@ def forward(
-        assert input_embeds is None
-        input_embeds = forward_batch.mm_input_embeds
+        exit_stack = ExitStack()
diff -- python/sglang/srt/models/qwen3_next_mtp.py
@@ -16,13 +16,15 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/deepseek_nextn.py` modified +69/-51; `python/sglang/srt/models/qwen3_5_mtp.py` modified +43/-24; `python/sglang/srt/models/qwen3_next_mtp.py` modified +33/-17; `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +2/-6
  - tests: `test/registered/ascend/basic_function/parallel_strategy/expert_parallelism/test_npu_deepep.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `test/registered/ascend/basic_function/parallel_strategy/expert_parallelism/test_npu_deepep.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #25813 - docs(cookbook): port popular model usage guides into cookbook pages

- Link: https://github.com/sgl-project/sglang/pull/25813
- Status/date: merged / 2026-06-02
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 47 files, +1262/-2154, 4187 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "docs(cookbook): port popular model usage guides into cookbook pages"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx`; technical summary: Covers "docs(cookbook): port popular model usage guides into cookbook pages"; the main implementation surface is `docs_new/docs/basic_usage/deepseek_v32.mdx`, `docs_new/docs/basic_usage/deepseek_v3.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601 (601 lines); hunks: -1,601 +0,0; `docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375 (375 lines); hunks: -1,375 +0,0; `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3 (247 lines); hunks: -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose t...; -37,7 +58,18 @@ import { DeepSeekV32Deployment } from "/src/snippets/autoregr...; `docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26 (182 lines); hunks: -10,7 +10,7 @@ GLM-4.6V series model includes two versions: GLM-4.6V (106B),...; -70,14 +70,56 @@ import { GLM46VDeployment } from "/src/snippets/autoregressi...; symbols: image_to_base64, touching `image_to_base64`.
- Code diff details:
  - `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601 (601 lines); hunks: -1,601 +0,0
  - `docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375 (375 lines); hunks: -1,375 +0,0
  - `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3 (247 lines); hunks: -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose t...; -37,7 +58,18 @@ import { DeepSeekV32Deployment } from "/src/snippets/autoregr...
  - `docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26 (182 lines); hunks: -10,7 +10,7 @@ GLM-4.6V series model includes two versions: GLM-4.6V (106B),...; -70,14 +70,56 @@ import { GLM46VDeployment } from "/src/snippets/autoregressi...; symbols: image_to_base64
  - `docs_new/docs/basic_usage/gpt_oss.mdx` removed +0/-181 (181 lines); hunks: -1,181 +0,0
- Key code excerpts:

```diff
diff -- docs_new/docs/basic_usage/deepseek_v32.mdx
@@ -1,601 +0,0 @@
-title: "DeepSeek V3.2/GLM-5 Usage"
-metatags:
-    description: "Deploy DeepSeek V3.2/GLM-5 with SGLang: DeepSeek Sparse Attention (DSA), long-context optimization, MTP speculative decoding, function calling. Supports H200, B2
-DeepSeek-V3.2 model family equips DeepSeek-V3.1-Terminus with DeepSeek Sparse Attention (DSA) through continued training. With DSA, a fine-grained sparse attention mechanism power
-Note: This document is originally written for the usage of [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) model. The usage of [DeepSeek-V3.2](https://hu
-## Installation
diff -- docs_new/docs/basic_usage/deepseek_v3.mdx
@@ -1,375 +0,0 @@
-title: "DeepSeek V3/V3.1/R1 Usage"
-metatags:
-    description: "Deploy DeepSeek V3/R1 with SGLang: MLA optimization, FP8 quantization, multi-node TP, DP attention, MTP speculative decoding. Supports H200, B200, MI300X, A100."
-SGLang provides many optimizations specifically designed for the DeepSeek models, making it the inference engine recommended by the official [DeepSeek team](https://github.com/dee
-This document outlines current optimizations for DeepSeek.
-For an overview of the implemented features see the completed [Roadmap](https://github.com/sgl-project/sglang/issues/2591).
diff -- docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx
@@ -24,6 +24,27 @@ SGLang offers multiple installation methods. You can choose the most suitable in
```

- Reviewed files:
  - docs: `docs_new/docs/basic_usage/deepseek_v32.mdx` removed +0/-601; `docs_new/docs/basic_usage/deepseek_v3.mdx` removed +0/-375; `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-V3_2.mdx` modified +244/-3; `docs_new/cookbook/autoregressive/GLM/GLM-4.6V.mdx` modified +156/-26; `docs_new/docs/basic_usage/gpt_oss.mdx` removed +0/-181; `docs_new/docs/basic_usage/glmv.mdx` removed +0/-139
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR-2.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-R1.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #27001 - [AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests

- Link: https://github.com/sgl-project/sglang/pull/27001
- Status/date: merged / 2026-06-03
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 27 files, +11/-471, 936 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py`; technical summary: Covers "[AMD] [CI] Remove hardcoded model/cache paths from MI35x nightly tests"; the main implementation surface is `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py`, `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45 (46 lines); hunks: -2,19 +2,10; -60,26 +51,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x, setUpClass, touching `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x`; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x, setUpClass, touching `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x`; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x, setUpClass, touching `generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x`; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -41,21 +36,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models, touching `get_model_path, ModelConfig, get_display_name`.
- Code diff details:
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45 (46 lines); hunks: -2,19 +2,10; -60,26 +51,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4PerfMI35x, setUpClass
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4ArFusionPerfMI35x, setUpClass
  - `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43 (44 lines); hunks: -3,19 +3,10; -63,26 +54,9 @@ def generate_simple_markdown_report(results: List[BenchmarkRe...; symbols: generate_simple_markdown_report, get_model_path, TestDeepseekR1MXFP4KvFp8PerfMI35x, setUpClass
  - `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -41,21 +36,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models
  - `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py` modified +1/-35 (36 lines); hunks: -8,11 +8,6; -39,21 +34,6; symbols: get_model_path, ModelConfig, get_display_name, get_mxfp4_models
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py
@@ -2,19 +2,10 @@
-The model path can be configured via DEEPSEEK_R1_MXFP4_MODEL_PATH environment variable.
-Example usage:
-    DEEPSEEK_R1_MXFP4_MODEL_PATH=/data2/models/amd-DeepSeek-R1-MXFP4-Preview python -m pytest test_deepseek_r1_mxfp4_perf_mi35x.py -v
-# Set HF cache to /data2/models/ for MI35x so HF models download there
-os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
-os.environ.setdefault("HF_HUB_CACHE", "/data2/models/huggingface/hub")
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py
@@ -3,19 +3,10 @@
-The model path can be configured via DEEPSEEK_R1_MXFP4_MODEL_PATH environment variable.
-Example usage:
-    DEEPSEEK_R1_MXFP4_MODEL_PATH=/data2/models/amd-DeepSeek-R1-MXFP4-Preview python -m pytest test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py -v
-# Set HF cache to /data2/models/ for MI35x so HF models download there
-os.environ.setdefault("HF_HOME", "/data2/models/huggingface")
-os.environ.setdefault("HF_HUB_CACHE", "/data2/models/huggingface/hub")
diff -- test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py
@@ -3,19 +3,10 @@
```

- Reviewed files:
  - tests: `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_perf_mi35x.py` modified +1/-45; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_ar_fusion_perf_mi35x.py` modified +1/-43; `test/registered/amd/perf/mi35x/test_deepseek_r1_mxfp4_kv_fp8_perf_mi35x.py` modified +1/-43; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py` modified +1/-35; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py` modified +1/-35; `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_kv_fp8_eval_mi35x.py` modified +1/-35
- Risk and verification: The diff ships test coverage in `test/registered/amd/accuracy/mi35x/test_deepseek_r1_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_ar_fusion_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_eval_mi35x.py`, `test/registered/amd/accuracy/mi35x/test_deepseek_r1_mxfp4_kv_fp8_eval_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27296 - Add --enable-symm-mem for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/27296
- Status/date: merged / 2026-06-04
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +6/-0, 20 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add --enable-symm-mem for Qwen3.5"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "Add --enable-symm-mem for Qwen3.5"; the main implementation surface is `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-0 (5 lines); hunks: -376,6 +376,11 @@ export const Qwen35Deployment = () => {; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-0 (1 lines); hunks: -124,6 +124,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-0 (5 lines); hunks: -376,6 +376,11 @@ export const Qwen35Deployment = () => {
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-0 (1 lines); hunks: -124,6 +124,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -376,6 +376,11 @@ export const Qwen35Deployment = () => {
+    // Enable NCCL symmetric memory for H100 FP8 deployments.
+    if (hardware === 'h100' && quantization === 'fp8' && hwConfig.tp > 1) {
+      cmd += ` \\\n  --enable-symm-mem`;
+    }
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -124,6 +124,7 @@ This section provides deployment configurations optimized for different hardware
+- **H100 FP8:** Add `--enable-symm-mem` to enable NCCL symmetric memory for faster collectives and better performance under multi-GPU settings.
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-0; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #25885 - [AMD] Support alt stream for Qwen3.5 on AMD platform

- Link: https://github.com/sgl-project/sglang/pull/25885
- Status/date: merged / 2026-06-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `7f919edf006b`, `d5899b95c4d5`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +26/-7, 90 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Support alt stream for Qwen3.5 on AMD platform"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[AMD] Support alt stream for Qwen3.5 on AMD platform"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +26/-7 (33 lines); hunks: -105,10 +105,24; -445,6 +459,7 @@ def _forward_input_proj(self, hidden_states: torch.Tensor):; symbols: _disable_shared_experts_fusion, _forward_input_proj, __init__, _apply_qk_norm, touching `_disable_shared_experts_fusion, _forward_input_proj, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +26/-7 (33 lines); hunks: -105,10 +105,24; -445,6 +459,7 @@ def _forward_input_proj(self, hidden_states: torch.Tensor):; symbols: _disable_shared_experts_fusion, _forward_input_proj, __init__, _apply_qk_norm
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -105,10 +105,24 @@
+_hip_use_alt_stream = get_bool_env_var("SGLANG_ALT_STREAM") and _is_hip
+_gdn_use_alt_stream = (
+    get_bool_env_var("SGLANG_GDN_QKVZ_BA_ALT_STREAM", "False") and _hip_use_alt_stream
+)
+_qknorm_use_alt_stream = (
+    get_bool_env_var("SGLANG_QK_NORM_ALT_STREAM", "False") and _hip_use_alt_stream
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +26/-7
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27248 - [Doc][CPU]Update Cookbook with Xeon support info

- Link: https://github.com/sgl-project/sglang/pull/27248
- Status/date: merged / 2026-06-06
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 26 files, +443/-121, 1524 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Doc][CPU]Update Cookbook with Xeon support info"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx`; technical summary: Covers "[Doc][CPU]Update Cookbook with Xeon support info"; the main implementation surface is `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx` modified +65/-20 (85 lines); hunks: -10,26 +10,36 @@ export const DeepSeekV3Deployment = () => {; -57,8 +67,11 @@ export const DeepSeekV3Deployment = () => {; `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx` modified +50/-15 (65 lines); hunks: -9,15 +9,17 @@ export const DeepSeekV31Deployment = () => {; -26,9 +28,9 @@ export const DeepSeekV31Deployment = () => {; `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` modified +49/-7 (56 lines); hunks: -10,21 +10,32 @@ export const DeepSeekR1BasicDeployment = () => {; -35,9 +46,9 @@ export const DeepSeekR1BasicDeployment = () => {; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +33/-18 (51 lines); hunks: -64,7 +64,8 @@ export const Qwen35Deployment = () => {; -74,12 +75,13 @@ export const Qwen35Deployment = () => {.
- Code diff details:
  - `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx` modified +65/-20 (85 lines); hunks: -10,26 +10,36 @@ export const DeepSeekV3Deployment = () => {; -57,8 +67,11 @@ export const DeepSeekV3Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx` modified +50/-15 (65 lines); hunks: -9,15 +9,17 @@ export const DeepSeekV31Deployment = () => {; -26,9 +28,9 @@ export const DeepSeekV31Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` modified +49/-7 (56 lines); hunks: -10,21 +10,32 @@ export const DeepSeekR1BasicDeployment = () => {; -35,9 +46,9 @@ export const DeepSeekR1BasicDeployment = () => {
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +33/-18 (51 lines); hunks: -64,7 +64,8 @@ export const Qwen35Deployment = () => {; -74,12 +75,13 @@ export const Qwen35Deployment = () => {
  - `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` modified +31/-10 (41 lines); hunks: -13,7 +13,8 @@ export const Hunyuan3PreviewDeployment = () => {; -35,18 +36,22 @@ export const Hunyuan3PreviewDeployment = () => {
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx
@@ -10,26 +10,36 @@ export const DeepSeekV3Deployment = () => {
-        { id: 'mi355x', label: 'MI355X', default: false }
+        { id: 'mi355x', label: 'MI355X', default: false },
+        { id: 'xeon', label: 'XEON', default: false }
-      items: [
-        { id: 'fp8', label: 'FP8', default: true },
-        { id: 'fp4', label: 'FP4', default: false }
diff -- docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx
@@ -9,15 +9,17 @@ export const DeepSeekV31Deployment = () => {
-        { id: 'mi355x', label: 'MI355X', default: false }
+        { id: 'mi355x', label: 'MI355X', default: false },
+        { id: 'xeon', label: 'XEON', default: false }
-        { id: 'v31terminus', label: 'DeepSeek-V3.1-Terminus', default: false }
+        { id: 'v31terminus', label: 'DeepSeek-V3.1-Terminus', default: false },
+        { id: 'v31terminusint8', label: 'DeepSeek-V3.1-Terminus-Channel-int8', default: false, xeonOnly: true }
diff -- docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx
@@ -10,21 +10,32 @@ export const DeepSeekR1BasicDeployment = () => {
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/deepseek-v3-deployment.jsx` modified +65/-20; `docs_new/src/snippets/autoregressive/deepseek-v31-deployment.jsx` modified +50/-15; `docs_new/src/snippets/autoregressive/deepseek-r1-basic-deployment.jsx` modified +49/-7; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +33/-18; `docs_new/src/snippets/autoregressive/hunyuan3-preview-deployment.jsx` modified +31/-10; `docs_new/src/snippets/autoregressive/deepseek-ocr-deployment.jsx` modified +29/-9
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR-2.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-R1.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #27660 - [AMD] Update amd qwen3.5 cookbook

- Link: https://github.com/sgl-project/sglang/pull/27660
- Status/date: merged / 2026-06-09
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +62/-29, 192 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Update amd qwen3.5 cookbook"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "[AMD] Update amd qwen3.5 cookbook"; the main implementation surface is `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +43/-18 (61 lines); hunks: -20,7 +20,7 @@ export const Qwen35Deployment = () => {; -64,7 +64,7 @@ export const Qwen35Deployment = () => {; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +19/-11 (30 lines); hunks: -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse M...; -103,10 +103,10 @@ uv pip install 'git+https://github.com/sgl-project/sglang.....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +43/-18 (61 lines); hunks: -20,7 +20,7 @@ export const Qwen35Deployment = () => {; -64,7 +64,7 @@ export const Qwen35Deployment = () => {
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +19/-11 (30 lines); hunks: -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse M...; -103,10 +103,10 @@ uv pip install 'git+https://github.com/sgl-project/sglang....
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -20,7 +20,7 @@ export const Qwen35Deployment = () => {
-  // FP4 (397B only, Blackwell required): B200 tp=4, B300 tp=2
+  // FP4 (397B only): NVFP4 on Blackwell B200 tp=4, B300 tp=2; AMD MXFP4 on MI355X tp=2
@@ -64,7 +64,7 @@ export const Qwen35Deployment = () => {
-          { id: 'mi355x', label: 'MI355X', default: false,     disabled: isNvfp4 },
+          { id: 'mi355x', label: 'MI355X', default: false,     disabled: false },
@@ -152,7 +152,7 @@ export const Qwen35Deployment = () => {
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse Mixture-of-Experts
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>[nvidia/Qwen3.5-397B-A17B-NVFP4](https://huggingface.co/nvidia/Qwen3.5-397B-A17B-NVFP4)</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>NVIDIA NVFP4: [nvidia/Qwen3.5-397B-A17B-NVFP4](https://huggingface.co/nvidia/Qwen3.5-397B-A17B-N
@@ -103,10 +103,10 @@ uv pip install 'git+https://github.com/sgl-project/sglang.git#subdirectory=pytho
-docker pull lmsysorg/sglang:v0.5.9-rocm720-mi30x
+docker pull lmsysorg/sglang-rocm:v0.5.12.post1-rocm720-mi30x-20260604
-docker pull lmsysorg/sglang:v0.5.9-rocm720-mi35x
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +43/-18; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +19/-11
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #23906 - [Refactor] Cuda Graph Runner/Backend Refactor

- Link: https://github.com/sgl-project/sglang/pull/23906
- Status/date: merged / 2026-06-10
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 160 files, +5197/-3068, 12233 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Refactor] Cuda Graph Runner/Backend Refactor"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`; technical summary: Covers "[Refactor] Cuda Graph Runner/Backend Refactor"; the main implementation surface is `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860 (860 lines); hunks: -1,860 +0,0; symbols: freeze_gc, _to_torch, patch_model, get_global_graph_memory_pool, touching `freeze_gc, _to_torch, patch_model`; `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0 (846 lines); hunks: -0,0 +1,846; symbols: PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled, _cache_loc_dtype, touching `PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled`; `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463 (757 lines); hunks: -1,4 +1,4; -11,33 +11,36; symbols: _make_graph_key, build_replay_fb_view, _allocate_decode_buffers, get_is_capture_mode, touching `_make_graph_key, build_replay_fb_view, _allocate_decode_buffers`; `python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541 (541 lines); hunks: -1,541 +0,0; symbols: BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank, _init_buffers, touching `BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank`.
- Code diff details:
  - `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860 (860 lines); hunks: -1,860 +0,0; symbols: freeze_gc, _to_torch, patch_model, get_global_graph_memory_pool
  - `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0 (846 lines); hunks: -0,0 +1,846; symbols: PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled, _cache_loc_dtype
  - `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463 (757 lines); hunks: -1,4 +1,4; -11,33 +11,36; symbols: _make_graph_key, build_replay_fb_view, _allocate_decode_buffers, get_is_capture_mode
  - `python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541 (541 lines); hunks: -1,541 +0,0; symbols: BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank, _init_buffers
  - `python/sglang/srt/model_executor/runner_utils/buffers.py` added +442/-0 (442 lines); hunks: -0,0 +1,442; symbols: _grouped_foreach_copy_, foreach_copy, DecodeInputBuffers, create
- Key code excerpts:

```diff
diff -- python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py
@@ -1,860 +0,0 @@
-# Copyright 2023-2024 SGLang Team
-# Licensed under the Apache License, Version 2.0 (the "License");
-# you may not use this file except in compliance with the License.
-# You may obtain a copy of the License at
-#
-#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py
@@ -0,0 +1,846 @@
+# Copyright 2023-2026 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py
@@ -1,4 +1,4 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860; `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0; `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463; `python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541; `python/sglang/srt/model_executor/runner_utils/buffers.py` added +442/-0; `python/sglang/srt/model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py` added +225/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/doc_patch.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsa_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27656 - [AMD][Perf] Fuse QK RMSNorm + gate extraction Triton kernel for Qwen3.5 on HIP

- Link: https://github.com/sgl-project/sglang/pull/27656
- Status/date: merged / 2026-06-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `0da18f8d916e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +315/-7, 371 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD][Perf] Fuse QK RMSNorm + gate extraction Triton kernel for Qwen3.5 on HIP"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[AMD][Perf] Fuse QK RMSNorm + gate extraction Triton kernel for Qwen3.5 on HIP"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +37/-3 (40 lines); hunks: -79,7 +79,10; -884,6 +887,33 @@ def forward_prepare_native(self, positions, hidden_states):; symbols: forward_prepare_native, forward_prepare_hip, forward_prepare_npu, self_attention, touching `forward_prepare_native, forward_prepare_hip, forward_prepare_npu`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +37/-3 (40 lines); hunks: -79,7 +79,10; -884,6 +887,33 @@ def forward_prepare_native(self, positions, hidden_states):; symbols: forward_prepare_native, forward_prepare_hip, forward_prepare_npu, self_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -79,7 +79,10 @@
-from sglang.srt.models.utils import fused_qk_gemma_rmsnorm
+from sglang.srt.models.utils import (
+    fused_qk_gemma_rmsnorm,
+    fused_qk_gemma_rmsnorm_with_gate,
+)
@@ -884,6 +887,33 @@ def forward_prepare_native(self, positions, hidden_states):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +37/-3
- Risk and verification: The diff ships test coverage in `python/sglang/jit_kernel/tests/test_fused_qk_gemma_rmsnorm_gate.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27630 - [AMD] Fuse sigmoid + mul attention output gate into single Triton kernel

- Link: https://github.com/sgl-project/sglang/pull/27630
- Status/date: merged / 2026-06-11
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +130/-4, 164 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Fuse sigmoid + mul attention output gate into single Triton kernel"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py`; technical summary: Covers "[AMD] Fuse sigmoid + mul attention output gate into single Triton kernel"; the main implementation surface is `python/sglang/srt/models/qwen3_next.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_next.py` modified +11/-2 (13 lines); hunks: -49,6 +49,7; -60,6 +61,7; symbols: self_attention, touching `self_attention`; `python/sglang/srt/models/qwen3_5.py` modified +9/-2 (11 lines); hunks: -930,8 +930,15 @@ def self_attention(; symbols: self_attention, touching `self_attention`; `python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: reference_sigmoid_gate_mul, test_sigmoid_gate_mul_correctness, test_sigmoid_gate_mul_does_not_modify_inputs, test_sigmoid_gate_mul_output_dtype, touching `reference_sigmoid_gate_mul, test_sigmoid_gate_mul_correctness, test_sigmoid_gate_mul_does_not_modify_inputs`; `python/sglang/jit_kernel/triton/sigmoid_gate_mul.py` added +29/-0 (29 lines); hunks: -0,0 +1,29; symbols: _sigmoid_gate_mul_kernel, sigmoid_gate_mul, touching `_sigmoid_gate_mul_kernel, sigmoid_gate_mul`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_next.py` modified +11/-2 (13 lines); hunks: -49,6 +49,7; -60,6 +61,7; symbols: self_attention
  - `python/sglang/srt/models/qwen3_5.py` modified +9/-2 (11 lines); hunks: -930,8 +930,15 @@ def self_attention(; symbols: self_attention
  - `python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: reference_sigmoid_gate_mul, test_sigmoid_gate_mul_correctness, test_sigmoid_gate_mul_does_not_modify_inputs, test_sigmoid_gate_mul_output_dtype
  - `python/sglang/jit_kernel/triton/sigmoid_gate_mul.py` added +29/-0 (29 lines); hunks: -0,0 +1,29; symbols: _sigmoid_gate_mul_kernel, sigmoid_gate_mul
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_next.py
@@ -49,6 +49,7 @@
+    is_hip,
@@ -60,6 +61,7 @@
+_is_hip = is_hip()
@@ -819,8 +821,15 @@ def self_attention(
-            gate = torch.sigmoid(gate)
-            attn_output = attn_output * gate
diff -- python/sglang/srt/models/qwen3_5.py
@@ -930,8 +930,15 @@ def self_attention(
-            gate = torch.sigmoid(gate)
-            attn_output = attn_output * gate
+            if _is_hip:
+                from sglang.jit_kernel.triton.sigmoid_gate_mul import (
+                    sigmoid_gate_mul,
+                )
diff -- python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py
@@ -0,0 +1,81 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_next.py` modified +11/-2; `python/sglang/srt/models/qwen3_5.py` modified +9/-2; `python/sglang/jit_kernel/triton/sigmoid_gate_mul.py` added +29/-0
  - tests: `python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py` added +81/-0
- Risk and verification: The diff ships test coverage in `python/sglang/jit_kernel/tests/test_sigmoid_gate_mul.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27846 - fix: per-sequence last-token embedding in EAGLE3/MTP draft for batched multimodal spec decoding

- Link: https://github.com/sgl-project/sglang/pull/27846
- Status/date: merged / 2026-06-11
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +9/-8, 31 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix: per-sequence last-token embedding in EAGLE3/MTP draft for batched multimodal spec decoding"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/llama_eagle3.py`; technical summary: Covers "fix: per-sequence last-token embedding in EAGLE3/MTP draft for batched multimodal spec decoding"; the main implementation surface is `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/llama_eagle3.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_mtp.py` modified +5/-5 (10 lines); hunks: -163,11 +163,11 @@ def forward(; symbols: forward, touching `forward`; `python/sglang/srt/models/llama_eagle3.py` modified +4/-3 (7 lines); hunks: -198,9 +198,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +5/-5 (10 lines); hunks: -163,11 +163,11 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/llama_eagle3.py` modified +4/-3 (7 lines); hunks: -198,9 +198,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -163,11 +163,11 @@ def forward(
-                input_embeds = torch.cat(
-                    [
-                        input_embeds[:-1],
-                        self.model.embed_tokens(input_ids[-1].unsqueeze(0)),
-                    ]
+                last_indices = (
diff -- python/sglang/srt/models/llama_eagle3.py
@@ -198,9 +198,10 @@ def forward(
-                embeds = torch.cat(
-                    [embeds[:-1], self.embed_tokens(input_ids[-1].unsqueeze(0))]
-                )
+                last_indices = (
+                    forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
+                ).long()
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +5/-5; `python/sglang/srt/models/llama_eagle3.py` modified +4/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/llama_eagle3.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27964 - [Spec] Retire Spec V1

- Link: https://github.com/sgl-project/sglang/pull/27964
- Status/date: merged / 2026-06-11
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 46 files, +111/-252, 1422 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Spec] Retire Spec V1"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py`; technical summary: Covers "[Spec] Retire Spec V1"; the main implementation surface is `test/registered/ep/test_deepep_large.py`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `python/sglang/srt/arg_groups/speculative_hook.py`. File-level evidence, code excerpts, and validation risks are preserved below.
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

### PR #23862 - Fix --mem-fraction-static not accounting for EAGLE draft model KV cache

- Link: https://github.com/sgl-project/sglang/pull/23862
- Status/date: merged / 2026-06-12
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 22 files, +688/-295, 1511 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix --mem-fraction-static not accounting for EAGLE draft model KV cache"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/model_executor/model_runner.py`, `test/registered/unit/configs/test_model_config_shapes.py`, `python/sglang/srt/configs/model_config.py`; technical summary: Covers "Fix --mem-fraction-static not accounting for EAGLE draft model KV cache"; the main implementation surface is `python/sglang/srt/model_executor/model_runner.py`, `test/registered/unit/configs/test_model_config_shapes.py`, `python/sglang/srt/configs/model_config.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/model_executor/model_runner.py` modified +124/-63 (187 lines); hunks: -449,41 +449,54 @@ def __init__(; -541,8 +554,9 @@ def __init__(; symbols: __init__, _build_model_config, touching `__init__, _build_model_config`; `test/registered/unit/configs/test_model_config_shapes.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: _make_text_config, TestModelConfigShapes, _derive_shapes, test_optional_head_dims_default_when_none, touching `_make_text_config, TestModelConfigShapes, _derive_shapes`; `python/sglang/srt/configs/model_config.py` modified +34/-27 (61 lines); hunks: -12,6 +12,7; -198,13 +199,18 @@ def __init__(; symbols: __init__, _derive_context_length, _derive_model_shapes, touching `__init__, _derive_context_length, _derive_model_shapes`; `test/registered/unit/model_executor/test_pool_configurator.py` modified +31/-0 (31 lines); hunks: -83,6 +83,8 @@ def _make_model_runner(; -303,6 +305,35 @@ def test_constraint_respected(self):; symbols: _make_model_runner, test_constraint_respected, TestEagleConfigurator, test_eagle_does_not_exceed_budget, touching `_make_model_runner, test_constraint_respected, TestEagleConfigurator`.
- Code diff details:
  - `python/sglang/srt/model_executor/model_runner.py` modified +124/-63 (187 lines); hunks: -449,41 +449,54 @@ def __init__(; -541,8 +554,9 @@ def __init__(; symbols: __init__, _build_model_config
  - `test/registered/unit/configs/test_model_config_shapes.py` added +71/-0 (71 lines); hunks: -0,0 +1,71; symbols: _make_text_config, TestModelConfigShapes, _derive_shapes, test_optional_head_dims_default_when_none
  - `python/sglang/srt/configs/model_config.py` modified +34/-27 (61 lines); hunks: -12,6 +12,7; -198,13 +199,18 @@ def __init__(; symbols: __init__, _derive_context_length, _derive_model_shapes
  - `test/registered/unit/model_executor/test_pool_configurator.py` modified +31/-0 (31 lines); hunks: -83,6 +83,8 @@ def _make_model_runner(; -303,6 +305,35 @@ def test_constraint_respected(self):; symbols: _make_model_runner, test_constraint_respected, TestEagleConfigurator, test_eagle_does_not_exceed_budget
  - `python/sglang/srt/model_executor/pool_configurator.py` modified +18/-0 (18 lines); hunks: -104,6 +104,24 @@ def __init__(self, mr: ModelRunner):; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -449,41 +449,54 @@ def __init__(
+        self.eagle_draft_num_layers = None
-        if self.spec_algorithm.is_eagle3() and not self.is_draft_worker:
-            # load draft config
-            draft_model_config = ModelConfig.from_server_args(
+        if (
+            (self.spec_algorithm.is_eagle() or self.spec_algorithm.is_standalone())
diff -- test/registered/unit/configs/test_model_config_shapes.py
@@ -0,0 +1,71 @@
+"""Unit tests for ModelConfig shape normalization."""
+import unittest
+from types import SimpleNamespace
+from sglang.srt.configs.model_config import ModelConfig
+from sglang.test.ci.ci_register import register_cpu_ci
+from sglang.test.test_utils import CustomTestCase
diff -- python/sglang/srt/configs/model_config.py
@@ -12,6 +12,7 @@
```

- Reviewed files:
  - runtime: `python/sglang/srt/model_executor/model_runner.py` modified +124/-63; `python/sglang/srt/configs/model_config.py` modified +34/-27; `python/sglang/srt/model_executor/pool_configurator.py` modified +18/-0; `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +11/-6; `python/sglang/srt/models/qwen3_5_mtp.py` modified +4/-3; `python/sglang/srt/models/qwen3_next_mtp.py` modified +4/-3
  - tests: `test/registered/unit/configs/test_model_config_shapes.py` added +71/-0; `test/registered/unit/model_executor/test_pool_configurator.py` modified +31/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/configs/test_model_config_shapes.py`, `test/registered/unit/model_executor/test_pool_configurator.py`, `test/registered/unit/spec/test_eagle_worker_v2_topk1_fastpath.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #26924 - [4/N] Qwen3.5Opt: Overlap mamba verify update with draft extend

- Link: https://github.com/sgl-project/sglang/pull/26924
- Status/date: merged / 2026-06-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `aea0e308537a`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 7 files, +534/-16, 647 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[4/N] Qwen3.5Opt: Overlap mamba verify update with draft extend"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[4/N] Qwen3.5Opt: Overlap mamba verify update with draft extend"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +3/-10 (13 lines); hunks: -47,6 +47,7; -883,7 +884,7 @@ def forward_prepare_native(self, positions, hidden_states):; symbols: forward_prepare_native, self_attention, touching `forward_prepare_native, self_attention`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-10 (13 lines); hunks: -47,6 +47,7; -883,7 +884,7 @@ def forward_prepare_native(self, positions, hidden_states):; symbols: forward_prepare_native, self_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -47,6 +47,7 @@
+from sglang.srt.layers.elementwise import fused_sigmoid_mul
@@ -883,7 +884,7 @@ def forward_prepare_native(self, positions, hidden_states):
-            gate = gate.reshape(*orig_shape, -1)
+            # gate stays as 3D strided view; fused_sigmoid_mul handles it directly
@@ -970,15 +971,7 @@ def self_attention(
-            if _is_hip:
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-10
- Risk and verification: The diff ships test coverage in `test/manual/layers/test_fused_gate_sigmoid_mul_add.py`, `test/manual/layers/test_fused_sigmoid_mul.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27057 - [AMD] move shared expert check function to quark

- Link: https://github.com/sgl-project/sglang/pull/27057
- Status/date: merged / 2026-06-13
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +74/-11, 131 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] move shared expert check function to quark"; model line: Qwen3.5; category: model implementation change; main diff: `python/sglang/srt/layers/quantization/quark/quark.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py`; technical summary: Covers "[AMD] move shared expert check function to quark"; the main implementation surface is `python/sglang/srt/layers/quantization/quark/quark.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/quantization/quark/quark.py` modified +44/-0 (44 lines); hunks: -37,6 +37,18; -492,6 +504,38 @@ def get_moe_scheme(; symbols: QuarkConfig, get_moe_scheme, get_scaled_act_names, can_fuse_shared_expert, touching `QuarkConfig, get_moe_scheme, get_scaled_act_names`; `python/sglang/srt/models/qwen3_5.py` modified +23/-1 (24 lines); hunks: -80,7 +80,11; -1117,6 +1121,21 @@ def get_hidden_dim(self, module_name: str, layer_idx: int):; symbols: get_hidden_dim, _maybe_autodisable_shared_experts_fusion, __init__, touching `get_hidden_dim, _maybe_autodisable_shared_experts_fusion, __init__`; `python/sglang/srt/models/qwen2_moe.py` modified +7/-10 (17 lines); hunks: -156,20 +156,17 @@ def can_fuse_shared_expert(; symbols: can_fuse_shared_expert, touching `can_fuse_shared_expert`.
- Code diff details:
  - `python/sglang/srt/layers/quantization/quark/quark.py` modified +44/-0 (44 lines); hunks: -37,6 +37,18; -492,6 +504,38 @@ def get_moe_scheme(; symbols: QuarkConfig, get_moe_scheme, get_scaled_act_names, can_fuse_shared_expert
  - `python/sglang/srt/models/qwen3_5.py` modified +23/-1 (24 lines); hunks: -80,7 +80,11; -1117,6 +1121,21 @@ def get_hidden_dim(self, module_name: str, layer_idx: int):; symbols: get_hidden_dim, _maybe_autodisable_shared_experts_fusion, __init__
  - `python/sglang/srt/models/qwen2_moe.py` modified +7/-10 (17 lines); hunks: -156,20 +156,17 @@ def can_fuse_shared_expert(; symbols: can_fuse_shared_expert
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/quantization/quark/quark.py
@@ -37,6 +37,18 @@
+_MOE_SHARED_EXPERT_QUANT_LAYER0_BASES: tuple[str, ...] = (
+    "model.layers.0",
+    "model.language_model.layers.0",
+)
+_SHARED_EXPERT_BODY_PROJ_SUFFIXES: tuple[str, ...] = (
+    "gate_proj",
diff -- python/sglang/srt/models/qwen3_5.py
@@ -80,7 +80,11 @@
-from sglang.srt.models.qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock
+from sglang.srt.models.qwen2_moe import (
+    Qwen2MoeMLP,
+    Qwen2MoeSparseMoeBlock,
+    can_fuse_shared_expert,
+)
diff -- python/sglang/srt/models/qwen2_moe.py
@@ -156,20 +156,17 @@ def can_fuse_shared_expert(
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/quantization/quark/quark.py` modified +44/-0; `python/sglang/srt/models/qwen3_5.py` modified +23/-1; `python/sglang/srt/models/qwen2_moe.py` modified +7/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/quantization/quark/quark.py`, `python/sglang/srt/models/qwen2_moe.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28129 - [Spec] Remove deprecated EAGLE v1 DRAFT_EXTEND forward mode

- Link: https://github.com/sgl-project/sglang/pull/28129
- Status/date: merged / 2026-06-13
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 56 files, +219/-2555, 3937 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Spec] Remove deprecated EAGLE v1 DRAFT_EXTEND forward mode"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/layers/attention/triton_backend.py`; technical summary: Covers "[Spec] Remove deprecated EAGLE v1 DRAFT_EXTEND forward mode"; the main implementation surface is `python/sglang/srt/layers/attention/aiter_backend.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/layers/attention/triton_backend.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/attention/aiter_backend.py` modified +2/-157 (159 lines); hunks: -1117,88 +1117,6 @@ def init_forward_metadata(self, forward_batch: ForwardBat...; -1941,72 +1859,6 @@ def _apply_cuda_graph_metadata(; symbols: init_forward_metadata, _apply_cuda_graph_metadata, forward_extend, touching `init_forward_metadata, _apply_cuda_graph_metadata, forward_extend`; `python/sglang/srt/model_executor/forward_batch_info.py` modified +19/-60 (79 lines); hunks: -94,8 +94,6 @@ class ForwardMode(IntEnum):; -115,7 +113,6 @@ def is_extend(self, include_draft_extend_v2: bool = False):; symbols: ForwardMode, is_extend, is_decode_or_idle, is_target_verify, touching `ForwardMode, is_extend, is_decode_or_idle`; `python/sglang/srt/layers/attention/triton_backend.py` modified +20/-52 (72 lines); hunks: -454,31 +454,25 @@ def _update_draft_extend_buffers(; -693,32 +687,6 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: _update_draft_extend_buffers, init_forward_metadata, _build_cuda_graph_forward_metadata, _apply_cuda_graph_metadata, touching `_update_draft_extend_buffers, init_forward_metadata, _build_cuda_graph_forward_metadata`; `python/sglang/srt/layers/attention/flashattention_backend.py` modified +7/-40 (47 lines); hunks: -352,7 +352,7 @@ def init_forward_metadata_out_graph(; -645,9 +645,10 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: init_forward_metadata_out_graph, init_forward_metadata, _fa_cp_attn, _bind_metadata_buffers, touching `init_forward_metadata_out_graph, init_forward_metadata, _fa_cp_attn`.
- Code diff details:
  - `python/sglang/srt/layers/attention/aiter_backend.py` modified +2/-157 (159 lines); hunks: -1117,88 +1117,6 @@ def init_forward_metadata(self, forward_batch: ForwardBat...; -1941,72 +1859,6 @@ def _apply_cuda_graph_metadata(; symbols: init_forward_metadata, _apply_cuda_graph_metadata, forward_extend
  - `python/sglang/srt/model_executor/forward_batch_info.py` modified +19/-60 (79 lines); hunks: -94,8 +94,6 @@ class ForwardMode(IntEnum):; -115,7 +113,6 @@ def is_extend(self, include_draft_extend_v2: bool = False):; symbols: ForwardMode, is_extend, is_decode_or_idle, is_target_verify
  - `python/sglang/srt/layers/attention/triton_backend.py` modified +20/-52 (72 lines); hunks: -454,31 +454,25 @@ def _update_draft_extend_buffers(; -693,32 +687,6 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: _update_draft_extend_buffers, init_forward_metadata, _build_cuda_graph_forward_metadata, _apply_cuda_graph_metadata
  - `python/sglang/srt/layers/attention/flashattention_backend.py` modified +7/-40 (47 lines); hunks: -352,7 +352,7 @@ def init_forward_metadata_out_graph(; -645,9 +645,10 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: init_forward_metadata_out_graph, init_forward_metadata, _fa_cp_attn, _bind_metadata_buffers
  - `python/sglang/srt/layers/attention/dsa_backend.py` modified +11/-33 (44 lines); hunks: -406,9 +406,7 @@ def _build_paged_mqa_schedule_2d_ctx_lens(; -488,7 +486,7 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):; symbols: _build_paged_mqa_schedule_2d_ctx_lens, init_forward_metadata
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/aiter_backend.py
@@ -1117,88 +1117,6 @@ def init_forward_metadata(self, forward_batch: ForwardBatch):
-        elif forward_batch.forward_mode.is_draft_extend():
-            # EAGLE V1: DRAFT_EXTEND mode - uses spec_info.num_accept_tokens
-            if self.use_mla:
-                kv_indices, kv_indptr, qo_indptr, custom_mask = (
-                    spec_info.generate_attn_arg_prefill(
-                        forward_batch.req_pool_indices,
diff -- python/sglang/srt/model_executor/forward_batch_info.py
@@ -94,8 +94,6 @@ class ForwardMode(IntEnum):
-    DRAFT_EXTEND = auto()
@@ -115,7 +113,6 @@ def is_extend(self, include_draft_extend_v2: bool = False):
-            or self == ForwardMode.DRAFT_EXTEND
@@ -148,19 +145,13 @@ def is_decode_or_idle(self):
-    def is_draft_extend(self, include_v2: bool = False):
-        return self == ForwardMode.DRAFT_EXTEND or (
diff -- python/sglang/srt/layers/attention/triton_backend.py
@@ -454,31 +454,25 @@ def _update_draft_extend_buffers(
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/attention/aiter_backend.py` modified +2/-157; `python/sglang/srt/model_executor/forward_batch_info.py` modified +19/-60; `python/sglang/srt/layers/attention/triton_backend.py` modified +20/-52; `python/sglang/srt/layers/attention/flashattention_backend.py` modified +7/-40; `python/sglang/srt/layers/attention/dsa_backend.py` modified +11/-33; `python/sglang/srt/layers/attention/flashinfer_backend.py` modified +2/-24
- Risk and verification: The diff ships test coverage in `python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsa_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/gdn_attention.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27869 - Fix Qwen3.5 deterministic batch-invariant logprobs

- Link: https://github.com/sgl-project/sglang/pull/27869
- Status/date: merged / 2026-06-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/attention/test_qwen35_deterministic.py`; associated commits `171037c3e73d`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 3 files, +56/-5, 104 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fix Qwen3.5 deterministic batch-invariant logprobs"; model line: Qwen3.5; category: bug fix; main diff: `test/registered/attention/test_qwen35_deterministic.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py`, `python/sglang/srt/layers/attention/fla/layernorm_gated.py`; technical summary: Covers "Fix Qwen3.5 deterministic batch-invariant logprobs"; the main implementation surface is `test/registered/attention/test_qwen35_deterministic.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py`, `python/sglang/srt/layers/attention/fla/layernorm_gated.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/attention/test_qwen35_deterministic.py` added +44/-0 (44 lines); hunks: -0,0 +1,44; symbols: TestQwen35Fa3Deterministic, get_model, get_server_args, touching `TestQwen35Fa3Deterministic, get_model, get_server_args`; `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` modified +7/-2 (9 lines); hunks: -13,6 +13,7; -88,6 +89,10; symbols: _use_moe_sum_reduce_torch_compile, inplace_fused_experts, _fused_moe_kernel_sequence, touching `_use_moe_sum_reduce_torch_compile, inplace_fused_experts, _fused_moe_kernel_sequence`; `python/sglang/srt/layers/attention/fla/layernorm_gated.py` modified +5/-3 (8 lines); hunks: -15,6 +15,7; -192,9 +193,10 @@ def _get_sm_count(device: torch.device) -> int:; symbols: _get_sm_count, calc_rows_per_block, touching `_get_sm_count, calc_rows_per_block`.
- Code diff details:
  - `test/registered/attention/test_qwen35_deterministic.py` added +44/-0 (44 lines); hunks: -0,0 +1,44; symbols: TestQwen35Fa3Deterministic, get_model, get_server_args
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` modified +7/-2 (9 lines); hunks: -13,6 +13,7; -88,6 +89,10; symbols: _use_moe_sum_reduce_torch_compile, inplace_fused_experts, _fused_moe_kernel_sequence
  - `python/sglang/srt/layers/attention/fla/layernorm_gated.py` modified +5/-3 (8 lines); hunks: -15,6 +15,7; -192,9 +193,10 @@ def _get_sm_count(device: torch.device) -> int:; symbols: _get_sm_count, calc_rows_per_block
- Key code excerpts:

```diff
diff -- test/registered/attention/test_qwen35_deterministic.py
@@ -0,0 +1,44 @@
+"""
+Usage:
+cd test/srt
+python3 -m unittest test_qwen35_deterministic.TestQwen35Fa3Deterministic
+"""
+import unittest
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py
@@ -13,6 +13,7 @@
+from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
@@ -88,6 +89,10 @@
+def _use_moe_sum_reduce_torch_compile(num_tokens: int) -> bool:
+    return num_tokens <= 32 and not is_batch_invariant_mode_enabled()
@@ -728,7 +733,7 @@ def _fused_moe_kernel_sequence(
-            if num_tokens <= 32:
diff -- python/sglang/srt/layers/attention/fla/layernorm_gated.py
@@ -15,6 +15,7 @@
```

- Reviewed files:
  - tests: `test/registered/attention/test_qwen35_deterministic.py` added +44/-0
  - runtime: `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py` modified +7/-2; `python/sglang/srt/layers/attention/fla/layernorm_gated.py` modified +5/-3
- Risk and verification: The diff ships test coverage in `test/registered/attention/test_qwen35_deterministic.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #27868 - fix(qwen3.5): keep CUDA dual-stream overlap (regressed by #25885)

- Link: https://github.com/sgl-project/sglang/pull/27868
- Status/date: merged / 2026-06-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `d5899b95c4d5`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +12/-4, 39 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(qwen3.5): keep CUDA dual-stream overlap (regressed by #25885)"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "fix(qwen3.5): keep CUDA dual-stream overlap (regressed by #25885)"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +12/-4 (16 lines); hunks: -119,10 +119,10; -594,7 +594,11 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +12/-4 (16 lines); hunks: -119,10 +119,10; -594,7 +594,11 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -119,10 +119,10 @@
-_gdn_use_alt_stream = (
+_gdn_use_alt_stream = _is_cuda or (
-_qknorm_use_alt_stream = (
+_qknorm_use_alt_stream = _is_cuda or (
@@ -594,7 +594,11 @@ def __init__(
-                alt_stream=(alt_stream if _disable_shared_experts_fusion() else None),
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +12/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28293 - [NPU] Add NPU fallback for fused Triton gating kernels

- Link: https://github.com/sgl-project/sglang/pull/28293
- Status/date: merged / 2026-06-16
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +6/-1, 21 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] Add NPU fallback for fused Triton gating kernels"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py`; technical summary: Covers "[NPU] Add NPU fallback for fused Triton gating kernels"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen2_moe.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +5/-1 (6 lines); hunks: -975,7 +975,11 @@ def self_attention(; symbols: self_attention, touching `self_attention`; `python/sglang/srt/models/qwen2_moe.py` modified +1/-0 (1 lines); hunks: -540,6 +540,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +5/-1 (6 lines); hunks: -975,7 +975,11 @@ def self_attention(; symbols: self_attention
  - `python/sglang/srt/models/qwen2_moe.py` modified +1/-0 (1 lines); hunks: -540,6 +540,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -975,7 +975,11 @@ def self_attention(
-            attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
+            if not _is_npu:
+                attn_output = fused_sigmoid_mul(attn_output, gate, inplace=True)
+            else:
+                gate_val = gate.reshape(gate.shape[0], -1) if gate.ndim == 3 else gate
+                attn_output.mul_(torch.sigmoid(gate_val))
diff -- python/sglang/srt/models/qwen2_moe.py
@@ -540,6 +540,7 @@ def forward(
+            and not is_npu()
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +5/-1; `python/sglang/srt/models/qwen2_moe.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen2_moe.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- Link: https://github.com/sgl-project/sglang/pull/28567
- Status/date: merged / 2026-06-18
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 184 files, +1865/-1727, 8932 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add get_parallel(): a structured accessor for parallel-topology state"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`; technical summary: Covers "Add get_parallel(): a structured accessor for parallel-topology state"; the main implementation surface is `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`. File-level evidence, code excerpts, and validation risks are preserved below.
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

### PR #28536 - ci: run GB300 nightly suite in the standard Nvidia nightly workflow

- Link: https://github.com/sgl-project/sglang/pull/28536
- Status/date: merged / 2026-06-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 11 files, +72/-197, 438 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "ci: run GB300 nightly suite in the standard Nvidia nightly workflow"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_qwen35_fp8.py`; technical summary: Covers "ci: run GB300 nightly suite in the standard Nvidia nightly workflow"; the main implementation surface is `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_qwen35_fp8.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/gb300/test_deepseek_v32_nvfp4.py` removed +0/-81 (81 lines); hunks: -1,81 +0,0; symbols: TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4, touching `TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4`; `test/registered/gb300/test_deepseek_v32.py` removed +0/-78 (78 lines); hunks: -1,78 +0,0; symbols: TestDeepseekV32, test_deepseek_v32, touching `TestDeepseekV32, test_deepseek_v32`; `test/registered/gb300/test_qwen35_fp8.py` modified +14/-14 (28 lines); hunks: -17,43 +17,43; -62,7 +62,7 @@ def test_qwen35_fp8(self):; symbols: TestQwen35Fp8, test_qwen35_fp8, touching `TestQwen35Fp8, test_qwen35_fp8`; `.github/workflows/nightly-test-nvidia.yml` modified +27/-0 (27 lines); hunks: -24,6 +24,7 @@ on:; -512,6 +513,31 @@ jobs:.
- Code diff details:
  - `test/registered/gb300/test_deepseek_v32_nvfp4.py` removed +0/-81 (81 lines); hunks: -1,81 +0,0; symbols: TestDeepseekV32Nvfp4, test_deepseek_v32_nvfp4
  - `test/registered/gb300/test_deepseek_v32.py` removed +0/-78 (78 lines); hunks: -1,78 +0,0; symbols: TestDeepseekV32, test_deepseek_v32
  - `test/registered/gb300/test_qwen35_fp8.py` modified +14/-14 (28 lines); hunks: -17,43 +17,43; -62,7 +62,7 @@ def test_qwen35_fp8(self):; symbols: TestQwen35Fp8, test_qwen35_fp8
  - `.github/workflows/nightly-test-nvidia.yml` modified +27/-0 (27 lines); hunks: -24,6 +24,7 @@ on:; -512,6 +513,31 @@ jobs:
  - `test/registered/gb300/test_glm5_nvfp4.py` modified +12/-12 (24 lines); hunks: -16,42 +16,42; symbols: TestGlm5Nvfp4, test_glm5_nvfp4
- Key code excerpts:

```diff
diff -- test/registered/gb300/test_deepseek_v32_nvfp4.py
@@ -1,81 +0,0 @@
-import unittest
-from sglang.test.accuracy_test_runner import AccuracyTestParams
-from sglang.test.ci.ci_register import register_cuda_ci
-from sglang.test.performance_test_runner import PerformanceTestParams
-from sglang.test.run_combined_tests import run_combined_tests
-from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/gb300/test_deepseek_v32.py
@@ -1,78 +0,0 @@
-import unittest
-from sglang.test.accuracy_test_runner import AccuracyTestParams
-from sglang.test.ci.ci_register import register_cuda_ci
-from sglang.test.performance_test_runner import PerformanceTestParams
-from sglang.test.run_combined_tests import run_combined_tests
-from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/gb300/test_qwen35_fp8.py
@@ -17,43 +17,43 @@
```

- Reviewed files:
  - tests: `test/registered/gb300/test_deepseek_v32_nvfp4.py` removed +0/-81; `test/registered/gb300/test_deepseek_v32.py` removed +0/-78; `test/registered/gb300/test_qwen35_fp8.py` modified +14/-14; `test/registered/gb300/test_glm5_nvfp4.py` modified +12/-12; `test/registered/gb300/test_qwen35_nvfp4.py` modified +5/-3; `test/registered/gb300/test_glm5_fp8.py` modified +4/-2
  - ci: `.github/workflows/nightly-test-nvidia.yml` modified +27/-0
- Risk and verification: The diff ships test coverage in `python/sglang/test/performance_test_runner.py`, `test/registered/gb300/test_deepseek_v32.py`, `test/registered/gb300/test_deepseek_v32_nvfp4.py`, `test/registered/gb300/test_glm5_fp8.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28697 - [docs] Add B300 cookbook deployment options

- Link: https://github.com/sgl-project/sglang/pull/28697
- Status/date: merged / 2026-06-19
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 27 files, +503/-69, 1291 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[docs] Add B300 cookbook deployment options"; model line: Qwen3.5; category: performance/backend optimization; main diff: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`; technical summary: Covers "[docs] Add B300 cookbook deployment options"; the main implementation surface is `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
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

### PR #27893 - [NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU

- Link: https://github.com/sgl-project/sglang/pull/27893
- Status/date: merged / 2026-06-22
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 34 files, +2984/-8438, 4706 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`; technical summary: Covers "[NPU] [DOC] Create deployment tutorials for mainstream models on Ascend NPU"; the main implementation surface is `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` removed +0/-6927 (6927 lines); `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx` added +424/-0 (424 lines); hunks: -0,0 +1,424; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` removed +0/-354 (354 lines); hunks: -1,354 +0,0; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx` removed +0/-311 (311 lines); hunks: -1,311 +0,0.
- Code diff details:
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` removed +0/-6927 (6927 lines)
  - `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx` added +424/-0 (424 lines); hunks: -0,0 +1,424
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` removed +0/-354 (354 lines); hunks: -1,354 +0,0
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx` removed +0/-311 (311 lines); hunks: -1,311 +0,0
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx` removed +0/-300 (300 lines); hunks: -1,300 +0,0; symbols: gsm8k
- Key code excerpts:

```diff
diff -- docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx
@@ -0,0 +1,424 @@
+---
+title: "Qwen3-235B-A22B"
+metatags:
+  description: "Deploy Qwen3-235B-A22B model with SGLang on Ascend NPUs, including single-node, multi-node, and PD disaggregation modes."
+---
+## Introduction
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx
@@ -1,354 +0,0 @@
-title: "Qwen3.5 examples"
-metatags:
-  description: "Documentation for Qwen3.5 examples"
-## Environment Preparation
-### Installation
-<Warning>
diff -- docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx
@@ -1,311 +0,0 @@
```

- Reviewed files:
  - docs: `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` removed +0/-6927; `docs_new/docs/hardware-platforms/ascend-npus/model-tutorials/qwen3_235b_a22b.mdx` added +424/-0; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_5_examples.mdx` removed +0/-354; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_kimi_k2.5_examples.mdx` removed +0/-311; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx` removed +0/-300; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_qwen3_examples.mdx` removed +0/-293
- Risk and verification: This is mostly docs/examples in `docs_new/docs.json`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_deepseek_example.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #27870 - [qwen3.5][XPU]Add XPU support for set_embed_and_head and fused QK RMSNorm kernel

- Link: https://github.com/sgl-project/sglang/pull/27870
- Status/date: merged / 2026-06-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `bf231f01a3b3`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +18/-8, 75 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[qwen3.5][XPU]Add XPU support for set_embed_and_head and fused QK RMSNorm kernel"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[qwen3.5][XPU]Add XPU support for set_embed_and_head and fused QK RMSNorm kernel"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +18/-8 (26 lines); hunks: -105,6 +105,7; -116,6 +117,7; symbols: _apply_qk_norm, forward_prepare_native, forward_prepare_hip, forward_prepare_fused_gate, touching `_apply_qk_norm, forward_prepare_native, forward_prepare_hip`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +18/-8 (26 lines); hunks: -105,6 +105,7; -116,6 +117,7; symbols: _apply_qk_norm, forward_prepare_native, forward_prepare_hip, forward_prepare_fused_gate
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -105,6 +105,7 @@
+    is_xpu,
@@ -116,6 +117,7 @@
+_is_xpu = is_xpu()
@@ -867,7 +869,7 @@ def _apply_qk_norm(
-        elif _is_hip:
+        elif _is_hip or _is_xpu:
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +18/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28103 - Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test

- Link: https://github.com/sgl-project/sglang/pull/28103
- Status/date: merged / 2026-06-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +218/-19, 334 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_kimi_k25_nvfp4.py`, `.github/workflows/nightly-test-nvidia.yml`; technical summary: Covers "Add DeepSeek V4 Pro GB300 nightly and expand Kimi K25 nightly test"; the main implementation surface is `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_kimi_k25_nvfp4.py`, `.github/workflows/nightly-test-nvidia.yml`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/gb300/test_deepseek_v4_pro_fp4.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: TestDeepSeekV4ProFp4, test_deepseek_v4_pro_fp4, touching `TestDeepSeekV4ProFp4, test_deepseek_v4_pro_fp4`; `test/registered/gb300/test_kimi_k25_nvfp4.py` modified +26/-10 (36 lines); hunks: -6,9 +6,12; -19,30 +22,43; symbols: TestKimiK25Nvfp4, test_kimi_k25_nvfp4, touching `TestKimiK25Nvfp4, test_kimi_k25_nvfp4`; `.github/workflows/nightly-test-nvidia.yml` modified +18/-3 (21 lines); hunks: -539,7 +539,20 @@ jobs:; -549,8 +562,10 @@ jobs:; `test/run_suite.py` modified +8/-1 (9 lines); hunks: -121,8 +121,15.
- Code diff details:
  - `test/registered/gb300/test_deepseek_v4_pro_fp4.py` added +152/-0 (152 lines); hunks: -0,0 +1,152; symbols: TestDeepSeekV4ProFp4, test_deepseek_v4_pro_fp4
  - `test/registered/gb300/test_kimi_k25_nvfp4.py` modified +26/-10 (36 lines); hunks: -6,9 +6,12; -19,30 +22,43; symbols: TestKimiK25Nvfp4, test_kimi_k25_nvfp4
  - `.github/workflows/nightly-test-nvidia.yml` modified +18/-3 (21 lines); hunks: -539,7 +539,20 @@ jobs:; -549,8 +562,10 @@ jobs:
  - `test/run_suite.py` modified +8/-1 (9 lines); hunks: -121,8 +121,15
  - `test/registered/gb300/test_glm5_fp8.py` modified +4/-1 (5 lines); hunks: -7,7 +7,10
- Key code excerpts:

```diff
diff -- test/registered/gb300/test_deepseek_v4_pro_fp4.py
@@ -0,0 +1,152 @@
+import unittest
+from sglang.test.accuracy_test_runner import AccuracyTestParams
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.performance_test_runner import PerformanceTestParams
+from sglang.test.run_combined_tests import run_combined_tests
+from sglang.test.test_utils import ModelLaunchSettings
diff -- test/registered/gb300/test_kimi_k25_nvfp4.py
@@ -6,9 +6,12 @@
-register_cuda_ci(est_time=7200, suite="nightly-4-gpu-gb300", nightly=True)
+register_cuda_ci(
+    est_time=7200, suite="nightly-4-gpu-gb300-kimi-k25-nvfp4", nightly=True
+)
+DRAFT_MODEL_PATH = "lightseekorg/kimi-k2.5-eagle3-mla"
@@ -19,30 +22,43 @@
diff -- .github/workflows/nightly-test-nvidia.yml
@@ -539,7 +539,20 @@ jobs:
```

- Reviewed files:
  - tests: `test/registered/gb300/test_deepseek_v4_pro_fp4.py` added +152/-0; `test/registered/gb300/test_kimi_k25_nvfp4.py` modified +26/-10; `test/run_suite.py` modified +8/-1; `test/registered/gb300/test_glm5_fp8.py` modified +4/-1; `test/registered/gb300/test_kimi_k25.py` modified +4/-1; `test/registered/gb300/test_qwen35_nvfp4.py` modified +4/-1
  - ci: `.github/workflows/nightly-test-nvidia.yml` modified +18/-3
- Risk and verification: The diff ships test coverage in `test/registered/gb300/test_deepseek_v4_pro_fp4.py`, `test/registered/gb300/test_glm5_fp8.py`, `test/registered/gb300/test_glm5_nvfp4.py`, `test/registered/gb300/test_kimi_k25.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #28320 - Fused QK GemmaRMSNorm + RoPE + gate kernel for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/28320
- Status/date: merged / 2026-06-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `4a8200565e1c`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 4 files, +244/-7, 292 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Fused QK GemmaRMSNorm + RoPE + gate kernel for Qwen3.5"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "Fused QK GemmaRMSNorm + RoPE + gate kernel for Qwen3.5"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +40/-1 (41 lines); hunks: -137,6 +137,11 @@ def _disable_shared_experts_fusion() -> bool:; -887,6 +892,35 @@ def _apply_qk_norm(; symbols: _disable_shared_experts_fusion, _apply_qk_norm, forward_prepare_cuda_fused, forward_prepare_native, touching `_disable_shared_experts_fusion, _apply_qk_norm, forward_prepare_cuda_fused`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +40/-1 (41 lines); hunks: -137,6 +137,11 @@ def _disable_shared_experts_fusion() -> bool:; -887,6 +892,35 @@ def _apply_qk_norm(; symbols: _disable_shared_experts_fusion, _apply_qk_norm, forward_prepare_cuda_fused, forward_prepare_native
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -137,6 +137,11 @@ def _disable_shared_experts_fusion() -> bool:
+if _is_cuda:
+    from sglang.srt.layers.fused_qk_rmsnorm_rope_gate import (
+        fused_qk_gemma_rmsnorm_rope_gate,
+    )
@@ -887,6 +892,35 @@ def _apply_qk_norm(
+    def forward_prepare_cuda_fused(self, positions, hidden_states):
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +40/-1
- Risk and verification: The diff ships test coverage in `test/registered/unit/hardware_backend/mlx/test_attention_patching.py`, `test/registered/unit/hardware_backend/mlx/test_mlx_runner_pool_contract.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #29267 - [CPU] add indices in chunk_gated_delta_rule

- Link: https://github.com/sgl-project/sglang/pull/29267
- Status/date: merged / 2026-06-25
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 8 files, +49/-17, 236 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CPU] add indices in chunk_gated_delta_rule"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py`, `python/sglang/srt/model_executor/cpu_graph_runner.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`; technical summary: Covers "[CPU] add indices in chunk_gated_delta_rule"; the main implementation surface is `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py`, `python/sglang/srt/model_executor/cpu_graph_runner.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +2/-1 (3 lines); hunks: -141,9 +141,10 @@ def extend(; symbols: extend, touching `extend`; `python/sglang/srt/model_executor/cpu_graph_runner.py` modified +2/-1 (3 lines); hunks: -534,7 +534,8 @@ def _(; symbols: _, touching `_`; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +1/-1 (2 lines); hunks: -503,7 +503,7 @@ def forward_extend(; symbols: forward_extend, touching `forward_extend`; `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -984,7 +984,7 @@ def self_attention(; symbols: self_attention, touching `self_attention`.
- Code diff details:
  - `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +2/-1 (3 lines); hunks: -141,9 +141,10 @@ def extend(; symbols: extend
  - `python/sglang/srt/model_executor/cpu_graph_runner.py` modified +2/-1 (3 lines); hunks: -534,7 +534,8 @@ def _(; symbols: _
  - `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +1/-1 (2 lines); hunks: -503,7 +503,7 @@ def forward_extend(; symbols: forward_extend
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -984,7 +984,7 @@ def self_attention(; symbols: self_attention
  - `sgl-kernel/csrc/cpu/mamba/fla.cpp` modified +21/-6 (27 lines); hunks: -864,6 +864,7 @@ template; -956,7 +957,7 @@ void chunk_gated_delta_rule_fwd_inter_kernel_impl(
- Key code excerpts:

```diff
diff -- python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py
@@ -141,9 +141,10 @@ def extend(
-        if is_npu() or is_cpu():
+        if is_npu():
diff -- python/sglang/srt/model_executor/cpu_graph_runner.py
@@ -534,7 +534,8 @@ def _(
-        eps,
+        initial_state_indices,
+        eps=1e-6,
diff -- python/sglang/srt/layers/attention/linear/gdn_backend.py
@@ -503,7 +503,7 @@ def forward_extend(
-            if (is_npu() or is_cpu()) and last_recurrent_state is not None:
+            if is_npu() and last_recurrent_state is not None:
diff -- python/sglang/srt/models/qwen3_5.py
@@ -984,7 +984,7 @@ def self_attention(
-            if not _is_npu:
+            if not (_is_npu or _is_cpu):
diff -- sgl-kernel/csrc/cpu/mamba/fla.cpp
```

- Reviewed files:
  - runtime: `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +2/-1; `python/sglang/srt/model_executor/cpu_graph_runner.py` modified +2/-1; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +1/-1; `python/sglang/srt/models/qwen3_5.py` modified +1/-1
  - other: `sgl-kernel/csrc/cpu/mamba/fla.cpp` modified +21/-6; `sgl-kernel/csrc/cpu/torch_extension_cpu.cpp` modified +3/-2; `sgl-kernel/python/sgl_kernel/mamba.py` modified +2/-0
  - tests: `test/registered/cpu/test_mamba.py` modified +17/-5
- Risk and verification: The diff ships test coverage in `test/registered/cpu/test_mamba.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #29378 - [CPU] enable fused_sigmoid_mul on CPU device

- Link: https://github.com/sgl-project/sglang/pull/29378
- Status/date: merged / 2026-06-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `3217410cf653`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +144/-35, 245 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-1 (5 lines); hunks: -142,6 +142,9 @@ def _disable_shared_experts_fusion() -> bool:; -1023,7 +1026,7 @@ def self_attention(; symbols: _disable_shared_experts_fusion, self_attention, touching `_disable_shared_experts_fusion, self_attention`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-1 (5 lines); hunks: -142,6 +142,9 @@ def _disable_shared_experts_fusion() -> bool:; -1023,7 +1026,7 @@ def self_attention(; symbols: _disable_shared_experts_fusion, self_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -142,6 +142,9 @@ def _disable_shared_experts_fusion() -> bool:
+if _is_cpu:
+    fused_sigmoid_mul = torch.ops.sgl_kernel.fused_sigmoid_mul_cpu
@@ -1023,7 +1026,7 @@ def self_attention(
-            if not (_is_npu or _is_cpu):
+            if not _is_npu:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30137 - [refactor] Config resolution pipeline: full-stack review (10-PR series, review only)

- Link: https://github.com/sgl-project/sglang/pull/30137
- Status/date: merged / 2026-07-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `8fb99bbaf8dc`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 74 files, +2035/-628, 4159 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +9/-6 (15 lines); hunks: -91,8 +91,7; -134,7 +133,7; symbols: _disable_shared_experts_fusion, get_hidden_dim, _maybe_autodisable_shared_experts_fusion, touching `_disable_shared_experts_fusion, get_hidden_dim, _maybe_autodisable_shared_experts_fusion`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-2 (4 lines); hunks: -34,7 +34,7; -148,7 +148,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +9/-6 (15 lines); hunks: -91,8 +91,7; -134,7 +133,7; symbols: _disable_shared_experts_fusion, get_hidden_dim, _maybe_autodisable_shared_experts_fusion
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-2 (4 lines); hunks: -34,7 +34,7; -148,7 +148,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -91,8 +91,7 @@
-from sglang.srt.runtime_context import get_parallel
-from sglang.srt.server_args import get_global_server_args
+from sglang.srt.runtime_context import get_flags, get_parallel
@@ -134,7 +133,7 @@
-    return get_global_server_args().disable_shared_experts_fusion
+    return get_flags().disable_shared_experts_fusion
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -34,7 +34,7 @@
-from sglang.srt.runtime_context import get_parallel
+from sglang.srt.runtime_context import get_flags, get_parallel
@@ -148,7 +148,7 @@ def forward(
-            and get_global_server_args().quantization is not None
+            and get_flags().quantization is not None
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +9/-6; `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #27906 - [Model] Support Qwen3.6 ModelOpt mixed NVFP4

- Link: https://github.com/sgl-project/sglang/pull/27906
- Status/date: merged / 2026-07-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `b1942fc3ea95`
- Generated inventory (not a manual audit): GitHub files API, 8 files, +450/-42, 783 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +10/-1 (11 lines); hunks: -59,7 +59,10 @@ def __init__(; -135,6 +138,12 @@ def set_embed_and_head(self, embed, head):; symbols: __init__, set_embed_and_head, set_lm_head_from_target, forward

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -59,7 +59,10 @@ def __init__(
-        if quant_config and quant_config.get_name() == "modelopt_fp4":
+        if quant_config and quant_config.get_name() in (
+            "modelopt_fp4",
+            "modelopt_mixed",
+        ):
@@ -135,6 +138,12 @@ def set_embed_and_head(self, embed, head):
```

### PR #30216 - [CPU] add fused_qk_gemma_norm and refactor norm kernel implementation

- Link: https://github.com/sgl-project/sglang/pull/30216
- Status/date: merged / 2026-07-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `30fb0dd8516b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 6 files, +958/-1106, 2398 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +6/-2 (8 lines); hunks: -143,6 +143,10 @@ def _disable_shared_experts_fusion() -> bool:; -876,7 +880,7 @@ def _apply_qk_norm(; symbols: _disable_shared_experts_fusion, _apply_qk_norm, self_attention, touching `_disable_shared_experts_fusion, _apply_qk_norm, self_attention`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-2 (8 lines); hunks: -143,6 +143,10 @@ def _disable_shared_experts_fusion() -> bool:; -876,7 +880,7 @@ def _apply_qk_norm(; symbols: _disable_shared_experts_fusion, _apply_qk_norm, self_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -143,6 +143,10 @@ def _disable_shared_experts_fusion() -> bool:
+    fused_qk_gemma_rmsnorm = torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_cpu
+    fused_qk_gemma_rmsnorm_with_gate = (
+        torch.ops.sgl_kernel.fused_qk_gemma_rmsnorm_with_gate_cpu
+    )
@@ -876,7 +880,7 @@ def _apply_qk_norm(
-        elif _is_hip or _is_xpu:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30346 - [refactor] Read resolved config from server_args fields; retire the flags mirror tier

- Link: https://github.com/sgl-project/sglang/pull/30346
- Status/date: merged / 2026-07-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `be32c575983a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 60 files, +236/-793, 2167 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -91,7 +91,7; -133,7 +133,7; symbols: _disable_shared_experts_fusion, _maybe_autodisable_shared_experts_fusion, touching `_disable_shared_experts_fusion, _maybe_autodisable_shared_experts_fusion`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-2 (4 lines); hunks: -34,7 +34,7; -157,7 +157,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -91,7 +91,7; -133,7 +133,7; symbols: _disable_shared_experts_fusion, _maybe_autodisable_shared_experts_fusion
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-2 (4 lines); hunks: -34,7 +34,7; -157,7 +157,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -91,7 +91,7 @@
-from sglang.srt.runtime_context import get_flags, get_parallel
+from sglang.srt.runtime_context import get_parallel, get_server_args
@@ -133,7 +133,7 @@
-    return get_flags().disable_shared_experts_fusion
+    return get_server_args().disable_shared_experts_fusion
@@ -1177,7 +1177,7 @@ def _maybe_autodisable_shared_experts_fusion(self, config, quant_config):
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -34,7 +34,7 @@
-from sglang.srt.runtime_context import get_flags, get_parallel
+from sglang.srt.runtime_context import get_parallel, get_server_args
@@ -157,7 +157,7 @@ def forward(
-            and get_flags().quantization is not None
+            and get_server_args().quantization is not None
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-3; `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30348 - [refactor] ctx.resources: named slots, stream leases, and workspace buffer leases

- Link: https://github.com/sgl-project/sglang/pull/30348
- Status/date: merged / 2026-07-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `7709a1f358d4`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 45 files, +336/-172, 1204 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -91,7 +91,7; -1206,7 +1206,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -91,7 +91,7; -1206,7 +1206,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -91,7 +91,7 @@
-from sglang.srt.runtime_context import get_parallel, get_server_args
+from sglang.srt.runtime_context import get_parallel, get_server_args, get_stream
@@ -1206,7 +1206,7 @@ def __init__(
-        alt_stream = torch.cuda.Stream() if _is_cuda or _hip_use_alt_stream else None
+        alt_stream = get_stream("alt") if _is_cuda or _hip_use_alt_stream else None
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30493 - [refactor] Retire the legacy config accessor and the remaining process singletons

- Link: https://github.com/sgl-project/sglang/pull/30493
- Status/date: merged / 2026-07-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `1f15308dca98`
- Generated inventory (not a manual audit): GitHub files API, 158 files, +773/-710, 4840 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +1/-5 (6 lines); hunks: -35,7 +35,6; -64,10 +63,7 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -35,7 +35,6 @@
-from sglang.srt.server_args import get_global_server_args
@@ -64,10 +63,7 @@ def __init__(
-        if (
-            is_npu()
-            and get_global_server_args().speculative_draft_model_quantization is None
-        ):
```

### PR #30802 - [refactor] Move MLP collective flags onto ForwardFlags

- Link: https://github.com/sgl-project/sglang/pull/30802
- Status/date: merged / 2026-07-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `fc2ef3530886`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 37 files, +469/-546, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +34/-29 (63 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +34/-29 (63 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +34/-29
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #30787 - [Kernel] Migrate top-level srt/layers stray kernels to sglang.kernels (RFC #29630, Phase 2.5, 3/7)

- Link: https://github.com/sgl-project/sglang/pull/30787
- Status/date: merged / 2026-07-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `e9ef06c56084`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 37 files, +269/-177, 769 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -25,6 +25,7; -45,7 +46,6; symbols: _disable_shared_experts_fusion, touching `_disable_shared_experts_fusion`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-2 (4 lines); hunks: -25,6 +25,7; -45,7 +46,6; symbols: _disable_shared_experts_fusion
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -25,6 +25,7 @@
+from sglang.kernels.ops.layernorm.elementwise import fused_sigmoid_mul
@@ -45,7 +46,6 @@
-from sglang.srt.layers.elementwise import fused_sigmoid_mul
@@ -142,7 +142,7 @@ def _disable_shared_experts_fusion() -> bool:
-    from sglang.srt.layers.fused_qk_rmsnorm_rope_gate import (
+    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31171 - [CPU] add fused input proj for qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/31171
- Status/date: merged / 2026-07-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `41e0b4b3695e`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 5 files, +238/-94, 471 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CPU] add fused input proj for qwen3.5"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[CPU] add fused input proj for qwen3.5"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +33/-18 (51 lines); hunks: -112,6 +112,7; -152,6 +153,9 @@ def _disable_shared_experts_fusion() -> bool:; symbols: _disable_shared_experts_fusion, __init__, _forward_input_proj, forward, touching `_disable_shared_experts_fusion, __init__, _forward_input_proj`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +33/-18 (51 lines); hunks: -112,6 +112,7; -152,6 +153,9 @@ def _disable_shared_experts_fusion() -> bool:; symbols: _disable_shared_experts_fusion, __init__, _forward_input_proj, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -112,6 +112,7 @@
+    use_intel_amx_backend,
@@ -152,6 +153,9 @@ def _disable_shared_experts_fusion() -> bool:
+    fused_qkvzba_split_reshape_cat_contiguous = (
+        torch.ops.sgl_kernel.fused_qkvzba_split_reshape_cat_contiguous_cpu
+    )
@@ -233,6 +237,17 @@ def __init__(
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +33/-18
- Risk and verification: The diff ships test coverage in `test/registered/cpu/test_qwen3.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #31258 - [AMD] Update qwen3.5 cookbook

- Link: https://github.com/sgl-project/sglang/pull/31258
- Status/date: merged / 2026-07-15
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +8/-2, 31 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Update qwen3.5 cookbook"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "[AMD] Update qwen3.5 cookbook"; the main implementation surface is `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-1 (6 lines); hunks: -435,7 +435,11 @@ export const Qwen35Deployment = () => {; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-1 (4 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo...; -258,6 +258,8 @@ Deploy Qwen3.5-397B-A17B with the following command (MI300X/....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-1 (6 lines); hunks: -435,7 +435,11 @@ export const Qwen35Deployment = () => {
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-1 (4 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo...; -258,6 +258,8 @@ Deploy Qwen3.5-397B-A17B with the following command (MI300X/...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -435,7 +435,11 @@ export const Qwen35Deployment = () => {
-      cmd = "SGLANG_USE_AITER=1 \\\nSGLANG_USE_AITER_UNIFIED_ATTN=1 \\\n" + cmd;
+      let amdEnv = "SGLANG_USE_AITER=1 \\\nSGLANG_USE_AITER_UNIFIED_ATTN=1 \\\nAITER_FLYDSL_FORCE=1 \\\n";
+      if (MOE_MODELS.has(model)) {
+        amdEnv += "SGLANG_MAMBA_SSM_DTYPE=bfloat16 \\\n";
+      }
+      cmd = amdEnv + cmd;
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -127,7 +127,7 @@ This section provides deployment configurations optimized for different hardware
-- **AMD GPUs (MI300X / MI325X / MI355X):** Use `SGLANG_USE_AITER=1` and `SGLANG_USE_AITER_UNIFIED_ATTN=1` with `--attention-backend aiter`, which requires `--page-size 16` and can
+- **AMD GPUs (MI300X / MI325X / MI355X):** Use `SGLANG_USE_AITER=1` and `SGLANG_USE_AITER_UNIFIED_ATTN=1` with `--attention-backend aiter`, which requires `--page-size 16` and can
@@ -258,6 +258,8 @@ Deploy Qwen3.5-397B-A17B with the following command (MI300X/MI325X/MI355X):
+AITER_FLYDSL_FORCE=1 \
+SGLANG_MAMBA_SSM_DTYPE=bfloat16 \
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-1; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-1
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #30795 - [Kernel] Relocate vendored fla and mamba kernel trees to sglang.kernels (RFC #29630, Phase 2.5, 7/7)

- Link: https://github.com/sgl-project/sglang/pull/30795
- Status/date: merged / 2026-07-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `4aadf94146b1`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 88 files, +225/-182, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31454 - cookbook(qwen3.5): bump AMD ROCm docker images to v0.5.15.post1

- Link: https://github.com/sgl-project/sglang/pull/31454
- Status/date: merged / 2026-07-16
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 1 files, +2/-2, 13 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "cookbook(qwen3.5): bump AMD ROCm docker images to v0.5.15.post1"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "cookbook(qwen3.5): bump AMD ROCm docker images to v0.5.15.post1"; the main implementation surface is `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2 (4 lines); hunks: -103,10 +103,10 @@ uv pip install 'git+https://github.com/sgl-project/sglang.....
- Code diff details:
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2 (4 lines); hunks: -103,10 +103,10 @@ uv pip install 'git+https://github.com/sgl-project/sglang....
- Key code excerpts:

```diff
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -103,10 +103,10 @@ uv pip install 'git+https://github.com/sgl-project/sglang.git#subdirectory=pytho
-docker pull lmsysorg/sglang-rocm:v0.5.12.post1-rocm720-mi30x-20260604
+docker pull lmsysorg/sglang-rocm:v0.5.15.post1-rocm720-mi30x-20260715
-docker pull lmsysorg/sglang-rocm:v0.5.12.post1-rocm720-mi35x-20260604
+docker pull lmsysorg/sglang-rocm:v0.5.15.post1-rocm720-mi35x-20260715
```

- Reviewed files:
  - docs: `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #31174 - fix: Qwen3.5-35B-A3B-AWQ w2_weight KeyError and related params for CPU

- Link: https://github.com/sgl-project/sglang/pull/31174
- Status/date: merged / 2026-07-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `302c3b97d2d0`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +3/-1, 18 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix: Qwen3.5-35B-A3B-AWQ w2_weight KeyError and related params for CPU"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "fix: Qwen3.5-35B-A3B-AWQ w2_weight KeyError and related params for CPU"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -301,7 +301,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -301,7 +301,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -301,7 +301,7 @@ def __init__(
-            dtype=config.torch_dtype,
+            dtype=torch.get_default_dtype(),
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/quantization/awq/awq.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31737 - [AMD] Update qwen3.5 cookbook

- Link: https://github.com/sgl-project/sglang/pull/31737
- Status/date: merged / 2026-07-20
- Trace source: preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 2 files, +13/-5, 47 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Update qwen3.5 cookbook"; model line: Qwen3.5; category: docs/tests/CI; main diff: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "[AMD] Update qwen3.5 cookbook"; the main implementation surface is `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +12/-4 (16 lines); hunks: -433,16 +433,22 @@ export const Qwen35Deployment = () => {; -464,8 +470,10 @@ export const Qwen35Deployment = () => {; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +12/-4 (16 lines); hunks: -433,16 +433,22 @@ export const Qwen35Deployment = () => {; -464,8 +470,10 @@ export const Qwen35Deployment = () => {
  - `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs_new/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -433,16 +433,22 @@ export const Qwen35Deployment = () => {
-    // which requires --page-size 16. Enable AITER allreduce fusion for multi-GPU.
+    // which requires --page-size 16. Multi-GPU runs enable AITER allreduce fusion,
+    // except the MXFP4 MI355X recipe, which uses ROCm INT8 quantized quick
+    // all-reduce (ROCM_QUICK_REDUCE_QUANTIZATION=INT8) instead.
+      const amdFp4 = quantization === 'fp4' && hardware === 'mi355x';
+      if (amdFp4) {
diff -- docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -127,7 +127,7 @@ This section provides deployment configurations optimized for different hardware
-- **AMD GPUs (MI300X / MI325X / MI355X):** Use `SGLANG_USE_AITER=1` and `SGLANG_USE_AITER_UNIFIED_ATTN=1` with `--attention-backend aiter`, which requires `--page-size 16` and can
+- **AMD GPUs (MI300X / MI325X / MI355X):** Use `SGLANG_USE_AITER=1` and `SGLANG_USE_AITER_UNIFIED_ATTN=1` with `--attention-backend aiter`, which requires `--page-size 16` and can
```

- Reviewed files:
  - docs: `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +12/-4; `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1
- Risk and verification: This is mostly docs/examples in `docs_new/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #24651 - [AMD] Add fused all-reduce RMSNorm per-group quant for Qwen3.5 FP8

- Link: https://github.com/sgl-project/sglang/pull/24651
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py`; associated commits `e8e765b9d657`; preserved from an explicit existing history/skill citation
- Diff scope read: GitHub Pull Request files API returned 9 files, +1192/-8, 1376 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Add fused all-reduce RMSNorm per-group quant for Qwen3.5 FP8"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py`; technical summary: Covers "[AMD] Add fused all-reduce RMSNorm per-group quant for Qwen3.5 FP8"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +115/-0 (115 lines); hunks: -157,6 +157,56 @@ def _disable_shared_experts_fusion() -> bool:; -490,6 +540,14 @@ def fix_query_key_value_ordering(; symbols: _disable_shared_experts_fusion, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple, _select_fused_ar_input_for_linear, touching `_disable_shared_experts_fusion, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple`; `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: FusionVariant, _base_url_with_port_offset, get_fusion_variants, _parse_gsm8k_metrics, touching `FusionVariant, _base_url_with_port_offset, get_fusion_variants`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +115/-0 (115 lines); hunks: -157,6 +157,56 @@ def _disable_shared_experts_fusion() -> bool:; -490,6 +540,14 @@ def fix_query_key_value_ordering(; symbols: _disable_shared_experts_fusion, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple, _select_fused_ar_input_for_linear
  - `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py` added +234/-0 (234 lines); hunks: -0,0 +1,234; symbols: FusionVariant, _base_url_with_port_offset, get_fusion_variants, _parse_gsm8k_metrics
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -157,6 +157,56 @@ def _disable_shared_experts_fusion() -> bool:
+@lru_cache(maxsize=1)
+def _enable_qwen35_fused_ar_quant() -> bool:
+    """Gate the fused AR+RMSNorm+per-group-FP8-quant path for Qwen3.5.
+    The single-kernel backend is ROCm/aiter/gfx95-only. The model gate stays
+    tied to ROCm/aiter so non-gfx95 HIP can keep the existing 2-kernel fallback
+    behavior for tuple handoff when this branch is used. It replaces the
diff -- test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py
@@ -0,0 +1,234 @@
+"""MI35x PR-CI accuracy coverage for Qwen3.5-FP8 aiter AR-fusion.
+PR-specific fused AR+RMSNorm+per-group-quant accuracy check. The file runs in
+the 8-GPU MI35x stage-c suite and launches two TP4 servers in parallel:
+* GPUs 0-3: fused AR+RMSNorm+per-group FP8 quant enabled.
+* GPUs 4-7: same launch with SGLANG_DISABLE_FUSED_AR_QUANT=1 fallback.
+Each server runs GSM8K and reports accuracy, invalid rate, latency, and output
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +115/-0
  - tests: `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py` added +234/-0
- Risk and verification: The diff ships test coverage in `test/registered/amd/perf/mi35x/test_qwen35_fp8_ar_fusion_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #31814 - config: read resolved config via namespace accessors

- Link: https://github.com/sgl-project/sglang/pull/31814
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `11a4c2d05771`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 162 files, +1103/-1209, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-6 (10 lines); `python/sglang/srt/models/qwen3_5_mtp.py` modified +7/-3 (10 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-6 (10 lines)
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +7/-3 (10 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-6; `python/sglang/srt/models/qwen3_5_mtp.py` modified +7/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32045 - [Kernel] Phase 4 batch-3: migrate tangled JIT subsystems + new groups into kernels.ops (RFC #29630)

- Link: https://github.com/sgl-project/sglang/pull/32045
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `74338e94f10e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 389 files, +8187/-8159, 19895 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-4 (7 lines); hunks: -22,12 +22,11.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-4 (7 lines); hunks: -22,12 +22,11
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -22,12 +22,11 @@
-from sglang.jit_kernel.triton.gdn_fused_proj import (
-    fused_qkvzba_split_reshape_cat_contiguous,
-)
+from sglang.kernels.ops.attention.triton_gdn_fused_proj import (
+    fused_qkvzba_split_reshape_cat_contiguous,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32096 - Fix get_server_args import lint error

- Link: https://github.com/sgl-project/sglang/pull/32096
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `40ac197fb237`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +1/-0, 8 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -92,6 +92,7.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -92,6 +92,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -92,6 +92,7 @@
+    get_server_args,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32100 - Revert RuntimeContext config-namespace reads/roles (#31813–#31817)

- Link: https://github.com/sgl-project/sglang/pull/32100
- Status/date: merged / 2026-07-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `f5dcbe8f142f`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 187 files, +1432/-1441, 9351 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_mtp.py` modified +3/-7 (10 lines); hunks: -34,11 +34,7; -67,7 +63,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `python/sglang/srt/models/qwen3_5.py` modified +5/-4 (9 lines); hunks: -42,7 +42,9; -89,7 +91,6; symbols: _disable_shared_experts_fusion, _maybe_autodisable_shared_experts_fusion, touching `_disable_shared_experts_fusion, _maybe_autodisable_shared_experts_fusion`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +3/-7 (10 lines); hunks: -34,11 +34,7; -67,7 +63,7 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/models/qwen3_5.py` modified +5/-4 (9 lines); hunks: -42,7 +42,9; -89,7 +91,6; symbols: _disable_shared_experts_fusion, _maybe_autodisable_shared_experts_fusion
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -34,11 +34,7 @@
-from sglang.srt.runtime_context import (
-    get_model,
-    get_parallel,
-    get_spec,
-)
+from sglang.srt.runtime_context import get_parallel, get_server_args
diff -- python/sglang/srt/models/qwen3_5.py
@@ -42,7 +42,9 @@
-from sglang.srt.layers.dp_attention import is_dp_attention_enabled
+from sglang.srt.layers.dp_attention import (
+    is_dp_attention_enabled,
+)
@@ -89,7 +91,6 @@
-    get_exec,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +3/-7; `python/sglang/srt/models/qwen3_5.py` modified +5/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32148 - [Kernel] Classification cleanup: unify _jit_ naming, drop empty/model groups, add elementwise (RFC #29630)

- Link: https://github.com/sgl-project/sglang/pull/32148
- Status/date: merged / 2026-07-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `11b0e5c5add9`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 102 files, +171/-218, 1291 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -27,7 +27,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -27,7 +27,7 @@
-from sglang.kernels.ops.layernorm.elementwise import fused_sigmoid_mul
+from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32401 - [Model] Support standalone text-only Qwen3.5 checkpoints

- Link: https://github.com/sgl-project/sglang/pull/32401
- Status/date: merged / 2026-07-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_text.py`; associated commits `fc8b328f5cb5`
- Diff scope read: GitHub Pull Request files API returned 4 files, +222/-1, 259 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Model] Support standalone text-only Qwen3.5 checkpoints"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_5_text.py`; technical summary: Covers "[Model] Support standalone text-only Qwen3.5 checkpoints"; the main implementation surface is `python/sglang/srt/models/qwen3_5_text.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_text.py` added +208/-0 (208 lines); hunks: -0,0 +1,208; symbols: Qwen3_5ForCausalLM, __init__, start_layer, end_layer, touching `Qwen3_5ForCausalLM, __init__, start_layer`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_text.py` added +208/-0 (208 lines); hunks: -0,0 +1,208; symbols: Qwen3_5ForCausalLM, __init__, start_layer, end_layer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -0,0 +1,208 @@
+# Copyright 2025 Qwen Team
+# Copyright 2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_text.py` added +208/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/__init__.py`, `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/models/qwen3_5_text.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32022 - fix(qwen3.5): restrict MoE weights to local PP layers

- Link: https://github.com/sgl-project/sglang/pull/32022
- Status/date: merged / 2026-07-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `e4f7f7b3807b`
- Diff scope read: GitHub Pull Request files API returned 1 files, +3/-3, 13 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "fix(qwen3.5): restrict MoE weights to local PP layers"; model line: Qwen3.5; category: bug fix; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "fix(qwen3.5): restrict MoE weights to local PP layers"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -2288,9 +2288,9 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights, touching `load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -2288,9 +2288,9 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -2288,9 +2288,9 @@ def load_fused_expert_weights(
-                layer_id: layer.mlp.get_moe_weights()
-                for layer_id, layer in enumerate(self.model.layers)
-                if isinstance(layer.mlp, Qwen2MoeSparseMoeBlock)
+                layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
+                for layer_id in range(self.model.start_layer, self.model.end_layer)
+                if isinstance(self.model.layers[layer_id].mlp, Qwen2MoeSparseMoeBlock)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #31220 - Qwen3.5-MoE: support modelopt_fp4 checkpoints that quantize attention (+ load baked FP8 KV scales)

- Link: https://github.com/sgl-project/sglang/pull/31220
- Status/date: merged / 2026-07-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`; associated commits `c4af6cf26397`
- Diff scope read: GitHub Pull Request files API returned 2 files, +177/-14, 269 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Qwen3.5-MoE: support modelopt_fp4 checkpoints that quantize attention (+ load baked FP8 KV scales)"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`, `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "Qwen3.5-MoE: support modelopt_fp4 checkpoints that quantize attention (+ load baked FP8 KV scales)"; the main implementation surface is `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`, `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: TestModelOptFp4AttentionExclusion, test_moe_only_checkpoint_excludes_attention, test_uniform_w4a4_checkpoint_quantizes_attention, TestRadixAttentionKvScaleRegistration, touching `TestModelOptFp4AttentionExclusion, test_moe_only_checkpoint_excludes_attention, test_uniform_w4a4_checkpoint_quantizes_attention`; `python/sglang/srt/models/qwen3_5.py` modified +20/-14 (34 lines); hunks: -87,6 +87,7; -700,13 +701,8 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` added +157/-0 (157 lines); hunks: -0,0 +1,157; symbols: TestModelOptFp4AttentionExclusion, test_moe_only_checkpoint_excludes_attention, test_uniform_w4a4_checkpoint_quantizes_attention, TestRadixAttentionKvScaleRegistration
  - `python/sglang/srt/models/qwen3_5.py` modified +20/-14 (34 lines); hunks: -87,6 +87,7; -700,13 +701,8 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_modelopt_fp4.py
@@ -0,0 +1,157 @@
+"""Unit tests for modelopt_fp4 checkpoints that quantize Qwen3.5 attention.
+Covers three things:
+  1. ModelOptFp4Config.is_layer_excluded() decides per prefix whether attention is
+     quantized or kept in BF16.
+  2. RadixAttention registers k_scale/v_scale when built with a quant_config that
+     declares kv_cache_quant_algo; without them, baked KV scales have nowhere to
diff -- python/sglang/srt/models/qwen3_5.py
@@ -87,6 +87,7 @@
+    WeightsMapper,
@@ -700,13 +701,8 @@ def __init__(
-        linear_attn_quant_config = (
-            None
-            if quant_config and quant_config.get_name() == "modelopt_fp4"
-            else quant_config
```

- Reviewed files:
  - tests: `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` added +157/-0
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +20/-14
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33013 - config: read resolved config via namespace accessors

- Link: https://github.com/sgl-project/sglang/pull/33013
- Status/date: merged / 2026-07-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `55b6769b0ede`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 187 files, +1110/-923, 7373 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_mtp.py` modified +7/-3 (10 lines); hunks: -34,7 +34,11; -63,7 +67,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`; `python/sglang/srt/models/qwen3_5.py` modified +4/-4 (8 lines); hunks: -92,9 +92,9; -139,7 +139,7; symbols: _disable_shared_experts_fusion, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple, _maybe_autodisable_shared_experts_fusion, touching `_disable_shared_experts_fusion, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +7/-3 (10 lines); hunks: -34,7 +34,11; -63,7 +67,7 @@ def __init__(; symbols: __init__, forward
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-4 (8 lines); hunks: -92,9 +92,9; -139,7 +139,7; symbols: _disable_shared_experts_fusion, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple, _maybe_autodisable_shared_experts_fusion
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -34,7 +34,11 @@
-from sglang.srt.runtime_context import get_parallel, get_server_args
+from sglang.srt.runtime_context import (
+    get_model,
+    get_parallel,
+    get_spec,
+)
diff -- python/sglang/srt/models/qwen3_5.py
@@ -92,9 +92,9 @@
+    get_exec,
-    get_server_args,
@@ -139,7 +139,7 @@
-    return get_server_args().disable_shared_experts_fusion
+    return get_exec().moe.disable_shared_experts_fusion
@@ -181,7 +181,7 @@ def _enable_qwen35_fused_ar_quant() -> bool:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +7/-3; `python/sglang/srt/models/qwen3_5.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33772 - [CI] Temporarily disable prefill cuda graph for qwen3.5 nightly test

- Link: https://github.com/sgl-project/sglang/pull/33772
- Status/date: merged / 2026-08-06
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/8-gpu-models/test_qwen35.py`; associated commits `f9b954ddb189`
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-1, 9 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[CI] Temporarily disable prefill cuda graph for qwen3.5 nightly test"; model line: Qwen3.5; category: performance/backend optimization; main diff: `test/registered/8-gpu-models/test_qwen35.py`; technical summary: Covers "[CI] Temporarily disable prefill cuda graph for qwen3.5 nightly test"; the main implementation surface is `test/registered/8-gpu-models/test_qwen35.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/8-gpu-models/test_qwen35.py` modified +1/-1 (2 lines); hunks: -30,7 +30,7 @@ def test_qwen35(self):; symbols: test_qwen35, touching `test_qwen35`.
- Code diff details:
  - `test/registered/8-gpu-models/test_qwen35.py` modified +1/-1 (2 lines); hunks: -30,7 +30,7 @@ def test_qwen35(self):; symbols: test_qwen35
- Key code excerpts:

```diff
diff -- test/registered/8-gpu-models/test_qwen35.py
@@ -30,7 +30,7 @@ def test_qwen35(self):
-        dp_args = ["--dp=8", "--enable-dp-attention"]
+        dp_args = ["--dp=8", "--enable-dp-attention", "--disable-prefill-cuda-graph"]
```

- Reviewed files:
  - tests: `test/registered/8-gpu-models/test_qwen35.py` modified +1/-1
- Risk and verification: The diff ships test coverage in `test/registered/8-gpu-models/test_qwen35.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #33115 - [ModelOpt FP4] Support online MoE weight quantization

- Link: https://github.com/sgl-project/sglang/pull/33115
- Status/date: merged / 2026-08-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `4ad990ba7d75`
- Generated inventory (not a manual audit): GitHub files API, 14 files, +472/-106, 1064 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +9/-4 (13 lines); hunks: -61,10 +61,15 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -61,10 +61,15 @@ def __init__(
-        # The MTP model is unquantized in the nvfp4 checkpoint.
-        if quant_config and quant_config.get_name() in (
-            "modelopt_fp4",
-            "modelopt_mixed",
+        # Serialized Qwen3.5 ModelOpt checkpoints keep embedded MTP weights in
+        # BF16. Disable quantization for those checkpoints; non-serialized
```

### PR #32945 - Qwen3.5 NVFP4 V2

- Link: https://github.com/sgl-project/sglang/pull/32945
- Status/date: merged / 2026-08-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `115cd7bde1b5`
- Diff scope read: GitHub Pull Request files API returned 2 files, +4/-4, 31 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Qwen3.5 NVFP4 V2"; model line: Qwen3.5; category: performance/backend optimization; main diff: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; technical summary: Covers "Qwen3.5 NVFP4 V2"; the main implementation surface is `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2 (4 lines); hunks: -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse M...; -156,7 +156,7 @@ This section provides deployment configurations optimized fo...; `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +2/-2 (4 lines); hunks: -318,10 +318,10 @@ export const Qwen35Deployment = () => {.
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2 (4 lines); hunks: -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse M...; -156,7 +156,7 @@ This section provides deployment configurations optimized fo...
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +2/-2 (4 lines); hunks: -318,10 +318,10 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse Mixture-of-Experts
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>NVIDIA NVFP4: [nvidia/Qwen3.5-397B-A17B-NVFP4](https://huggingface.co/nvidia/Qwen3.5-397B-A17B-N
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>NVIDIA NVFP4: [nvidia/Qwen3.5-397B-A17B-NVFP4-V2](https://huggingface.co/nvidia/Qwen3.5-397B-A17
@@ -156,7 +156,7 @@ This section provides deployment configurations optimized for different hardware
-    - **FP4**: The FP4 quantized model requires ~250GB for weights, cutting memory by almost 4x. NVFP4 ([nvidia/Qwen3.5-397B-A17B-NVFP4](https://huggingface.co/nvidia/Qwen3.5-397B
+    - **FP4**: The FP4 quantized model requires ~250GB for weights, cutting memory by almost 4x. NVFP4 ([nvidia/Qwen3.5-397B-A17B-NVFP4-V2](https://huggingface.co/nvidia/Qwen3.5-3
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -318,10 +318,10 @@ export const Qwen35Deployment = () => {
-      // AMD MI355X uses the MXFP4 checkpoint; Blackwell uses NVFP4.
+      // AMD MI355X uses the MXFP4 checkpoint; Blackwell uses NVFP4-V2.
-        : 'nvidia/Qwen3.5-397B-A17B-NVFP4';
+        : 'nvidia/Qwen3.5-397B-A17B-NVFP4-V2';
```

- Reviewed files:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2; `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +2/-2
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #33889 - moe: the shared-experts-fusion decision is a per-runner value the loader installs

- Link: https://github.com/sgl-project/sglang/pull/33889
- Status/date: merged / 2026-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py`; associated commits `b61a06921ef0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 40 files, +1492/-416, 2564 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_mtp.py` modified +42/-25 (67 lines); hunks: -44,8 +44,49; -61,31 +102,7 @@ def __init__(; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, shared_experts_fusion_disable_reason, __init__, touching `_mtp_quant_config, Qwen3_5ForCausalLMMTP, shared_experts_fusion_disable_reason`; `python/sglang/srt/models/qwen3_5.py` modified +41/-25 (66 lines); hunks: -57,6 +57,9; -137,9 +140,10; symbols: _disable_shared_experts_fusion, get_hidden_dim, _maybe_autodisable_shared_experts_fusion, __init__, touching `_disable_shared_experts_fusion, get_hidden_dim, _maybe_autodisable_shared_experts_fusion`; `python/sglang/srt/models/qwen3_5_text.py` modified +7/-0 (7 lines); hunks: -43,6 +43,13 @@ class Qwen3_5ForCausalLM(nn.Module):; symbols: Qwen3_5ForCausalLM, shared_experts_fusion_disable_reason, __init__, touching `Qwen3_5ForCausalLM, shared_experts_fusion_disable_reason, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +42/-25 (67 lines); hunks: -44,8 +44,49; -61,31 +102,7 @@ def __init__(; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, shared_experts_fusion_disable_reason, __init__
  - `python/sglang/srt/models/qwen3_5.py` modified +41/-25 (66 lines); hunks: -57,6 +57,9; -137,9 +140,10; symbols: _disable_shared_experts_fusion, get_hidden_dim, _maybe_autodisable_shared_experts_fusion, __init__
  - `python/sglang/srt/models/qwen3_5_text.py` modified +7/-0 (7 lines); hunks: -43,6 +43,13 @@ class Qwen3_5ForCausalLM(nn.Module):; symbols: Qwen3_5ForCausalLM, shared_experts_fusion_disable_reason, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -44,8 +44,49 @@
+def _mtp_quant_config(quant_config):
+    """The quantization the MTP module itself is built with.
+    The MTP module often ships unquantized even though the target checkpoint is
+    quantized; the loader's fusion gate has to see the same normalization the
+    constructor applies, or it would answer for the target's quantization.
+    """
diff -- python/sglang/srt/models/qwen3_5.py
@@ -57,6 +57,9 @@
+from sglang.srt.layers.moe.utils import (
+    is_shared_experts_fusion_disabled,
+)
@@ -137,9 +140,10 @@
-    # Resolved lazily: the global server args is not set at module import time
-    # (e.g. when this module is imported by unit tests).
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -43,6 +43,13 @@ class Qwen3_5ForCausalLM(nn.Module):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +42/-25; `python/sglang/srt/models/qwen3_5.py` modified +41/-25; `python/sglang/srt/models/qwen3_5_text.py` modified +7/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_text.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32858 - Fix DCP KV head mapping for GQA models

- Link: https://github.com/sgl-project/sglang/pull/32858
- Status/date: merged / 2026-08-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `a59bb931c61b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 17 files, +172/-63, 548 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +13/-4 (17 lines); hunks: -844,15 +844,20 @@ def __init__(; -882,6 +887,8 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +13/-4 (17 lines); hunks: -844,15 +844,20 @@ def __init__(; -882,6 +887,8 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -844,15 +844,20 @@ def __init__(
+        # A Qwen3.5 draft is rewritten to the MTP arch (model_config._config_draft_model),
+        # so is_nextn marks it. Drafts are TP-sharded and do not replicate KV under DCP.
+        dcp_size = 1 if is_nextn else get_parallel().attn_dcp_size
+        self.kv_tp_size = self.attn_tp_size // dcp_size
+        self.kv_tp_rank = self.attn_tp_rank // dcp_size
-        if self.total_num_kv_heads >= self.attn_tp_size:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +13/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #22867 - [feat] Add language_model_only parameter support for Qwen35

- Link: https://github.com/sgl-project/sglang/pull/22867
- Status/date: merged / 2026-08-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `bfeb9a8af29c`
- Diff scope read: GitHub Pull Request files API returned 4 files, +118/-47, 266 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[feat] Add language_model_only parameter support for Qwen35"; model line: Qwen3.5; category: model support/runtime entry; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[feat] Add language_model_only parameter support for Qwen35"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +13/-4 (17 lines); hunks: -1786,9 +1786,13 @@ def __init__(; -1944,9 +1948,14 @@ def __init__(; symbols: __init__, get_hidden_dim, touching `__init__, get_hidden_dim`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +13/-4 (17 lines); hunks: -1786,9 +1786,13 @@ def __init__(; -1944,9 +1948,14 @@ def __init__(; symbols: __init__, get_hidden_dim
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1786,9 +1786,13 @@ def __init__(
-        self.is_mrope_enabled = "mrope_section" in rope_config
+        self.is_mrope_enabled = (
+            not self.language_model_only and "mrope_section" in rope_config
+        )
-        self.deepstack_visual_indexes = self.visual.deepstack_visual_indexes
+        self.deepstack_visual_indexes = (
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +13/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_vl.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34357 - Update Qwen3.5 B200 NVFP4 MTP config

- Link: https://github.com/sgl-project/sglang/pull/34357
- Status/date: merged / 2026-08-11
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `857910bd35e2`
- Diff scope read: GitHub Pull Request files API returned 2 files, +8/-3, 39 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Update Qwen3.5 B200 NVFP4 MTP config"; model line: Qwen3.5; category: performance/backend optimization; main diff: `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "Update Qwen3.5 B200 NVFP4 MTP config"; the main implementation surface is `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +6/-1 (7 lines); hunks: -20,7 +20,7 @@ export const Qwen35Deployment = () => {; -315,6 +315,11 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2 (4 lines); hunks: -157,7 +157,7 @@ This section provides deployment configurations optimized fo...; -191,7 +191,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +6/-1 (7 lines); hunks: -20,7 +20,7 @@ export const Qwen35Deployment = () => {; -315,6 +315,11 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2 (4 lines); hunks: -157,7 +157,7 @@ This section provides deployment configurations optimized fo...; -191,7 +191,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -20,7 +20,7 @@ export const Qwen35Deployment = () => {
-  // FP4 (397B only): NVFP4 on Blackwell B200/B300 tp=4; AMD MXFP4 on MI355X tp=2
+  // FP4 (397B only): NVFP4 on Blackwell B200 tp=4 (tp=2 ep=2 w/ MTP) / B300 tp=4; AMD MXFP4 on MI355X tp=2
@@ -315,6 +315,11 @@ export const Qwen35Deployment = () => {
+    // 397B B200 NVFP4 with MTP: tp=2 with expert parallelism 2 (TEP2) beats
+    // tp=4 across the concurrency sweep.
+    if (model === '397b' && hardware === 'b200' && quantization === 'fp4' && speculative === 'enabled') {
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -157,7 +157,7 @@ This section provides deployment configurations optimized for different hardware
-        - **B200 (183GB)** runs with tp=4. (NVFP4)
+        - **B200 (183GB)** runs with tp=4 (tp=2 with expert parallelism 2 when MTP is enabled). (NVFP4)
@@ -191,7 +191,7 @@ This section provides deployment configurations optimized for different hardware
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>4</td>
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.02)"}}>4 / 2 + EP2 (MTP)</td>
```

- Reviewed files:
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +6/-1; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-2
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34447 - [Fix][Qwen]: fused shared-expert detection PP-safe protection

- Link: https://github.com/sgl-project/sglang/pull/34447
- Status/date: merged / 2026-08-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; associated commits `93e9db5eb89d`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +75/-6, 90 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` added +69/-0 (69 lines); hunks: -0,0 +1,69; symbols: TestQwen3_5PipelineParallel, _get_num_fused_shared_experts, test_get_num_fused_shared_experts_returns_zero_without_layers, test_get_num_fused_shared_experts_uses_local_pp_layers, touching `TestQwen3_5PipelineParallel, _get_num_fused_shared_experts, test_get_num_fused_shared_experts_returns_zero_without_layers`; `python/sglang/srt/models/qwen3_5.py` modified +6/-6 (12 lines); hunks: -1961,13 +1961,13 @@ def should_apply_lora(self, module_name: str) -> bool:; symbols: should_apply_lora, _get_num_fused_shared_experts, get_embed_and_head, touching `should_apply_lora, _get_num_fused_shared_experts, get_embed_and_head`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` added +69/-0 (69 lines); hunks: -0,0 +1,69; symbols: TestQwen3_5PipelineParallel, _get_num_fused_shared_experts, test_get_num_fused_shared_experts_returns_zero_without_layers, test_get_num_fused_shared_experts_uses_local_pp_layers
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-6 (12 lines); hunks: -1961,13 +1961,13 @@ def should_apply_lora(self, module_name: str) -> bool:; symbols: should_apply_lora, _get_num_fused_shared_experts, get_embed_and_head
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_pipeline_parallel.py
@@ -0,0 +1,69 @@
+import unittest
+from types import SimpleNamespace
+from sglang.srt.layers.utils import PPMissingLayer
+from sglang.srt.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
+from sglang.test.ci.ci_register import register_cpu_ci
+from sglang.test.test_utils import CustomTestCase
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1961,13 +1961,13 @@ def should_apply_lora(self, module_name: str) -> bool:
-        if not (
-            hasattr(self.model, "layers")
-            and len(self.model.layers) > 0
-            and hasattr(self.model.layers[0].mlp, "num_fused_shared_experts")
-        ):
+        if not hasattr(self.model, "layers"):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` added +69/-0
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +6/-6
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #34421 - [AMD][Perf] Fuse GatedDeltaNet QKVZBA split/reshape/cat into a single Triton kernel for Qwen3.5-architecture MoE on HIP

- Link: https://github.com/sgl-project/sglang/pull/34421
- Status/date: merged / 2026-08-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `b7f87a2513c2`
- Diff scope read: GitHub Pull Request files API returned 2 files, +27/-2, 64 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD][Perf] Fuse GatedDeltaNet QKVZBA split/reshape/cat into a single Triton kernel for Qwen3.5-architecture MoE on HIP"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[AMD][Perf] Fuse GatedDeltaNet QKVZBA split/reshape/cat into a single Triton kernel for Qwen3.5-architecture MoE on HIP"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +11/-1 (12 lines); hunks: -136,6 +136,13; -636,7 +643,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +11/-1 (12 lines); hunks: -136,6 +136,13; -636,7 +643,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -136,6 +136,13 @@
+# Head-group ratios (num_v_heads // num_k_heads) served by the fused
+# split/reshape/cat Triton kernel. On AMD/aiter the ratio-8 layout is also
+# covered by the fused kernel, which removes the two `.contiguous()` copies
+# plus the `torch.cat` of the unfused fallback. Other backends keep the
+# original tuple so their control flow is unchanged.
+_GDN_FUSED_QKVZBA_RATIOS = (1, 2, 4, 8) if _use_aiter else (1, 2, 4)
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +11/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/kernels/ops/attention/triton_gdn_fused_proj.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34560 - [Fix] Fix Qwen3.5 MTP startup with HiCache

- Link: https://github.com/sgl-project/sglang/pull/34560
- Status/date: merged / 2026-08-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/hicache/test_qwen35_hicache.py`; associated commits `41cd5a718942`
- Diff scope read: GitHub Pull Request files API returned 5 files, +56/-3, 108 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Fix] Fix Qwen3.5 MTP startup with HiCache"; model line: Qwen3.5; category: bug fix; main diff: `test/registered/hicache/test_qwen35_hicache.py`, `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py`; technical summary: Covers "[Fix] Fix Qwen3.5 MTP startup with HiCache"; the main implementation surface is `test/registered/hicache/test_qwen35_hicache.py`, `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `test/registered/hicache/test_qwen35_hicache.py` modified +8/-0 (8 lines); hunks: -57,6 +57,14 @@ def setUpClass(cls):; symbols: setUpClass, touching `setUpClass`; `python/sglang/srt/configs/model_config.py` modified +1/-0 (1 lines); hunks: -707,6 +707,7 @@ def _config_draft_model(self):; symbols: _config_draft_model, touching `_config_draft_model`; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +7/-1 (8 lines); hunks: -930,9 +930,15 @@ def build_full_draft_pools(; symbols: build_full_draft_pools, touching `build_full_draft_pools`.
- Code diff details:
  - `test/registered/hicache/test_qwen35_hicache.py` modified +8/-0 (8 lines); hunks: -57,6 +57,14 @@ def setUpClass(cls):; symbols: setUpClass
  - `python/sglang/srt/configs/model_config.py` modified +1/-0 (1 lines); hunks: -707,6 +707,7 @@ def _config_draft_model(self):; symbols: _config_draft_model
  - `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +7/-1 (8 lines); hunks: -930,9 +930,15 @@ def build_full_draft_pools(; symbols: build_full_draft_pools
- Key code excerpts:

```diff
diff -- test/registered/hicache/test_qwen35_hicache.py
@@ -57,6 +57,14 @@ def setUpClass(cls):
+                "--speculative-algorithm",
+                "NEXTN",
+                "--speculative-num-steps",
+                "3",
+                "--speculative-eagle-topk",
+                "1",
diff -- python/sglang/srt/configs/model_config.py
@@ -707,6 +707,7 @@ def _config_draft_model(self):
+            self.hf_text_config.num_nextn_predict_layers = 1
diff -- python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py
@@ -930,9 +930,15 @@ def build_full_draft_pools(
-    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
+    from sglang.srt.mem_cache.memory_pool import (
+        DSATokenToKVPool,
+        HybridLinearKVPool,
+    )
```

- Reviewed files:
  - tests: `test/registered/hicache/test_qwen35_hicache.py` modified +8/-0
  - runtime: `python/sglang/srt/configs/model_config.py` modified +1/-0; `python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py` modified +7/-1
- Risk and verification: The diff ships test coverage in `test/registered/hicache/test_qwen35_hicache.py`, `test/registered/unit/configs/test_model_config.py`, `test/registered/unit/mem_cache/test_hybrid_pool_assembler.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #34771 - [Spec] Wire DFLASH aux-hidden capture into the Qwen3.5 text-only wrapper

- Link: https://github.com/sgl-project/sglang/pull/34771
- Status/date: merged / 2026-08-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_text.py`; associated commits `a5ba081fbb8f`
- Diff scope read: GitHub Pull Request files API returned 1 files, +10/-0, 17 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[Spec] Wire DFLASH aux-hidden capture into the Qwen3.5 text-only wrapper"; model line: Qwen3.5; category: performance/backend optimization; main diff: `python/sglang/srt/models/qwen3_5_text.py`; technical summary: Covers "[Spec] Wire DFLASH aux-hidden capture into the Qwen3.5 text-only wrapper"; the main implementation surface is `python/sglang/srt/models/qwen3_5_text.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5_text.py` modified +10/-0 (10 lines); hunks: -118,6 +118,16 @@ def set_embed_and_head(self, embed, head):; symbols: set_embed_and_head, set_dflash_layers_to_capture, forward, touching `set_embed_and_head, set_dflash_layers_to_capture, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_text.py` modified +10/-0 (10 lines); hunks: -118,6 +118,16 @@ def set_embed_and_head(self, embed, head):; symbols: set_embed_and_head, set_dflash_layers_to_capture, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -118,6 +118,16 @@ def set_embed_and_head(self, embed, head):
+    def set_dflash_layers_to_capture(self, layers_to_capture: list[int]):
+        if not self.pp_group.is_last_rank:
+            return
+        if layers_to_capture is None:
+            raise ValueError(
+                "DFLASH requires explicit layer ids for aux hidden capture."
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5_text.py` modified +10/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_text.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34474 - [AMD] Qwen3.5: guard attn layers against empty DP-attention batch

- Link: https://github.com/sgl-project/sglang/pull/34474
- Status/date: merged / 2026-08-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `24ab8f9ed9f7`
- Diff scope read: GitHub Pull Request files API returned 1 files, +6/-3, 30 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] Qwen3.5: guard attn layers against empty DP-attention batch"; model line: Qwen3.5; category: model implementation change; main diff: `python/sglang/srt/models/qwen3_5.py`; technical summary: Covers "[AMD] Qwen3.5: guard attn layers against empty DP-attention batch"; the main implementation surface is `python/sglang/srt/models/qwen3_5.py`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `python/sglang/srt/models/qwen3_5.py` modified +6/-3 (9 lines); hunks: -683,7 +683,10 @@ def forward(; -790,7 +793,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-3 (9 lines); hunks: -683,7 +683,10 @@ def forward(; -790,7 +793,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -683,7 +683,10 @@ def forward(
-        core_attn_out = core_attn_out.reshape(*core_attn_out.shape[:-2], -1)
+        core_attn_out = core_attn_out.reshape(
+            *core_attn_out.shape[:-2],
+            core_attn_out.shape[-2] * core_attn_out.shape[-1],
+        )
@@ -790,7 +793,7 @@ def forward(
```

- Reviewed files:
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +6/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35194 - Update Qwen3.5 H200 FP8 for AgentX HiCache MTP

- Link: https://github.com/sgl-project/sglang/pull/35194
- Status/date: merged / 2026-08-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; associated commits `91144797c517`
- Diff scope read: GitHub Pull Request files API returned 1 files, +39/-0, 46 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "Update Qwen3.5 H200 FP8 for AgentX HiCache MTP"; model line: Qwen3.5; category: performance/backend optimization; main diff: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; technical summary: Covers "Update Qwen3.5 H200 FP8 for AgentX HiCache MTP"; the main implementation surface is `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +39/-0 (39 lines); hunks: -989,6 +989,45 @@ Max ITL (ms): 1220.68.
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +39/-0 (39 lines); hunks: -989,6 +989,45 @@ Max ITL (ms): 1220.68
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -989,6 +989,45 @@ Max ITL (ms):                            1220.68
+#### 5.2.3 Agentic Long-Context with HiCache DRAM Offload (H200 FP8, MTP)
+For agentic workloads, here is how to enable HiCache and MTP.
+Container image (pinned for reproducibility):
+`lmsysorg/sglang:nightly-dev-cu13-20260815-a5ba081f`.
+Server Launch Command:
+'''bash Command
```

- Reviewed files:
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +39/-0
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #35445 - [AMD] cookbook: serve Qwen3.5 MXFP4 on MI355X with an fp8_e4m3 KV cache

- Link: https://github.com/sgl-project/sglang/pull/35445
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `574274660f78`
- Diff scope read: GitHub Pull Request files API returned 1 files, +1/-0, 8 readable patch lines; this card prioritizes model-related and high-change files.
- Motivation: Title: "[AMD] cookbook: serve Qwen3.5 MXFP4 on MI355X with an fp8_e4m3 KV cache"; model line: Qwen3.5; category: performance/backend optimization; main diff: `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; technical summary: Covers "[AMD] cookbook: serve Qwen3.5 MXFP4 on MI355X with an fp8_e4m3 KV cache"; the main implementation surface is `docs/src/snippets/autoregressive/qwen35-deployment.jsx`. File-level evidence, code excerpts, and validation risks are preserved below.
- Key implementation: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +1/-0 (1 lines); hunks: -480,6 +480,7 @@ export const Qwen35Deployment = () => {.
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +1/-0 (1 lines); hunks: -480,6 +480,7 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -480,6 +480,7 @@ export const Qwen35Deployment = () => {
+        cmd += ' \\\n  --kv-cache-dtype fp8_e4m3';
```

- Reviewed files:
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +1/-0
- Risk and verification: This is mostly docs/examples in `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34859 - Qwen3.8-27B Model Support

- Link: https://github.com/sgl-project/sglang/pull/34859
- Status/date: merged / 2026-08-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `8a1e6e4e4610`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 18 files, +836/-55, 1179 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +35/-3 (38 lines); hunks: -15,6 +15,7; -139,9 +140,13; symbols: _disable_shared_experts_fusion, _maybe_enable_silu_fp4_quant_fusion, __init__, touching `_disable_shared_experts_fusion, _maybe_enable_silu_fp4_quant_fusion, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +35/-3 (38 lines); hunks: -15,6 +15,7; -139,9 +140,13; symbols: _disable_shared_experts_fusion, _maybe_enable_silu_fp4_quant_fusion, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -15,6 +15,7 @@
+import os
@@ -139,9 +140,13 @@
-# plus the `torch.cat` of the unfused fallback. Other backends keep the
-# original tuple so their control flow is unchanged.
-_GDN_FUSED_QKVZBA_RATIOS = (1, 2, 4, 8) if _use_aiter else (1, 2, 4)
+# plus the `torch.cat` of the unfused fallback. On CUDA the ratio-3 dense 27B
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +35/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35455 - [Quant] Load compressed-tensors kv_cache_scheme scales

- Link: https://github.com/sgl-project/sglang/pull/35455
- Status/date: merged / 2026-08-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `710267dc4c81`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +157/-3, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-0 (3 lines); `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-1 (3 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-0 (3 lines)
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-1 (3 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-0; `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33354 - [XPU] Use a fused GDN kernel from sgl-kernel for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/33354
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py`; associated commits `5b5b29d4e2a6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +307/-3, 409 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +45/-0 (45 lines); hunks: -136,6 +136,7; -659,6 +660,40 @@ def _forward_input_proj_fused_quant_amd(self, hidden_states):; symbols: _forward_input_proj_fused_quant_amd, _forward_xpu, forward, touching `_forward_input_proj_fused_quant_amd, _forward_xpu, forward`; `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` modified +23/-3 (26 lines); hunks: -1,6 +1,8; -18,9 +20,9; symbols: TestQwen3_5_9BXPU, Qwen3_5_9BXPUBase, TestQwen3_5_9BXPUDefault, TestQwen3_5_9BXPUFusedGDN, touching `TestQwen3_5_9BXPU, Qwen3_5_9BXPUBase, TestQwen3_5_9BXPUDefault`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +45/-0 (45 lines); hunks: -136,6 +136,7; -659,6 +660,40 @@ def _forward_input_proj_fused_quant_amd(self, hidden_states):; symbols: _forward_input_proj_fused_quant_amd, _forward_xpu, forward
  - `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` modified +23/-3 (26 lines); hunks: -1,6 +1,8; -18,9 +20,9; symbols: TestQwen3_5_9BXPU, Qwen3_5_9BXPUBase, TestQwen3_5_9BXPUDefault, TestQwen3_5_9BXPUFusedGDN
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -136,6 +136,7 @@
+_is_xpu = is_xpu()
@@ -659,6 +660,40 @@ def _forward_input_proj_fused_quant_amd(self, hidden_states):
+    def _forward_xpu(
+        self,
+        backend: object,
+        projected_states_qkvz: torch.Tensor,
diff -- test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py
@@ -1,6 +1,8 @@
-Scored by ``simple_eval_gsm8k.GSM8KEval``.
+Scored by ``simple_eval_gsm8k.GSM8KEval``. Covers both the opt-in fused GDN
+SYCL kernel path (``--linear-attn-backend intel_xpu``) and the default Triton
+GDN path (``triton``, unchanged from other platforms).
@@ -18,9 +20,9 @@
-class TestQwen3_5_9BXPU(SimpleEvalGSM8KXPUMixin, CustomTestCase):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +45/-0
  - tests: `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` modified +23/-3
- Risk and verification: The diff ships test coverage in `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py`, `test/registered/xpu/test_intel_xpu_linear_attn_dispatch.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35719 - [AMD] Fix Qwen3.5 MTP dropping fused shared-expert weights

- Link: https://github.com/sgl-project/sglang/pull/35719
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `0d5b5ae6202c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +24/-2, 55 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_mtp.py` modified +24/-2 (26 lines); hunks: -39,10 +39,13; -244,12 +247,20 @@ def load_weights(; symbols: _mtp_quant_config, load_weights, load_fused_expert_weights, touching `_mtp_quant_config, load_weights, load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +24/-2 (26 lines); hunks: -39,10 +39,13; -244,12 +247,20 @@ def load_weights(; symbols: _mtp_quant_config, load_weights, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -39,10 +39,13 @@
-from sglang.srt.utils import add_prefix, is_npu
+from sglang.srt.utils import add_prefix, get_bool_env_var, is_hip, is_npu
+_is_hip = is_hip()
+_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
@@ -244,12 +247,20 @@ def load_weights(
+        # A fused shared expert lives in routed slot `num_experts`.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +24/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35669 - [CPU] Add check for fused_input_proj in TP=4

- Link: https://github.com/sgl-project/sglang/pull/35669
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `167c339c8e8f`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +4/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-0 (4 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-0 (4 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35506 - [CPU] Add graph register for fused_sigmoid_mul_cpu, fused_qk_gemma_rmsnorm

- Link: https://github.com/sgl-project/sglang/pull/35506
- Status/date: merged / 2026-08-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `fd73d4b01906`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +43/-15, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +8/-1 (9 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +8/-1 (9 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +8/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #36245 - [AMD] cookbook: add HiCache host-DRAM KV tier for Qwen3.5 MXFP4 on MI355X

- Link: https://github.com/sgl-project/sglang/pull/36245
- Status/date: merged / 2026-08-25
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `9eee990ce15d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +26/-3, 64 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +24/-2 (26 lines); hunks: -110,6 +110,17 @@ export const Qwen35Deployment = () => {; -296,7 +307,7 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-1 (3 lines); hunks: -128,6 +128,7 @@ This section provides deployment configurations optimized fo...; -225,7 +226,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +24/-2 (26 lines); hunks: -110,6 +110,17 @@ export const Qwen35Deployment = () => {; -296,7 +307,7 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-1 (3 lines); hunks: -128,6 +128,7 @@ This section provides deployment configurations optimized fo...; -225,7 +226,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -110,6 +110,17 @@ export const Qwen35Deployment = () => {
+    kvOffload: {
+      name: 'kvOffload',
+      title: 'KV Cache Offloading',
+      // HiCache adds a host-DRAM tier below the device KV cache. Only wired up
+      // for the MI355X MXFP4 recipe, which is the arm it is tuned on.
+      condition: (values) => values.hardware === 'mi355x' && values.quantization === 'fp4',
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -128,6 +128,7 @@ This section provides deployment configurations optimized for different hardware
+- **KV cache offloading (MXFP4 on MI355X):** Selecting **Host DRAM (HiCache)** adds a host-memory tier below the device KV cache, which lets long-context agentic workloads keep mo
@@ -225,7 +226,7 @@ This section provides deployment configurations optimized for different hardware
-**FP8 KV Cache**: `--kv-cache-dtype fp8_e4m3` quantizes the KV cache to FP8 at runtime. Since these FP8 model checkpoints do not include pre-calibrated KV cache scaling factors, S
+**FP8 KV Cache**: `--kv-cache-dtype fp8_e4m3` quantizes the KV cache to FP8 at runtime. Since these FP8 model checkpoints do not include pre-calibrated KV cache scaling factors, S
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +24/-2; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +2/-1
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #35341 - [AMD][Fix] Qwen3.5: make empty-batch guard tuple-aware on fused AR+quant path

- Link: https://github.com/sgl-project/sglang/pull/35341
- Status/date: merged / 2026-08-28
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `0c7d017dbbaa`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +6/-2, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +6/-2 (8 lines); hunks: -891,7 +891,9 @@ def forward(; -1295,7 +1297,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-2 (8 lines); hunks: -891,7 +891,9 @@ def forward(; -1295,7 +1297,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -891,7 +891,9 @@ def forward(
-        if not forward_batch.forward_mode.is_idle() and hidden_states.shape[0] > 0:
+        # fused AR+quant hands down a (fp8, scale) / (bf16, fp8, scale) tuple
+        hs = hidden_states[0] if isinstance(hidden_states, tuple) else hidden_states
+        if not forward_batch.forward_mode.is_idle() and hs.shape[0] > 0:
@@ -1295,7 +1297,9 @@ def forward(
-        if not forward_batch.forward_mode.is_idle() and hidden_states.shape[0] > 0:
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +6/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #35758 - qwen 3.8 rebase

- Link: https://github.com/sgl-project/sglang/pull/35758
- Status/date: merged / 2026-08-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py`; associated commits `5f216fc33f31`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 97 files, +14480/-370, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +238/-13 (251 lines); `python/sglang/srt/models/qwen3_5_text.py` modified +48/-16 (64 lines); `python/sglang/srt/models/qwen3_5_mtp.py` modified +17/-5 (22 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +238/-13 (251 lines)
  - `python/sglang/srt/models/qwen3_5_text.py` modified +48/-16 (64 lines)
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +17/-5 (22 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +238/-13; `python/sglang/srt/models/qwen3_5_text.py` modified +48/-16; `python/sglang/srt/models/qwen3_5_mtp.py` modified +17/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_text.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #34446 - [rotary] Fix the fused Qwen3.5 RoPE kernel discarding mrope height and width

- Link: https://github.com/sgl-project/sglang/pull/34446
- Status/date: merged / 2026-08-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `e635577431cb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +373/-37, 518 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -1151,6 +1151,7 @@ def forward_prepare_cuda_fused(self, positions, hidden_sta...; symbols: forward_prepare_cuda_fused, touching `forward_prepare_cuda_fused`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines); hunks: -1151,6 +1151,7 @@ def forward_prepare_cuda_fused(self, positions, hidden_sta...; symbols: forward_prepare_cuda_fused
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1151,6 +1151,7 @@ def forward_prepare_cuda_fused(self, positions, hidden_states):
+            mrope_axis_map=(self.rotary_emb.axis_map if positions.dim() == 2 else None),
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-0
- Risk and verification: The diff ships test coverage in `test/registered/kernels/ops/attention/test_fused_qk_rmsnorm_rope_gate.py`, `test/registered/rotary/test_mrope_axis_map.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35805 - [CPU] Fix weight missing issue in fused_input_proj_cpu for GPTQ INT4 for Qwen 3.5

- Link: https://github.com/sgl-project/sglang/pull/35805
- Status/date: merged / 2026-08-31
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `a9d5ca723a30`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +4/-2, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-2 (6 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-2 (6 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #23474 - [Bugfix] Try to fix --cpu-offload-gb on hybrid linear-attn models

- Link: https://github.com/sgl-project/sglang/pull/23474
- Status/date: closed / 2026-08-31
- Trace source: preserved from an explicit existing history/skill citation
- Generated inventory (not a manual audit): GitHub files API, 2 files, +284/-8, 330 patch lines available.

- `test/registered/unit/utils/test_offloader_tied_params.py` added +199/-0 (199 lines); hunks: -0,0 +1,199; symbols: _TiedChild, __init__, forward, _TiedParent
- `python/sglang/srt/utils/offloader.py` modified +85/-8 (93 lines); hunks: -1,7 +1,7; -106,16 +106,52 @@ def maybe_offload_to_cpu(self, module: torch.nn.Module) ->...; symbols: maybe_offload_to_cpu, forward

```diff
diff -- test/registered/unit/utils/test_offloader_tied_params.py
@@ -0,0 +1,199 @@
+"""Tests for OffloaderV1 with tied parameters and view aliases (see issue #23150).
+Two failure modes caused the Qwen3-Next / Qwen3.5 CPU-offload regression:
+1. **Tied parameters**: a single nn.Parameter is registered under both a parent
+   and a child module (Qwen3GatedDeltaNet + RadixLinearAttention share
+   ``A_log`` / ``dt_bias``). state_dict() then lists the same tensor under
+   multiple keys, and functional_call(..., tie_weights=True) rejects it when
diff -- python/sglang/srt/utils/offloader.py
@@ -1,7 +1,7 @@
-from typing import Callable, Generator, List, Optional
+from typing import Callable, Dict, Generator, List, Optional
@@ -106,16 +106,52 @@ def maybe_offload_to_cpu(self, module: torch.nn.Module) -> torch.nn.Module:
+        # Record tensor views that alias each parameter's *original* storage
+        # BEFORE we rebind .data to pinned CPU memory. Some hybrid linear-attn
+        # models (e.g. Qwen3-Next) cache such views, which would otherwise point
```

### PR #37360 - docs(cookbook): enable FlashInfer GDN for Qwen3.5 B200

- Link: https://github.com/sgl-project/sglang/pull/37360
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `3315356cc043`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +9/-0, 16 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +9/-0 (9 lines); hunks: -438,6 +438,15 @@ export const Qwen35Deployment = () => {.
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +9/-0 (9 lines); hunks: -438,6 +438,15 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -438,6 +438,15 @@ export const Qwen35Deployment = () => {
+    // B200 NVFP4 with MTP runs TP2/EP2 (set above). Keep Triton as the base
+    // linear-attention backend while routing GDN decode and prefill through
+    // FlashInfer.
+    if (model === '397b' && hardware === 'b200' && quantization === 'fp4' && speculative === 'enabled') {
+      cmd += ` \\\n  --linear-attn-backend triton`;
+      cmd += ` \\\n  --linear-attn-decode-backend flashinfer`;
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +9/-0
- Risk and verification: This is mostly docs/examples in `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #35120 - [FlashInfer v0.6.18] add FlashInfer CuTe DSL NVFP4 W4A16 mode

- Link: https://github.com/sgl-project/sglang/pull/35120
- Status/date: merged / 2026-09-01
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `9a85473a8959`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +287/-68, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #37471 - [Bugfix] Load Qwen3.5 MTP embedding under PP

- Link: https://github.com/sgl-project/sglang/pull/37471
- Status/date: merged / 2026-09-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; associated commits `982aa8acfcfd`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +52/-0, 82 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +35/-0 (35 lines); hunks: -1,15 +1,30; -64,6 +79,26 @@ def test_get_num_fused_shared_experts_returns_zero_without_lo...; symbols: TestQwen3_5PipelineParallel, _make_mtp_weight_loader_stub, _get_num_fused_shared_experts, test_get_num_fused_shared_experts_returns_zero_without_local_fusion, touching `TestQwen3_5PipelineParallel, _make_mtp_weight_loader_stub, _get_num_fused_shared_experts`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +17/-0 (17 lines); hunks: -323,6 +323,23 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights, touching `load_fused_expert_weights`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +35/-0 (35 lines); hunks: -1,15 +1,30; -64,6 +79,26 @@ def test_get_num_fused_shared_experts_returns_zero_without_lo...; symbols: TestQwen3_5PipelineParallel, _make_mtp_weight_loader_stub, _get_num_fused_shared_experts, test_get_num_fused_shared_experts_returns_zero_without_local_fusion
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +17/-0 (17 lines); hunks: -323,6 +323,23 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_pipeline_parallel.py
@@ -1,15 +1,30 @@
+import torch
+from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
+    @staticmethod
+    def _make_mtp_weight_loader_stub():
+        model = Qwen3_5ForCausalLMMTP.__new__(Qwen3_5ForCausalLMMTP)
+        torch.nn.Module.__init__(model)
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -323,6 +323,23 @@ def load_fused_expert_weights(
+            # The last-stage MTP draft cannot share the target embedding on PP0.
+            # Load the checkpoint embedding into its retained local copy instead
+            # of leaving the torch.empty() allocation uninitialized.
+            if name in (
+                "model.embed_tokens.weight",
+                "model.language_model.embed_tokens.weight",
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +35/-0
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +17/-0
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- Link: https://github.com/sgl-project/sglang/pull/37210
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py`; associated commits `28262c20df6f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1411 files, +7767/-8177, 38144 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -559,9 +559,9 @@ def weight_loader(param, loaded_weight, loaded_shard_id=None):; symbols: weight_loader, touching `weight_loader`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +0/-1 (1 lines); hunks: -83,7 +83,6 @@ def _mtp_quant_config(quant_config):; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, shared_experts_fusion_disable_reason, touching `_mtp_quant_config, Qwen3_5ForCausalLMMTP, shared_experts_fusion_disable_reason`; `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` modified +0/-1 (1 lines); hunks: -77,7 +77,6 @@ def get_prompt_logprobs(engine, input_ids, lora_path):; symbols: get_prompt_logprobs, TestLoRAQwen3_5_35B_A3B_LogprobDiff, test_lora_qwen3_5_35b_a3b_logprob_accuracy, touching `get_prompt_logprobs, TestLoRAQwen3_5_35B_A3B_LogprobDiff, test_lora_qwen3_5_35b_a3b_logprob_accuracy`; `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` modified +0/-1 (1 lines); hunks: -69,7 +69,6 @@ def get_prompt_logprobs(engine, input_ids, lora_path):; symbols: get_prompt_logprobs, TestLoRAQwen3_5_4BLogprobDiff, test_lora_qwen3_5_4b_logprob_accuracy, touching `get_prompt_logprobs, TestLoRAQwen3_5_4BLogprobDiff, test_lora_qwen3_5_4b_logprob_accuracy`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -559,9 +559,9 @@ def weight_loader(param, loaded_weight, loaded_shard_id=None):; symbols: weight_loader
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +0/-1 (1 lines); hunks: -83,7 +83,6 @@ def _mtp_quant_config(quant_config):; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, shared_experts_fusion_disable_reason
  - `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` modified +0/-1 (1 lines); hunks: -77,7 +77,6 @@ def get_prompt_logprobs(engine, input_ids, lora_path):; symbols: get_prompt_logprobs, TestLoRAQwen3_5_35B_A3B_LogprobDiff, test_lora_qwen3_5_35b_a3b_logprob_accuracy
  - `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` modified +0/-1 (1 lines); hunks: -69,7 +69,6 @@ def get_prompt_logprobs(engine, input_ids, lora_path):; symbols: get_prompt_logprobs, TestLoRAQwen3_5_4BLogprobDiff, test_lora_qwen3_5_4b_logprob_accuracy
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -559,9 +559,9 @@ def weight_loader(param, loaded_weight, loaded_shard_id=None):
-                        assert (
-                            sum(cpu_split_sizes) == target_size_sim
-                        ), f"Padding the loaded weight failed due to sizes are not divisible cleanly from {cpu_split_sizes} to {target_size_sim}"
+                        assert sum(cpu_split_sizes) == target_size_sim, (
+                            f"Padding the loaded weight failed due to sizes are not divisible cleanly from {cpu_split_sizes} to {target_size_sim}"
+                        )
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -83,7 +83,6 @@ def _mtp_quant_config(quant_config):
diff -- test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py
@@ -77,7 +77,6 @@ def get_prompt_logprobs(engine, input_ids, lora_path):
diff -- test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py
@@ -69,7 +69,6 @@ def get_prompt_logprobs(engine, input_ids, lora_path):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-3; `python/sglang/srt/models/qwen3_5_mtp.py` modified +0/-1
  - tests: `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py` modified +0/-1; `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py` modified +0/-1
- Risk and verification: The selected diff files include tests in `test/registered/lora/test_lora_qwen3_5_35b_a3b_logprob_diff.py`, `test/registered/lora/test_lora_qwen3_5_4b_logprob_diff.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #37193 - Xpu/weekly simple model enablement 2026 08 30

- Link: https://github.com/sgl-project/sglang/pull/37193
- Status/date: merged / 2026-09-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py`; associated commits `2641e427be5a`
- Generated inventory (not a manual audit): GitHub files API, 12 files, +177/-26, 412 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +3/-2 (5 lines); hunks: -34,6 +34,7; -162,8 +163,8 @@ def set_embed_and_head(self, embed, head):; symbols: set_embed_and_head, set_lm_head_from_target
- `python/sglang/srt/models/qwen3_5_text.py` modified +3/-2 (5 lines); hunks: -29,6 +29,7; -143,8 +144,8 @@ def set_embed_and_head(self, embed, head):; symbols: set_embed_and_head, set_dflash_layers_to_capture

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -34,6 +34,7 @@
+from sglang.srt.platforms import current_platform
@@ -162,8 +163,8 @@ def set_embed_and_head(self, embed, head):
-        torch.cuda.empty_cache()
-        torch.cuda.synchronize()
+        current_platform.empty_cache()
+        current_platform.synchronize()
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -29,6 +29,7 @@
+from sglang.srt.platforms import current_platform
@@ -143,8 +144,8 @@ def set_embed_and_head(self, embed, head):
-        torch.cuda.empty_cache()
-        torch.cuda.synchronize()
+        current_platform.empty_cache()
+        current_platform.synchronize()
```

### PR #36267 - [Performance] Optimize Qwen3.5 GDN prefill projection layouts

- Link: https://github.com/sgl-project/sglang/pull/36267
- Status/date: merged / 2026-09-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `07199fa220cc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 7 files, +386/-17, 525 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +18/-4 (22 lines); hunks: -27,6 +27,7; -780,6 +781,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +18/-4 (22 lines); hunks: -27,6 +27,7; -780,6 +781,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -27,6 +27,7 @@
+    qwen3_5_gdn_prefill_projection_views,
@@ -780,6 +781,7 @@ def forward(
+        use_strided_prefill_z = False
@@ -803,7 +805,15 @@ def forward(
-            mixed_qkv, z, b, a = fused_qkvzba_split_reshape_cat_contiguous(
+            use_strided_prefill_z = (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +18/-4
- Risk and verification: The diff ships test coverage in `test/registered/attention/test_gdn_prefill_layout.py`, `test/registered/unit/layers/attention/test_gdn_flashinfer_alignment.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #38374 - docs(cookbook): Qwen3.5 FP8 on B200/B300 — trtllm-gen MoE + symm mem

- Link: https://github.com/sgl-project/sglang/pull/38374
- Status/date: merged / 2026-09-08
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `f4bbf12423b8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +16/-3, 47 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +13/-2 (15 lines); hunks: -410,8 +410,9 @@ export const Qwen35Deployment = () => {; -455,6 +456,16 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-1 (4 lines); hunks: -126,7 +126,7 @@ This section provides deployment configurations optimized fo...; -139,6 +139,8 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +13/-2 (15 lines); hunks: -410,8 +410,9 @@ export const Qwen35Deployment = () => {; -455,6 +456,16 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-1 (4 lines); hunks: -126,7 +126,7 @@ This section provides deployment configurations optimized fo...; -139,6 +139,8 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -410,8 +410,9 @@ export const Qwen35Deployment = () => {
-    // Enable NCCL symmetric memory for H100 FP8 deployments.
-    if (hardware === 'h100' && quantization === 'fp8' && hwConfig.tp > 1) {
+    // Enable NCCL symmetric memory for H100 and Blackwell FP8 deployments.
+    const symmMemFp8Hw = ['h100', 'b200', 'b300'];
+    if (symmMemFp8Hw.includes(hardware) && quantization === 'fp8' && hwConfig.tp > 1) {
@@ -455,6 +456,16 @@ export const Qwen35Deployment = () => {
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -126,7 +126,7 @@ This section provides deployment configurations optimized for different hardware
-- **H100 FP8:** Add `--enable-symm-mem` to enable NCCL symmetric memory for faster collectives and better performance under multi-GPU settings.
+- **H100 / B200 / B300 FP8:** Add `--enable-symm-mem` to enable NCCL symmetric memory for faster collectives and better performance under multi-GPU settings. It only helps when tp
@@ -139,6 +139,8 @@ This section provides deployment configurations optimized for different hardware
+- **B200 / B300 (FP8 MoE)**: Add `--moe-runner-backend flashinfer_trtllm` to route the fused MoE through the trtllm-gen kernels on Blackwell. This is not picked up automatically —
+- **B200 / B300 (FP8)**: Add `--linear-attn-prefill-backend flashinfer` to run GDN (linear attention) prefill on the FlashInfer CuTe-DSL kernel. SGLang auto-selects it only inside
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +13/-2; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-1
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #37500 - support qwen 3.8 flash next

- Link: https://github.com/sgl-project/sglang/pull/37500
- Status/date: merged / 2026-09-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `52fecfdf0908`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 91 files, +16407/-68, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +94/-29 (123 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +94/-29 (123 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +94/-29
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #33922 - Fix Qwen3.5 GDN multi-item scoring

- Link: https://github.com/sgl-project/sglang/pull/33922
- Status/date: merged / 2026-09-10
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py`; associated commits `03e4c06589e3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 13 files, +845/-30, 1180 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: TestQwen35GDNMultiItemScoring, setUpClass, tearDownClass, _score, touching `TestQwen35GDNMultiItemScoring, setUpClass, tearDownClass`; `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +265/-0 (265 lines); hunks: -1,5 +1,6; -49,6 +50,117; symbols: GDNMISMetadata, build_gdn_mis_metadata, _indices, _cu_seqlens, touching `GDNMISMetadata, build_gdn_mis_metadata, _indices`; `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +17/-1 (18 lines); hunks: -177,13 +177,28 @@ def extend(; -196,6 +211,7 @@ def extend(; symbols: extend, target_verify, touching `extend, target_verify`; `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +12/-0 (12 lines); hunks: -47,12 +47,24; symbols: MambaAttnBackendBase, validate_mis_support, __init__, touching `MambaAttnBackendBase, validate_mis_support, __init__`.
- Code diff details:
  - `test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py` added +133/-0 (133 lines); hunks: -0,0 +1,133; symbols: TestQwen35GDNMultiItemScoring, setUpClass, tearDownClass, _score
  - `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +265/-0 (265 lines); hunks: -1,5 +1,6; -49,6 +50,117; symbols: GDNMISMetadata, build_gdn_mis_metadata, _indices, _cu_seqlens
  - `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +17/-1 (18 lines); hunks: -177,13 +177,28 @@ def extend(; -196,6 +211,7 @@ def extend(; symbols: extend, target_verify
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +12/-0 (12 lines); hunks: -47,12 +47,24; symbols: MambaAttnBackendBase, validate_mis_support, __init__
  - `python/sglang/kernels/ops/attention/fla/chunk.py` modified +8/-0 (8 lines); hunks: -44,6 +44,7 @@ def chunk_gated_delta_rule_fwd(; -68,6 +69,7 @@ def chunk_gated_delta_rule_fwd(; symbols: chunk_gated_delta_rule_fwd, forward, chunk_gated_delta_rule
- Key code excerpts:

```diff
diff -- test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py
@@ -0,0 +1,133 @@
+"""End-to-end MIS coverage for the hybrid Qwen3.5 GDN architecture."""
+import asyncio
+import os
+import unittest
+import torch
+from transformers import AutoTokenizer
diff -- python/sglang/srt/layers/attention/linear/gdn_backend.py
@@ -1,5 +1,6 @@
+import msgspec
@@ -49,6 +50,117 @@
+class GDNMISMetadata(msgspec.Struct, frozen=True):
+    query_token_indices: torch.Tensor
+    query_cu_seqlens: torch.Tensor
+    query_seq_lens_cpu: list[int]
diff -- python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py
@@ -177,13 +177,28 @@ def extend(
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py` added +133/-0
  - runtime: `python/sglang/srt/layers/attention/linear/gdn_backend.py` modified +265/-0; `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` modified +17/-1; `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +12/-0; `python/sglang/kernels/ops/attention/fla/chunk.py` modified +8/-0; `python/sglang/srt/hardware_backend/xpu/kernels/fla/chunk_delta_h.py` modified +5/-0; `python/sglang/kernels/ops/attention/fla/chunk_delta_h.py` modified +2/-1
- Risk and verification: The diff ships test coverage in `python/sglang/test/kits/attention_unittest/attention_methods/gdn_attention.py`, `test/registered/attention/test_chunk_gated_delta_rule.py`, `test/registered/attention/unittests/gdn/test_triton.py`, `test/registered/e2e/gdn/test_qwen35_gdn_multi_item_scoring.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #39104 - [AMD] Update MI355X MXFP4 HiCache defaults and quick-reduce quantization for Qwen3.5 cookbook

- Link: https://github.com/sgl-project/sglang/pull/39104
- Status/date: merged / 2026-09-12
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `7bc4eb374033`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +9/-9, 60 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +6/-6 (12 lines); hunks: -470,16 +470,16 @@ export const Qwen35Deployment = () => {; -506,7 +506,7 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3 (6 lines); hunks: -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest; -127,8 +127,8 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +6/-6 (12 lines); hunks: -470,16 +470,16 @@ export const Qwen35Deployment = () => {; -506,7 +506,7 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3 (6 lines); hunks: -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest; -127,8 +127,8 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -470,16 +470,16 @@ export const Qwen35Deployment = () => {
-    // except the MXFP4 MI355X recipe, which uses ROCm INT8 quantized quick
-    // all-reduce (ROCM_QUICK_REDUCE_QUANTIZATION=INT8) instead.
+    // except the MXFP4 MI355X recipe, which uses ROCm INT4 quantized quick
+    // all-reduce (ROCM_QUICK_REDUCE_QUANTIZATION=INT4) instead.
-        amdEnv += "ROCM_QUICK_REDUCE_QUANTIZATION=INT8 \\\n";
+        amdEnv += "ROCM_QUICK_REDUCE_QUANTIZATION=INT4 \\\n";
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest
-docker pull lmsysorg/sglang-rocm:v0.5.15.post1-rocm720-mi35x-20260715
+docker pull lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260911
@@ -127,8 +127,8 @@ This section provides deployment configurations optimized for different hardware
-- **AMD GPUs (MI300X / MI325X / MI355X):** Use `SGLANG_USE_AITER=1` and `SGLANG_USE_AITER_UNIFIED_ATTN=1` with `--attention-backend aiter`, which requires `--page-size 16` and can
-- **KV cache offloading (MXFP4 on MI355X):** Selecting **Host DRAM (HiCache)** adds a host-memory tier below the device KV cache, which lets long-context agentic workloads keep mo
+- **AMD GPUs (MI300X / MI325X / MI355X):** Use `SGLANG_USE_AITER=1` and `SGLANG_USE_AITER_UNIFIED_ATTN=1` with `--attention-backend aiter`, which requires `--page-size 16` and can
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +6/-6; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #39126 - [Qwen3.8] Enable NVIDIA NVFP4 on DGX Spark with file-backed PLE and PDL router fix

- Link: https://github.com/sgl-project/sglang/pull/39126
- Status/date: merged / 2026-09-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `cebca698e2da`
- Generated inventory (not a manual audit): GitHub files API, 21 files, +1376/-31, 1715 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +7/-5 (12 lines); hunks: -58,12 +58,14 @@ def _mtp_quant_config(quant_config):; symbols: _mtp_quant_config

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -58,12 +58,14 @@ def _mtp_quant_config(quant_config):
+    if quant_config and quant_config.get_name() == "modelopt_mixed":
+        # MIXED_PRECISION lists mtp.* layers only when the MTP head is quantized.
+        if any(name.startswith("mtp.") for name in quant_config.quantized_layers):
+            return quant_config
+        return None
-        quant_config.get_name() == "modelopt_mixed"
```

### PR #39047 - [NPU] Remove temperature/top_p from Qwen3.5-397B-A17B perf test

- Link: https://github.com/sgl-project/sglang/pull/39047
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py`; associated commits `d5f1c593c160`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-2, 12 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py` modified +3/-2 (5 lines); hunks: -125,8 +125,9 @@ class TestNPUQwen3_5_397B_A17B_3K5_1K5_50ms(TestNpuPerforman...; symbols: TestNPUQwen3_5_397B_A17B_3K5_1K5_50ms, test_npu_qwen3_5_397b_a17b_3k5_1k5, touching `TestNPUQwen3_5_397B_A17B_3K5_1K5_50ms, test_npu_qwen3_5_397b_a17b_3k5_1k5`.
- Code diff details:
  - `test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py` modified +3/-2 (5 lines); hunks: -125,8 +125,9 @@ class TestNPUQwen3_5_397B_A17B_3K5_1K5_50ms(TestNpuPerforman...; symbols: TestNPUQwen3_5_397B_A17B_3K5_1K5_50ms, test_npu_qwen3_5_397b_a17b_3k5_1k5
- Key code excerpts:

```diff
diff -- test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py
@@ -125,8 +125,9 @@ class TestNPUQwen3_5_397B_A17B_3K5_1K5_50ms(TestNpuPerformanceTestCaseBase):
-    temperature = 0.6
-    top_p = 0.95
+    # Disabled to work around DTS2026091033366; re-enable after the fix.
+    # temperature = 0.6
+    # top_p = 0.95
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py` modified +3/-2
- Risk and verification: The diff ships test coverage in `test/registered/npu/performance/qwen3_5_397b/test_npu_qwen3_5_397b_w4a8_8p_in3k5_out1k5_50ms.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #39358 - [AMD] Align Qwen3.5 MI355X cookbook with AttnFP8-V2 and HiCache direct / page_first_direct

- Link: https://github.com/sgl-project/sglang/pull/39358
- Status/date: merged / 2026-09-14
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `2f5cc8e33e97`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +7/-7, 50 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +4/-4 (8 lines); hunks: -334,9 +334,9 @@ export const Qwen35Deployment = () => {; -517,8 +517,8 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3 (6 lines); hunks: -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse M...; -128,7 +128,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +4/-4 (8 lines); hunks: -334,9 +334,9 @@ export const Qwen35Deployment = () => {; -517,8 +517,8 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3 (6 lines); hunks: -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse M...; -128,7 +128,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -334,9 +334,9 @@ export const Qwen35Deployment = () => {
-      // AMD MI355X uses the MXFP4 checkpoint; Blackwell uses NVFP4-V2.
+      // AMD MI355X uses MXFP4-AttnFP8-V2 (MXFP4 MoE, FP8 attention); Blackwell uses NVFP4-V2.
-        ? 'amd/Qwen3.5-397B-A17B-MXFP4'
+        ? 'amd/Qwen3.5-397B-A17B-MXFP4-AttnFP8-V2'
@@ -517,8 +517,8 @@ export const Qwen35Deployment = () => {
-          cmd += ' \\\n  --hicache-io-backend kernel';
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -42,7 +42,7 @@ Qwen3.5 features a Gated Delta Networks combined with sparse Mixture-of-Experts
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>NVIDIA NVFP4: [nvidia/Qwen3.5-397B-A17B-NVFP4-V2](https://huggingface.co/nvidia/Qwen3.5-397B-A17
+      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>NVIDIA NVFP4: [nvidia/Qwen3.5-397B-A17B-NVFP4-V2](https://huggingface.co/nvidia/Qwen3.5-397B-A17
@@ -128,7 +128,7 @@ This section provides deployment configurations optimized for different hardware
-- **KV cache offloading (MXFP4 on MI355X):** Selecting **Host DRAM (HiCache)** adds a host-memory tier below the device KV cache, which lets long-context agentic workloads keep mo
+- **KV cache offloading (MXFP4 on MI355X):** Selecting **Host DRAM (HiCache)** adds a host-memory tier below the device KV cache, which lets long-context agentic workloads keep mo
@@ -159,7 +159,7 @@ This section provides deployment configurations optimized for different hardware
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +4/-4; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #39572 - [AMD] Align Qwen3.5 MI355X HiCache cookbook with kernel / page_first

- Link: https://github.com/sgl-project/sglang/pull/39572
- Status/date: merged / 2026-09-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `a9bb4d7d4561`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +3/-3, 20 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +2/-2 (4 lines); hunks: -517,8 +517,8 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -128,7 +128,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +2/-2 (4 lines); hunks: -517,8 +517,8 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -128,7 +128,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -517,8 +517,8 @@ export const Qwen35Deployment = () => {
-          cmd += ' \\\n  --hicache-io-backend direct';
-          cmd += ' \\\n  --hicache-mem-layout page_first_direct';
+          cmd += ' \\\n  --hicache-io-backend kernel';
+          cmd += ' \\\n  --hicache-mem-layout page_first';
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -128,7 +128,7 @@ This section provides deployment configurations optimized for different hardware
-- **KV cache offloading (MXFP4 on MI355X):** Selecting **Host DRAM (HiCache)** adds a host-memory tier below the device KV cache, which lets long-context agentic workloads keep mo
+- **KV cache offloading (MXFP4 on MI355X):** Selecting **Host DRAM (HiCache)** adds a host-memory tier below the device KV cache, which lets long-context agentic workloads keep mo
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +2/-2; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #38878 - [AMD] Load fused shared experts for Qwen4-Exp and Qwen3.5 MTP

- Link: https://github.com/sgl-project/sglang/pull/38878
- Status/date: merged / 2026-09-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `11c35b8433e8`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +37/-10, 96 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_mtp.py` modified +13/-8 (21 lines); hunks: -291,8 +291,9 @@ def load_weights(; -368,13 +369,17 @@ def load_fused_expert_weights(; symbols: load_weights, load_fused_expert_weights, touching `load_weights, load_fused_expert_weights`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +13/-8 (21 lines); hunks: -291,8 +291,9 @@ def load_weights(; -368,13 +369,17 @@ def load_fused_expert_weights(; symbols: load_weights, load_fused_expert_weights
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -291,8 +291,9 @@ def load_weights(
-        # fused experts: experts.w13_weight / experts.w2_weight
-        is_fused_expert = False
+        # Fused checkpoint tensors: experts.gate_up_proj / experts.down_proj.
+        # The checkpoint interleaves these with separate shared-expert tensors,
+        # so picking one mapping must not affect the next weight.
@@ -368,13 +369,17 @@ def load_fused_expert_weights(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +13/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen4_exp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40068 - Read process groups through the runtime context

- Link: https://github.com/sgl-project/sglang/pull/40068
- Status/date: merged / 2026-09-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py`; associated commits `afe71f4b9e9c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 165 files, +569/-608, 4904 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-3 (5 lines); hunks: -23,7 +23,6; -112,7 +111,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -39,7 +39,6; -1628,7 +1627,7 @@ def __init__(; symbols: __init__, touching `__init__`; `python/sglang/srt/models/qwen3_5_text.py` modified +1/-2 (3 lines); hunks: -19,7 +19,6; -60,7 +59,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-3 (5 lines); hunks: -23,7 +23,6; -112,7 +111,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -39,7 +39,6; -1628,7 +1627,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/qwen3_5_text.py` modified +1/-2 (3 lines); hunks: -19,7 +19,6; -60,7 +59,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -23,7 +23,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -112,7 +111,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
@@ -130,7 +129,7 @@ def __init__(
-        if get_pp_group().is_last_rank:
diff -- python/sglang/srt/models/qwen3_5.py
@@ -39,7 +39,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -1628,7 +1627,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -19,7 +19,6 @@
-from sglang.srt.distributed import get_pp_group
@@ -60,7 +59,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-3; `python/sglang/srt/models/qwen3_5.py` modified +1/-2; `python/sglang/srt/models/qwen3_5_text.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_text.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39986 - [AMD] Use Triton softmax routing for Qwen3.5 on gfx950

- Link: https://github.com/sgl-project/sglang/pull/39986
- Status/date: merged / 2026-09-21
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/test_qwen35_moe_softmax_topk.py`; associated commits `90b3f8544ca2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +163/-2, 201 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/test_qwen35_moe_softmax_topk.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestQwen35MoeSoftmaxTopK, test_triton_dispatch_matches_aiter, test_dispatch_envelope_is_narrow, touching `TestQwen35MoeSoftmaxTopK, test_triton_dispatch_matches_aiter, test_dispatch_envelope_is_narrow`; `python/sglang/srt/layers/moe/topk.py` modified +36/-2 (38 lines); hunks: -112,6 +112,7 @@ def routing(; -127,6 +128,7 @@ def routing(; symbols: routing, _use_rocm_triton_softmax_topk, fused_topk, touching `routing, _use_rocm_triton_softmax_topk, fused_topk`.
- Code diff details:
  - `test/registered/amd/test_qwen35_moe_softmax_topk.py` added +127/-0 (127 lines); hunks: -0,0 +1,127; symbols: TestQwen35MoeSoftmaxTopK, test_triton_dispatch_matches_aiter, test_dispatch_envelope_is_narrow
  - `python/sglang/srt/layers/moe/topk.py` modified +36/-2 (38 lines); hunks: -112,6 +112,7 @@ def routing(; -127,6 +128,7 @@ def routing(; symbols: routing, _use_rocm_triton_softmax_topk, fused_topk
- Key code excerpts:

```diff
diff -- test/registered/amd/test_qwen35_moe_softmax_topk.py
@@ -0,0 +1,127 @@
+"""ROCm coverage for the decode-sized Qwen3.5 MoE softmax router."""
+import unittest
+from unittest.mock import patch
+import torch
+from sglang.srt.layers.moe import topk as topk_module
+from sglang.srt.utils import is_gfx95_supported
diff -- python/sglang/srt/layers/moe/topk.py
@@ -112,6 +112,7 @@ def routing(
+    is_gfx95_supported,
@@ -127,6 +128,7 @@ def routing(
+_is_gfx95 = is_gfx95_supported()
@@ -153,6 +155,30 @@ def routing(
+def _use_rocm_triton_softmax_topk(
+    hidden_states: torch.Tensor,
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/test_qwen35_moe_softmax_topk.py` added +127/-0
  - runtime: `python/sglang/srt/layers/moe/topk.py` modified +36/-2
- Risk and verification: The diff ships test coverage in `test/registered/amd/test_qwen35_moe_softmax_topk.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #39902 - [AMD] Pack Qwen3.5 GDN input projections on ROCm

- Link: https://github.com/sgl-project/sglang/pull/39902
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`; associated commits `6412ad8c6481`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 5 files, +573/-5, 639 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +151/-5 (156 lines); hunks: -133,8 +133,12; -394,6 +398,10 @@ def __init__(; symbols: __init__, fix_query_key_value_ordering, finalize_fused_in_proj, _finalize_fused_fp8_in_proj, touching `__init__, fix_query_key_value_ordering, finalize_fused_in_proj`; `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: _Linear, __init__, forward, _GDN, touching `_Linear, __init__, forward`; `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` added +142/-0 (142 lines); hunks: -0,0 +1,142; symbols: _FP8Linear, __init__, forward, TestQwen35GDNPackedFP8InProj, touching `_FP8Linear, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +151/-5 (156 lines); hunks: -133,8 +133,12; -394,6 +398,10 @@ def __init__(; symbols: __init__, fix_query_key_value_ordering, finalize_fused_in_proj, _finalize_fused_fp8_in_proj
  - `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` added +214/-0 (214 lines); hunks: -0,0 +1,214; symbols: _Linear, __init__, forward, _GDN
  - `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` added +142/-0 (142 lines); hunks: -0,0 +1,142; symbols: _FP8Linear, __init__, forward, TestQwen35GDNPackedFP8InProj
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -133,8 +133,12 @@
+# qwen4_exp shares these classes, but the ROCm packed path is Qwen3.5-only.
+_QWEN3_5_ROCM_PACKED_MODEL_TYPES = ("qwen3_5_text", "qwen3_5_moe_text")
+if _use_aiter:
+    from aiter.tuned_gemm import tgemm
@@ -394,6 +398,10 @@ def __init__(
+        self._fused_in_proj_ba_width = 0
diff -- test/registered/amd/test_qwen35_gdn_packed_in_proj.py
@@ -0,0 +1,214 @@
+"""Packed BF16 GDN input projection for Qwen3.5 decode on ROCm.
+``finalize_fused_in_proj`` stacks ``in_proj_qkvz`` and ``in_proj_ba`` into one
+weight and re-points the module weights at row views of it; on ROCm
+``_forward_input_proj`` then runs one aiter GEMM for verify-sized batches and
+splits the result. Guards: the views alias the packed buffer and keep their
+values, and the packed and separate paths agree on both sides of the token gate.
diff -- test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py
@@ -0,0 +1,142 @@
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +151/-5
  - tests: `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` added +214/-0; `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` added +142/-0
- Risk and verification: The diff ships test coverage in `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`, `test/registered/unit/model_executor/test_derived_weight_cache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #40770 - Add GB200/GB300 hardware to Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/40770
- Status/date: merged / 2026-09-22
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `d72629e4bade`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +49/-8, 167 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +49/-8 (57 lines); hunks: -8,16 +8,16 @@ export const Qwen35Deployment = () => {; -62,6 +62,8 @@ export const Qwen35Deployment = () => {.
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +49/-8 (57 lines); hunks: -8,16 +8,16 @@ export const Qwen35Deployment = () => {; -62,6 +62,8 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -8,16 +8,16 @@ export const Qwen35Deployment = () => {
-  //   397B-A17B: H100 tp=16 (2 nodes), H200 tp=8, B200 tp=8, B300 tp=8, MI300X tp=8, MI325X tp=4, MI355X tp=4
-  //   122B-A10B: H100 tp=4,  H200 tp=4, B200 tp=2, B300 tp=2, MI300X tp=2, MI325X tp=1, MI355X tp=1
-  //   35B-A3B:   H100 tp=1 (tp=2 w/ MTP), H200 tp=1, B200 tp=1, B300 tp=1, MI300X tp=1, MI325X tp=1, MI355X tp=1
+  //   397B-A17B: H100 tp=16 (2 nodes), H200 tp=8, B200 tp=8, B300 tp=8, GB200 tp=8 (2 nodes, 4 GPUs/node), GB300 tp=8 (2 nodes, 4 GPUs/node), MI300X tp=8, MI325X tp=4, MI355X tp=
+  //   122B-A10B: H100 tp=4,  H200 tp=4, B200 tp=2, B300 tp=2, GB200 tp=2, GB300 tp=2, MI300X tp=2, MI325X tp=1, MI355X tp=1
+  //   35B-A3B:   H100 tp=1 (tp=2 w/ MTP), H200 tp=1, B200 tp=1, B300 tp=1, GB200 tp=1, GB300 tp=1, MI300X tp=1, MI325X tp=1, MI355X tp=1
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +49/-8
- Risk and verification: This is mostly docs/examples in `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #35958 - [npu] decoding procedure optimization on qwen3.5/3.6

- Link: https://github.com/sgl-project/sglang/pull/35958
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `d4dcce12d4fc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +27/-13, 106 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +11/-2 (13 lines); hunks: -245,6 +245,15 @@ def fused_sigmoid_mul(x, gate, inplace=True):; -984,7 +993,7 @@ def forward(; symbols: fused_sigmoid_mul, _enable_qwen35_fused_ar_quant, forward, self_attention, touching `fused_sigmoid_mul, _enable_qwen35_fused_ar_quant, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +11/-2 (13 lines); hunks: -245,6 +245,15 @@ def fused_sigmoid_mul(x, gate, inplace=True):; -984,7 +993,7 @@ def forward(; symbols: fused_sigmoid_mul, _enable_qwen35_fused_ar_quant, forward, self_attention
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -245,6 +245,15 @@ def fused_sigmoid_mul(x, gate, inplace=True):
+if _is_npu:
+    from sgl_kernel_npu.activation.fused_sigmoid_mul import (
+        fused_sigmoid_mul as npu_fused_sigmoid_mul,
+    )
+    # NPU uses the Ascend-tuned implementation; other backends keep the
+    # original Triton kernel.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +11/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/layers/attention/linear/kernels/gdn_triton.py`, `python/sglang/srt/models/qwen2_moe.py`, `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #28417 - [NPU] Enable piecewise CUDA graph support on NPU

- Link: https://github.com/sgl-project/sglang/pull/28417
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `2d2576775981`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +416/-37, 655 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +9/-3 (12 lines); hunks: -16,6 +16,7; -1781,9 +1782,14 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +9/-3 (12 lines); hunks: -16,6 +16,7; -1781,9 +1782,14 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -16,6 +16,7 @@
+from contextlib import nullcontext
@@ -1781,9 +1782,14 @@ def forward(
-            with get_global_expert_distribution_recorder().with_current_layer(
-                layer_idx
-            ):
+            ctx = (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +9/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40895 - Revert " [NPU] Enable piecewise CUDA graph support on NPU"

- Link: https://github.com/sgl-project/sglang/pull/40895
- Status/date: merged / 2026-09-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `5c154c214df5`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +37/-416, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-9 (12 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-9 (12 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-9
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #40754 - [AMD] Critical fix enabling Qwen3.8 FP8: restore dropped fused shared-expert weights

- Link: https://github.com/sgl-project/sglang/pull/40754
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `e2f4fedf04fe`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +101/-3, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +101/-3 (104 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +101/-3 (104 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +101/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39816 - Refactor the Cute-DSL AR fusion to support DeepseekV2 archs (GLM-5.3, etc.)

- Link: https://github.com/sgl-project/sglang/pull/39816
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `3177d10ca6f7`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 20 files, +1327/-855, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +28/-90 (118 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +28/-90 (118 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +28/-90
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41079 - [Fix] Complete the deferred FFN all-reduce before a pipeline-parallel send

- Link: https://github.com/sgl-project/sglang/pull/41079
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `928e683f948a`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 23 files, +285/-30, 631 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +6/-1 (7 lines); hunks: -43,7 +43,11; -1940,6 +1944,7 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-1 (7 lines); hunks: -43,7 +43,11; -1940,6 +1944,7 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -43,7 +43,11 @@
-from sglang.srt.layers.communicator import LayerCommunicator, LayerScatterModes
+from sglang.srt.layers.communicator import (
+    LayerCommunicator,
+    LayerScatterModes,
+    complete_deferred_allreduce,
+)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41080 - [Fix] Complete the deferred FFN all-reduce before deepstack addition and aux hidden-state capture

- Link: https://github.com/sgl-project/sglang/pull/41080
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `07a3735e9494`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 11 files, +298/-0, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-0 (1 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41081 - [Refactor] Pass each layer stack's output through a communicator exit

- Link: https://github.com/sgl-project/sglang/pull/41081
- Status/date: merged / 2026-09-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `5df1667077ab`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 33 files, +470/-210, 1021 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +5/-1 (6 lines); hunks: -1943,9 +1943,13 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +5/-1 (6 lines); hunks: -1943,9 +1943,13 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1943,9 +1943,13 @@ def forward(
+        last_layer = self.layers[self.end_layer - 1]
+        hidden_states, residual = last_layer.layer_communicator.finish_layer_stack(
+            hidden_states, residual, forward_batch
+        )
-            hidden_states = complete_deferred_allreduce(hidden_states)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +5/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39064 - [ROCm][Bugfix] Keep quantization for mixed Quark Qwen3.5 MTP checkpoints

- Link: https://github.com/sgl-project/sglang/pull/39064
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py`; associated commits `0154f72b48d5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +130/-9, 153 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: _FakeQuantConfig, __init__, get_name, TestQwen3_5MTPQuantConfig, touching `_FakeQuantConfig, __init__, get_name`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +23/-9 (32 lines); hunks: -69,21 +69,35 @@ def _mtp_quant_config(quant_config):; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, and, shared_experts_fusion_disable_reason, touching `_mtp_quant_config, Qwen3_5ForCausalLMMTP, and`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py` added +107/-0 (107 lines); hunks: -0,0 +1,107; symbols: _FakeQuantConfig, __init__, get_name, TestQwen3_5MTPQuantConfig
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +23/-9 (32 lines); hunks: -69,21 +69,35 @@ def _mtp_quant_config(quant_config):; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, and, shared_experts_fusion_disable_reason
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_mtp_quant_config.py
@@ -0,0 +1,107 @@
+import unittest
+from sglang.srt.layers.quantization.quark.utils import should_ignore_layer
+from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
+from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP, _mtp_quant_config
+from sglang.test.ci.ci_register import register_cpu_ci
+from sglang.test.test_utils import CustomTestCase
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -69,21 +69,35 @@ def _mtp_quant_config(quant_config):
-    # Quark-quantized Qwen3.5 MXFP4 checkpoints ship the MTP module in bf16;
-    # every `mtp.*` layer appears under the quantization exclude list. Detect
-    # that and skip quantization here so linear/MoE weight loaders allocate
-    # bf16 shapes (see sgl-project/sglang#23113).
+    # Some Quark-quantized Qwen3.5 MXFP4 checkpoints ship the MTP module
+    # entirely in bf16, listing every `mtp.*` layer under the quantization
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py` added +107/-0
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +23/-9
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41198 - [Refactor] Move Step-3.5, GLM5-Next, Dots3, MiniMax-M3 and Qwen3.5 onto ffn_exit

- Link: https://github.com/sgl-project/sglang/pull/41198
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `b7f6d04a9af1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +50/-219, 402 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +6/-93 (99 lines); hunks: -46,7 +46,6; -108,7 +107,6; symbols: _select_fused_ar_input_for_linear, _finish_mlp_output, forward, Qwen3_5AttentionDecoderLayer, touching `_select_fused_ar_input_for_linear, _finish_mlp_output, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-93 (99 lines); hunks: -46,7 +46,6; -108,7 +107,6; symbols: _select_fused_ar_input_for_linear, _finish_mlp_output, forward, Qwen3_5AttentionDecoderLayer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -46,7 +46,6 @@
-    UnreducedOutput,
@@ -108,7 +107,6 @@
-    get_forward,
@@ -307,19 +305,6 @@ def _select_fused_ar_input_for_linear(hidden_states, linear: nn.Module):
-def _finish_mlp_output(hidden_states, *, expect_deferred: bool):
-    from sglang.srt.layers.moe.cutedsl_ar_fusion import MoeFinalizeHandoff
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +6/-93
- Risk and verification: The diff ships test coverage in `test/registered/unit/models/test_step3p5_dense_reduce_scatter.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #41196 - [Refactor] Carry a deferred FFN all-reduce as UnreducedOutput and complete it in the next layer without the fused kernel

- Link: https://github.com/sgl-project/sglang/pull/41196
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `9d7f44bdbb1e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 27 files, +426/-165, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-4 (8 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-4 (8 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41199 - [Refactor] Take a layer's last-layer fact from its scatter-mode plan

- Link: https://github.com/sgl-project/sglang/pull/41199
- Status/date: merged / 2026-09-25
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `26a3214cdae3`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 28 files, +46/-57, 419 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +0/-2 (2 lines); hunks: -1129,7 +1129,6 @@ def __init__(; -1333,7 +1332,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +0/-2 (2 lines); hunks: -1129,7 +1129,6 @@ def __init__(; -1333,7 +1332,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1129,7 +1129,6 @@ def __init__(
-            is_last_layer=(layer_id == config.num_hidden_layers - 1),
@@ -1333,7 +1332,6 @@ def __init__(
-            is_last_layer=(layer_id == config.num_hidden_layers - 1),
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41431 - [Refactor] Move CuTe DSL-fused layers onto the declared boundaries and FFN-exit kernel entries

- Link: https://github.com/sgl-project/sglang/pull/41431
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `f0ecf15c84d2`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 8 files, +375/-125, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +6/-1 (7 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +6/-1 (7 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +6/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41442 - [Refactor] Give a layer its CuTe DSL kernels at construction instead of a subclass

- Link: https://github.com/sgl-project/sglang/pull/41442
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `06d012eacad7`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +207/-160, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +9/-8 (17 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +9/-8 (17 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +9/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41443 - [Refactor] Replace LayerScatterModes with LayerFacts and remove ScatterMode

- Link: https://github.com/sgl-project/sglang/pull/41443
- Status/date: merged / 2026-09-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `81f27fb3a71d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 49 files, +294/-471, 2258 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +5/-5 (10 lines); hunks: -45,7 +45,7; -1104,7 +1104,7 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +5/-5 (10 lines); hunks: -45,7 +45,7; -1104,7 +1104,7 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -45,7 +45,7 @@
-    LayerScatterModes,
+    LayerFacts,
@@ -1104,7 +1104,7 @@ def __init__(
-        self.layer_scatter_modes = LayerScatterModes.init_new(
+        self.layer_facts = LayerFacts.init_new(
@@ -1124,7 +1124,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +5/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41547 - [Refactor] Group communicator fusion and CP adapters

- Link: https://github.com/sgl-project/sglang/pull/41547
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `0a8ca8556569`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +36/-24, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +5/-3 (8 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +5/-3 (8 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +5/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41548 - [Refactor] Centralize decoder output access

- Link: https://github.com/sgl-project/sglang/pull/41548
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `6f72cc3b642c`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +750/-298, 2013 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +7/-6 (13 lines); hunks: -46,7 +46,6; -1821,8 +1820,9 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +7/-6 (13 lines); hunks: -46,7 +46,6; -1821,8 +1820,9 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -46,7 +46,6 @@
-    reduce_output,
@@ -1821,8 +1820,9 @@ def forward(
-            hidden_states = pp_proxy_tensors["hidden_states"]
-            residual = pp_proxy_tensors["residual"]
+            hidden_states, residual = self.layers[
+                self.start_layer
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +7/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41549 - [Refactor] Carry residual state across stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/41549
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `42f58b4da700`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 73 files, +1599/-239, 3840 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +5/-4 (9 lines); hunks: -30,8 +30,6; -47,6 +45,9; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +5/-4 (9 lines); hunks: -30,8 +30,6; -47,6 +45,9; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -30,8 +30,6 @@
-# Configs
@@ -47,6 +45,9 @@
+# Configs
+from sglang.srt.layers.communicator.residual import batch as residual_batch
@@ -1817,12 +1818,12 @@ def forward(
-            residual = None
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +5/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41550 - [Refactor] Capture auxiliary states at residual reads

- Link: https://github.com/sgl-project/sglang/pull/41550
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `cb1fa3c3995a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 29 files, +725/-216, 1686 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +8/-3 (11 lines); hunks: -23,7 +23,6; -41,6 +40,12; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +8/-3 (11 lines); hunks: -23,7 +23,6; -41,6 +40,12; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -23,7 +23,6 @@
-# Layers - Attention
@@ -41,6 +40,12 @@
+# Layers - Attention
+from sglang.srt.layers.aux_hidden_states import (
+    AuxHiddenStateAccumulator,
+    AuxHiddenStateList,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +8/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41551 - [Refactor] Select reduction fusion at the consumer

- Link: https://github.com/sgl-project/sglang/pull/41551
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `acffb0d20d4e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 44 files, +639/-396, 2029 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -1746,8 +1746,6 @@ def get_layer(idx: int, prefix: str):; -1870,6 +1868,7 @@ def forward(; symbols: get_layer, forward, touching `get_layer, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -1746,8 +1746,6 @@ def get_layer(idx: int, prefix: str):; -1870,6 +1868,7 @@ def forward(; symbols: get_layer, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1746,8 +1746,6 @@ def get_layer(idx: int, prefix: str):
-                # The final GemmaRMSNorm closes out the last layer's handoff.
-                final_norm_consumes_handoff=True,
@@ -1870,6 +1868,7 @@ def forward(
+            preserve_declared=not self.pp_group.is_last_rank,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41553 - [Refactor] Migrate specialized decoder and overlap boundaries

- Link: https://github.com/sgl-project/sglang/pull/41553
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `9b89b9623025`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 61 files, +1727/-2035, 6935 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +89/-116 (205 lines); hunks: -40,18 +40,17; -271,7 +270,7 @@ def _enable_qwen35_fused_ar_quant() -> bool:; symbols: _enable_qwen35_fused_ar_quant, __init__, forward, touching `_enable_qwen35_fused_ar_quant, __init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +89/-116 (205 lines); hunks: -40,18 +40,17; -271,7 +270,7 @@ def _enable_qwen35_fused_ar_quant() -> bool:; symbols: _enable_qwen35_fused_ar_quant, __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -40,18 +40,17 @@
-# Layers - Attention
-    LayerCommunicator,
-    LayerFacts,
+    declare_attn,
+    declare_ffn,
+    make_stages,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +89/-116
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41554 - [Refactor] Retire the layer facade and simplify boundary internals

- Link: https://github.com/sgl-project/sglang/pull/41554
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `701213c867a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 101 files, +3076/-6027, 13073 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +18/-41 (59 lines); hunks: -29,6 +29,8; -52,12 +54,13; symbols: fused_sigmoid_mul, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple, __init__, touching `fused_sigmoid_mul, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +18/-41 (59 lines); hunks: -29,6 +29,8; -52,12 +54,13; symbols: fused_sigmoid_mul, _enable_qwen35_fused_ar_quant, _linear_accepts_fp8_tuple, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -29,6 +29,8 @@
+# Configs
@@ -52,12 +54,13 @@
+# Layers - Others
+from sglang.srt.layers.communicator.residual.add_norm import Fp8Input, NormQuantRead
-# Layers - Others
@@ -259,32 +262,6 @@ def fused_sigmoid_mul(x, gate, inplace=True):
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +18/-41
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41555 - [Refactor] Rename the module to layer_boundary

- Link: https://github.com/sgl-project/sglang/pull/41555
- Status/date: merged / 2026-09-29
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `de9f850b36db`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 124 files, +810/-803, 4630 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +20/-20 (40 lines); hunks: -46,21 +46,21; -224,7 +224,7 @@ def _use_mnnvl_cutedsl_fusion(config: Qwen3_5TextConfig, is_...; symbols: _use_mnnvl_cutedsl_fusion, _layer_fusions, __init__, forward, touching `_use_mnnvl_cutedsl_fusion, _layer_fusions, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +20/-20 (40 lines); hunks: -46,21 +46,21; -224,7 +224,7 @@ def _use_mnnvl_cutedsl_fusion(config: Qwen3_5TextConfig, is_...; symbols: _use_mnnvl_cutedsl_fusion, _layer_fusions, __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -46,21 +46,21 @@
-from sglang.srt.layers.communicator import (
+from sglang.srt.layers.dp_attention import (
+    is_dp_attention_enabled,
+)
+from sglang.srt.layers.flashinfer_comm_fusion import uses_cutedsl_ar_fusion
+from sglang.srt.layers.layer_boundary import (
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +20/-20
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41154 - fix(spec): enable Qwen3.5 EAGLE3 capture and streaming overlap

- Link: https://github.com/sgl-project/sglang/pull/41154
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `f050ab194ab5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +90/-19, 233 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +5/-0 (5 lines); hunks: -1770,6 +1770,11 @@ def set_dflash_layers_to_capture(self, layers_to_capture:...; symbols: set_dflash_layers_to_capture, set_eagle3_layers_to_capture, start_layer, touching `set_dflash_layers_to_capture, set_eagle3_layers_to_capture, start_layer`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +5/-0 (5 lines); hunks: -1770,6 +1770,11 @@ def set_dflash_layers_to_capture(self, layers_to_capture:...; symbols: set_dflash_layers_to_capture, set_eagle3_layers_to_capture, start_layer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1770,6 +1770,11 @@ def set_dflash_layers_to_capture(self, layers_to_capture: list[int]):
+    def set_eagle3_layers_to_capture(self, layers_to_capture: list[int]):
+        self.layers_to_capture = layers_to_capture
+        for layer_id in self.layers_to_capture:
+            setattr(self.layers[layer_id], "_is_layer_to_capture", True)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +5/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/model_executor/cuda_graph_buffer_registry.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner_utils/buffers.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41849 - [Docs] Add MI355X FP8 agentic recipe to the Qwen3.5 cookbook

- Link: https://github.com/sgl-project/sglang/pull/41849
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `47dcde70f40e`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +30/-7, 92 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +26/-4 (30 lines); hunks: -15,7 +15,7 @@ export const Qwen35Deployment = () => {; -117,9 +117,12 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +4/-3 (7 lines); hunks: -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest; -127,6 +127,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +26/-4 (30 lines); hunks: -15,7 +15,7 @@ export const Qwen35Deployment = () => {; -117,9 +117,12 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +4/-3 (7 lines); hunks: -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest; -127,6 +127,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -15,7 +15,7 @@ export const Qwen35Deployment = () => {
-  //   397B-A17B: H100 tp=8, H200 tp=8 ep=8, B200 tp=4, B300 tp=4, GB200 tp=4, GB300 tp=4, MI300X tp=4, MI325X tp=2, MI355X tp=2
+  //   397B-A17B: H100 tp=8, H200 tp=8 ep=8, B200 tp=4, B300 tp=4, GB200 tp=4, GB300 tp=4, MI300X tp=4, MI325X tp=2, MI355X tp=2 (tp=4 with HiCache, the long-context agentic recip
@@ -117,9 +117,12 @@ export const Qwen35Deployment = () => {
-      // HiCache adds a host-DRAM tier below the device KV cache. Only wired up
-      // for the MI355X MXFP4 recipe, which is the arm it is tuned on.
-      condition: (values) => values.hardware === 'mi355x' && values.quantization === 'fp4',
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest
-docker pull lmsysorg/sglang-rocm:v0.5.19-rocm720-mi35x-20260911
+docker pull lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260927
@@ -127,6 +127,7 @@ This section provides deployment configurations optimized for different hardware
+- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
@@ -219,14 +220,14 @@ This section provides deployment configurations optimized for different hardware
-      <td style={{padding: "9px 12px", backgroundColor: "rgba(255,255,255,0.05)"}}>2</td>
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +26/-4; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +4/-3
- Risk and verification: This is mostly docs/examples in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #41750 - [Refactor] Rename layer boundary protocols, contracts and helpers

- Link: https://github.com/sgl-project/sglang/pull/41750
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `01b5f572b7b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 109 files, +2240/-2243, 11748 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +14/-11 (25 lines); hunks: -60,7 +60,10; -1097,7 +1100,7 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +14/-11 (25 lines); hunks: -60,7 +60,10; -1097,7 +1100,7 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -60,7 +60,10 @@
-from sglang.srt.layers.layer_boundary.residual.add_norm import Fp8Input, NormQuantRead
+from sglang.srt.layers.layer_boundary.residual.add_norm import (
+    Fp8Input,
+    NormQuantReadout,
+)
@@ -1097,7 +1100,7 @@ def __init__(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +14/-11
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41816 - [Refactor] Add make_pp_layers so models stop handing their PP position down

- Link: https://github.com/sgl-project/sglang/pull/41816
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `e7f6a9931363`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 50 files, +183/-192, 1334 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +2/-4 (6 lines); hunks: -134,7 +134,7; -1691,11 +1691,9 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer, touching `get_layer`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-4 (6 lines); hunks: -134,7 +134,7; -1691,11 +1691,9 @@ def get_layer(idx: int, prefix: str):; symbols: get_layer
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -134,7 +134,7 @@
-    make_layers,
+    make_pp_layers,
@@ -1691,11 +1691,9 @@ def get_layer(idx: int, prefix: str):
-        self.layers, self._start_layer, self._end_layer = make_layers(
+        self.layers, self._start_layer, self._end_layer = make_pp_layers(
-            pp_rank=self.pp_group.rank_in_group,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41812 - [Refactor] Drop model placement attributes and parameters nothing reads

- Link: https://github.com/sgl-project/sglang/pull/41812
- Status/date: merged / 2026-09-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `a09aedf1ca5e`
- Generated inventory (not a manual audit): GitHub files API, 56 files, +1/-124, 765 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +0/-1 (1 lines); hunks: -123,7 +123,6 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -123,7 +123,6 @@ def __init__(
-        self.tp_size = get_parallel().tp_size
```

### PR #42002 - [Spec] Fix Qwen3.5 text model EAGLE3/DFLASH aux-layer capture

- Link: https://github.com/sgl-project/sglang/pull/42002
- Status/date: merged / 2026-10-02
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_text.py`; associated commits `0098b9d29d5b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +11/-10, 35 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_text.py` modified +11/-10 (21 lines); hunks: -127,6 +127,17 @@ def set_dflash_layers_to_capture(self, layer_ids: list[int]...; -146,16 +157,6 @@ def set_embed_and_head(self, embed, head):; symbols: set_dflash_layers_to_capture, set_eagle3_layers_to_capture, get_embed_and_head, set_embed_and_head, touching `set_dflash_layers_to_capture, set_eagle3_layers_to_capture, get_embed_and_head`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_text.py` modified +11/-10 (21 lines); hunks: -127,6 +127,17 @@ def set_dflash_layers_to_capture(self, layer_ids: list[int]...; -146,16 +157,6 @@ def set_embed_and_head(self, embed, head):; symbols: set_dflash_layers_to_capture, set_eagle3_layers_to_capture, get_embed_and_head, set_embed_and_head
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -127,6 +127,17 @@ def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
+    def set_eagle3_layers_to_capture(self, layer_ids: Optional[list[int]] = None):
+        if not self.pp_group.is_last_rank:
+            return
+        self.capture_aux_hidden_states = True
+        if layer_ids is None:
+            num_layers = len(self.model.layers)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_text.py` modified +11/-10
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_text.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42183 - [Feature] Serve pplx-decider decision checkpoints on /v1/systemone

- Link: https://github.com/sgl-project/sglang/pull/42183
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `482b062d282b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 14 files, +740/-46, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +30/-0 (30 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +30/-0 (30 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +30/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42301 - [Refactor] Let stage boundaries complete every stage-output sum

- Link: https://github.com/sgl-project/sglang/pull/42301
- Status/date: merged / 2026-10-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `b157d548bb3a`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 63 files, +617/-524, 2868 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +10/-0 (10 lines); hunks: -1041,6 +1041,9 @@ def forward(; -1073,6 +1076,7 @@ def __init__(; symbols: forward, Qwen3_5LinearDecoderLayer, __init__, touching `forward, Qwen3_5LinearDecoderLayer, __init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +10/-0 (10 lines); hunks: -1041,6 +1041,9 @@ def forward(; -1073,6 +1076,7 @@ def __init__(; symbols: forward, Qwen3_5LinearDecoderLayer, __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1041,6 +1041,9 @@ def forward(
+    # True in a subclass built without stage boundaries.
+    _ffn_sums_itself = False
@@ -1073,6 +1076,7 @@ def __init__(
+                reduce_results=self._ffn_sums_itself,
@@ -1084,6 +1088,7 @@ def __init__(
+                reduce_results=self._ffn_sums_itself,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +10/-0
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42478 - [Refactor] Build the Qwen4 experimental decoders from stage boundaries

- Link: https://github.com/sgl-project/sglang/pull/42478
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `f07c1a398efd`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 10 files, +857/-307, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +64/-58 (122 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +64/-58 (122 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +64/-58
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- Link: https://github.com/sgl-project/sglang/pull/42481
- Status/date: merged / 2026-10-04
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `1f299e9f2f34`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 96 files, +1848/-1293, 5539 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-20 (23 lines); hunks: -54,9 +54,9; -447,7 +447,6 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-20 (23 lines); hunks: -54,9 +54,9; -447,7 +447,6 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -54,9 +54,9 @@
+    append_stages,
-    make_stages,
@@ -447,7 +447,6 @@ def __init__(
-            device=torch.get_device_module().current_device(),
@@ -1078,7 +1077,6 @@ def __init__(
-            is_previous_layer_sparse = True
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-20
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42587 - [Refactor] Select parallel groups for remaining model projections

- Link: https://github.com/sgl-project/sglang/pull/42587
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `267e34516cae`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 35 files, +2598/-275, 3931 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +20/-24 (44 lines); hunks: -72,9 +72,12; -341,8 +344,7 @@ def __init__(; symbols: __init__, create_qkvz_proj, create_ba_proj, touching `__init__, create_qkvz_proj, create_ba_proj`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +20/-24 (44 lines); hunks: -72,9 +72,12; -341,8 +344,7 @@ def __init__(; symbols: __init__, create_qkvz_proj, create_ba_proj
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -72,9 +72,12 @@
+    LinearParallelGroup,
+    ReplicatedParallelGroup,
+    resolve_linear_parallel_group,
@@ -341,8 +344,7 @@ def __init__(
-            tp_rank=self.attn_tp_rank,
-            tp_size=self.attn_tp_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +20/-24
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42588 - [Refactor] Retain process groups in parallel linear layers

- Link: https://github.com/sgl-project/sglang/pull/42588
- Status/date: merged / 2026-10-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `64c7f65eaccc`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 55 files, +1244/-738, 3897 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +8/-2 (10 lines); hunks: -421,8 +421,14 @@ def __init__(; symbols: __init__, touching `__init__`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +8/-2 (10 lines); hunks: -421,8 +421,14 @@ def __init__(; symbols: __init__
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -421,8 +421,14 @@ def __init__(
-        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
-        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
+        set_weight_attrs(
+            self.A_log,
+            {"weight_loader": sharded_weight_loader(0, parallel_group="attn_tp")},
+        )
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +8/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #42645 - [Feature] Serve pplx-decider-v1.1 and update the pplx-decider cookbooks

- Link: https://github.com/sgl-project/sglang/pull/42645
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `5cb7fb886cdf`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 15 files, +1498/-137, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +7/-1 (8 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +7/-1 (8 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +7/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #41134 - [AMD] Small-M W8A8 FP8 projection GEMM for Qwen3.5 AttnFP8 on gfx950

- Link: https://github.com/sgl-project/sglang/pull/41134
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `33883a5fa3c3`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 9 files, +607/-12, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +40/-1 (41 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +40/-1 (41 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +40/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #39723 - [Qwen3.8 CP 3/4] Collocated prefill CP integration

- Link: https://github.com/sgl-project/sglang/pull/39723
- Status/date: merged / 2026-10-08
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `3d8d44a4a9f5`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 9 files, +123/-12, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +11/-8 (19 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +11/-8 (19 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +11/-8
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43083 - [Docs] Cookbook: AgentX launches for Qwen3.5 / Qwen3.8-Flash-Next; refresh GLM-5.2, DeepSeek-V4, DeepSeek-V4.1

- Link: https://github.com/sgl-project/sglang/pull/43083
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`; associated commits `1fc6b8962c02`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +14703/-1042, 5223 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` added +12051/-0 (12051 lines); `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +15/-38 (53 lines); hunks: -232,6 +232,21 @@ This section provides deployment configurations optimized f...; -1023,44 +1038,6 @@ Max ITL (ms): 1220.68.
- Code diff details:
  - `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` added +12051/-0 (12051 lines)
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +15/-38 (53 lines); hunks: -232,6 +232,21 @@ This section provides deployment configurations optimized f...; -1023,44 +1038,6 @@ Max ITL (ms): 1220.68
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -232,6 +232,21 @@ This section provides deployment configurations optimized for different hardware
+<a id="agentic-long-context-deployment" />
+### 3.3 Agentic Long-Context Deployment
+Agentic workloads, such as coding agents and other multi-turn, tool-using assistants, send long prompts whose prefixes grow and repeat from turn to turn. Serving them well depends
+- **Router.** Each configuration was submitted behind one front door: Dynamo (`dynamo.frontend` with `dynamo.sglang` workers) or SGLang (`sglang.launch_server`, behind `sglang_rou
+- **KV offload.** Choose among these KV cache offloading mechanisms: none (GPU KV only), HiCache (host DRAM), or a Mooncake store attached through the external linker. The Mooncak
+- **Container image.** Run the commands inside the image listed for each configuration. Several are SGLang nightly images, so flag names follow that image.
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` added +12051/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +15/-38
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #42721 - [Model] Support Clef and Clef-Flash decision models on /v1/systemone

- Link: https://github.com/sgl-project/sglang/pull/42721
- Status/date: merged / 2026-10-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `bd2d73daa5af`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 20 files, +1763/-2, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +30/-1 (31 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +30/-1 (31 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +30/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43460 - [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build

- Link: https://github.com/sgl-project/sglang/pull/43460
- Status/date: merged / 2026-10-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `234ccba7f625`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 65 files, +1404/-1072, 4300 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +50/-50 (100 lines); hunks: -69,6 +69,7; -252,6 +253,27 @@ def _layer_fusions(config: Qwen3_5TextConfig, is_nextn: bool):; symbols: _layer_fusions, _qwen3_5_is_moe, _qwen3_5_stage_facts, forward, touching `_layer_fusions, _qwen3_5_is_moe, _qwen3_5_stage_facts`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +50/-50 (100 lines); hunks: -69,6 +69,7; -252,6 +253,27 @@ def _layer_fusions(config: Qwen3_5TextConfig, is_nextn: bool):; symbols: _layer_fusions, _qwen3_5_is_moe, _qwen3_5_stage_facts, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -69,6 +69,7 @@
+    NORM_QUANT_READOUT,
@@ -252,6 +253,27 @@ def _layer_fusions(config: Qwen3_5TextConfig, is_nextn: bool):
+def _qwen3_5_is_moe(config: Qwen3_5TextConfig) -> bool:
+    """Whether the model's layers run sparse MoE blocks rather than dense MLPs:
+    every layer of either kind alike."""
+    return config.model_type in _QWEN3_5_MOE_TEXT_MODEL_TYPES
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +50/-50
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #43037 - [Spec] Allow Qwen3.5 backends to opt into packed target verification

- Link: https://github.com/sgl-project/sglang/pull/43037
- Status/date: merged / 2026-10-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `5678b71b6cca`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +12/-6, 41 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +12/-6 (18 lines); hunks: -976,16 +976,23 @@ def forward(; -1033,11 +1040,10 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +12/-6 (18 lines); hunks: -976,16 +976,23 @@ def forward(; -1033,11 +1040,10 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -976,16 +976,23 @@ def forward(
-        use_fused_decode_proj_conv = (
+        packed_verify = False
+        if forward_batch.forward_mode.is_target_verify():
+            from sglang.srt.model_executor.forward_context import get_attn_backend
+            backend = get_attn_backend()
+            backend = getattr(backend, "linear_attn_backend", backend)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +12/-6
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #29753 - [NPU] [Bugfix] Fix rope sin cos pre-calculation for Qwen3.5 during Pipeline Parallelism

- Link: https://github.com/sgl-project/sglang/pull/29753
- Status/date: merged / 2026-10-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; associated commits `fa66e7d816d7`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 3 files, +99/-3, 154 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +64/-1 (65 lines); hunks: -1,10 +1,17; -99,6 +106,62 @@ def test_mtp_loads_text_target_embedding_for_last_pp_stage(s...; symbols: test_mtp_loads_text_target_embedding_for_last_pp_stage, test_rope_refresh_at_first_attention_layer_of_each_pp_stage, test_rope_refresh_for_draft_ignores_target_pp_split, touching `test_mtp_loads_text_target_embedding_for_last_pp_stage, test_rope_refresh_at_first_attention_layer_of_each_pp_stage, test_rope_refresh_for_draft_ignores_target_pp_split`; `python/sglang/srt/models/qwen3_5.py` modified +30/-2 (32 lines); hunks: -45,6 +45,7; -1227,6 +1228,31 @@ def forward(; symbols: forward, _refreshes_rope_cos_sin, Qwen3_5AttentionDecoderLayer, __init__, touching `forward, _refreshes_rope_cos_sin, Qwen3_5AttentionDecoderLayer`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +64/-1 (65 lines); hunks: -1,10 +1,17; -99,6 +106,62 @@ def test_mtp_loads_text_target_embedding_for_last_pp_stage(s...; symbols: test_mtp_loads_text_target_embedding_for_last_pp_stage, test_rope_refresh_at_first_attention_layer_of_each_pp_stage, test_rope_refresh_for_draft_ignores_target_pp_split
  - `python/sglang/srt/models/qwen3_5.py` modified +30/-2 (32 lines); hunks: -45,6 +45,7; -1227,6 +1228,31 @@ def forward(; symbols: forward, _refreshes_rope_cos_sin, Qwen3_5AttentionDecoderLayer, __init__
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_pipeline_parallel.py
@@ -1,10 +1,17 @@
+import os
+from unittest.mock import patch
+from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
+from sglang.srt.distributed import get_pp_indices
-from sglang.srt.models.qwen3_5 import Qwen3_5MoeForConditionalGeneration
+from sglang.srt.models.qwen3_5 import (
diff -- python/sglang/srt/models/qwen3_5.py
@@ -45,6 +45,7 @@
+from sglang.srt.distributed import get_pp_indices
@@ -1227,6 +1228,31 @@ def forward(
+def _refreshes_rope_cos_sin(
+    config: Qwen3_5TextConfig, layer_id: int, is_nextn: bool
+) -> bool:
+    """rotary_emb is shared by all layers, so its per-forward cos/sin is refreshed
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +64/-1
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +30/-2
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44712 - [Doc] cookbook: Refresh SemiAnalysis AgentX launches for Qwen3.5 and DeepSeek-V4.1-Flash GB300

- Link: https://github.com/sgl-project/sglang/pull/44712
- Status/date: merged / 2026-10-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`; associated commits `5e240a200dd0`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 6 files, +827/-1423, 3401 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +564/-1131 (1695 lines); hunks: -1,37 +1,22; -177,13 +162,13 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +564/-1131 (1695 lines); hunks: -1,37 +1,22; -177,13 +162,13 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.5.jsx
@@ -1,37 +1,22 @@
-// (SemiAnalysisAI/InferenceX main@c08eb51d3bd5 plus open PRs #4094, #4111, #4112, #4141, #4146), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@12dbddac599f plus open PRs #4033, #4162), with SA-specific settings removed.
- "generatedOn": "2026-10-15",
+ "generatedOn": "2026-10-16",
-  "main": "c08eb51d3bd536ae3aac8d9b1843b363411611ff",
+  "main": "12dbddac599f461400aa6a5542d29bc6e40a497c",
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +564/-1131
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #34535 - [Fix] hybrid-SSM: DP attention failures at low concurrency

- Link: https://github.com/sgl-project/sglang/pull/34535
- Status/date: merged / 2026-10-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `33dd8f6a2eee`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 16 files, +234/-21, 454 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-1 (5 lines); hunks: -1029,8 +1029,11 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-1 (5 lines); hunks: -1029,8 +1029,11 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1029,8 +1029,11 @@ def forward(
+            # The strided views feed only prefill GDN; DP-relabeled decode rows
+            # run the decode kernels, so pick the layout from the logical mode.
-                _is_cuda and forward_batch.forward_mode.is_extend_without_speculative()
+                _is_cuda
+                and forward_batch.logical_forward_mode.is_extend_without_speculative()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #32745 - [Fix] [NPU] qwen3.5: Fix dense serving on Ascend 950

- Link: https://github.com/sgl-project/sglang/pull/32745
- Status/date: merged / 2026-10-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `844d2b5decf6`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 9 files, +501/-29, 662 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +31/-5 (36 lines); hunks: -347,6 +347,9 @@ def _select_fused_ar_input_for_linear(hidden_states, linear:...; -1538,6 +1541,31 @@ def forward_prepare_fused_gate(self, positions, hidden_st...; symbols: _select_fused_ar_input_for_linear, forward_prepare_fused_gate, forward_prepare_npu_prefill, forward_prepare_npu, touching `_select_fused_ar_input_for_linear, forward_prepare_fused_gate, forward_prepare_npu_prefill`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +31/-5 (36 lines); hunks: -347,6 +347,9 @@ def _select_fused_ar_input_for_linear(hidden_states, linear:...; -1538,6 +1541,31 @@ def forward_prepare_fused_gate(self, positions, hidden_st...; symbols: _select_fused_ar_input_for_linear, forward_prepare_fused_gate, forward_prepare_npu_prefill, forward_prepare_npu
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -347,6 +347,9 @@ def _select_fused_ar_input_for_linear(hidden_states, linear: nn.Module):
+    from sgl_kernel_npu.norm.split_qkv_rmsnorm_mrope import (
+        triton_split_qkv_rmsnorm_mrope,
+    )
@@ -1538,6 +1541,31 @@ def forward_prepare_fused_gate(self, positions, hidden_states):
+    def forward_prepare_npu_prefill(self, positions, hidden_states):
+        rotary_emb = self.rotary_emb
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +31/-5
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #46017 - [Doc] cookbook: Qwen3.5 MI355X FP8 agentic uses HiCache write_through on the v0.5.22 image

- Link: https://github.com/sgl-project/sglang/pull/46017
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `69f830756e59`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +4/-4, 31 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3 (6 lines); hunks: -103,10 +103,10 @@ uv pip install --prerelease=allow 'git+https://github.com/...; -127,7 +127,7 @@ This section provides deployment configurations optimized fo...; `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +1/-1 (2 lines); hunks: -578,7 +578,7 @@ export const Qwen35Deployment = () => {.
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3 (6 lines); hunks: -103,10 +103,10 @@ uv pip install --prerelease=allow 'git+https://github.com/...; -127,7 +127,7 @@ This section provides deployment configurations optimized fo...
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +1/-1 (2 lines); hunks: -578,7 +578,7 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -103,10 +103,10 @@ uv pip install --prerelease=allow 'git+https://github.com/sgl-project/sglang.git
-docker pull lmsysorg/sglang-rocm:v0.5.15.post1-rocm720-mi30x-20260715
+docker pull lmsysorg/sglang-rocm:v0.5.22-rocm720-mi30x-20261020
-docker pull lmsysorg/sglang-rocm:v0.5.20-rocm720-mi35x-20260927
+docker pull lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020
@@ -127,7 +127,7 @@ This section provides deployment configurations optimized for different hardware
-- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -578,7 +578,7 @@ export const Qwen35Deployment = () => {
-      cmd += ' \\\n  --hicache-write-policy write_through_selective';
+      cmd += ' \\\n  --hicache-write-policy write_through';
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +3/-3; `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #46032 - [Doc] cookbook: Qwen3.5 MI355X FP8 agentic adds scheduler/tokenizer tuning from the InferenceX recipe

- Link: https://github.com/sgl-project/sglang/pull/46032
- Status/date: merged / 2026-10-23
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `f967418a35cf`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +9/-1, 24 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +8/-0 (8 lines); hunks: -582,6 +582,14 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +8/-0 (8 lines); hunks: -582,6 +582,14 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1 (2 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -582,6 +582,14 @@ export const Qwen35Deployment = () => {
+      // Scheduler / tokenizer tuning from the same recipe: larger prefill chunks,
+      // coarser scheduler polling and token streaming, and parallel tokenization
+      // so 256k-token warmups stay within client timeouts.
+      cmd += ' \\\n  --chunked-prefill-size 16384';
+      cmd += ' \\\n  --max-prefill-tokens 16384';
+      cmd += ' \\\n  --scheduler-recv-interval 60';
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -127,7 +127,7 @@ This section provides deployment configurations optimized for different hardware
-- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
+- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +8/-0; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +1/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #43839 - [Perf] [AMD] qwen3_5: Quantize the BF16 GDN projections to MXFP4 online

- Link: https://github.com/sgl-project/sglang/pull/43839
- Status/date: merged / 2026-10-27
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_online_mxfp4.py`; associated commits `3145c7ae6650`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 5 files, +187/-1, 249 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +32/-0 (32 lines); hunks: -184,6 +184,11; -528,6 +533,22 @@ def __init__(; symbols: __init__, _override_weight_loader, get_input_embeddings, prepare_before_cuda_graph_capture, touching `__init__, _override_weight_loader, get_input_embeddings`; `test/registered/amd/test_qwen35_gdn_online_mxfp4.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: TestQwen35GdnOnlineMxfp4, test_matches_dequantized_reference, touching `TestQwen35GdnOnlineMxfp4, test_matches_dequantized_reference`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +32/-0 (32 lines); hunks: -184,6 +184,11; -528,6 +533,22 @@ def __init__(; symbols: __init__, _override_weight_loader, get_input_embeddings, prepare_before_cuda_graph_capture
  - `test/registered/amd/test_qwen35_gdn_online_mxfp4.py` added +62/-0 (62 lines); hunks: -0,0 +1,62; symbols: TestQwen35GdnOnlineMxfp4, test_matches_dequantized_reference
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -184,6 +184,11 @@
+_gdn_online_mxfp4 = (
+    ("in_proj_qkvz", "out_proj")
+    if envs.SGLANG_ROCM_GDN_ONLINE_MXFP4.get() and _use_aiter and _is_gfx95
+    else ()
+)
@@ -528,6 +533,22 @@ def __init__(
diff -- test/registered/amd/test_qwen35_gdn_online_mxfp4.py
@@ -0,0 +1,62 @@
+"""ROCm coverage for the online MXFP4 Qwen3.5/3.8 GDN projections."""
+import itertools
+import unittest
+import torch
+from sglang.srt.utils import is_gfx95_supported
+from sglang.test.ci.ci_register import register_amd_ci
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +32/-0
  - tests: `test/registered/amd/test_qwen35_gdn_online_mxfp4.py` added +62/-0
- Risk and verification: The selected diff files include tests in `test/registered/amd/test_qwen35_gdn_online_mxfp4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #46757 - [Doc] [AMD] cookbook: Add the Qwen3.5 MI355X FP8 agentic recipe covering the GPU-resident and HiCache bands

- Link: https://github.com/sgl-project/sglang/pull/46757
- Status/date: merged / 2026-10-28
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; associated commits `45252c64ca85`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +81/-2, 104 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +81/-2 (83 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo...; -227,7 +227,7 @@ This section provides deployment configurations optimized fo....
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +81/-2 (83 lines); hunks: -127,7 +127,7 @@ This section provides deployment configurations optimized fo...; -227,7 +227,7 @@ This section provides deployment configurations optimized fo...
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -127,7 +127,7 @@ This section provides deployment configurations optimized for different hardware
-- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
+- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
@@ -227,7 +227,7 @@ This section provides deployment configurations optimized for different hardware
-**FP8 KV Cache**: `--kv-cache-dtype fp8_e4m3` quantizes the KV cache to FP8 at runtime. Since these FP8 model checkpoints do not include pre-calibrated KV cache scaling factors, S
+**FP8 KV Cache**: `--kv-cache-dtype fp8_e4m3` quantizes the KV cache to FP8 at runtime. Since these FP8 model checkpoints do not include pre-calibrated KV cache scaling factors, S
@@ -247,6 +247,85 @@ import { agentx } from "/src/snippets/agentx/Qwen/qwen3.5.jsx";
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +81/-2
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #44302 - [Perf] [AMD] Qwen3.8: Enable fused GDN packing for ratio-3 heads

- Link: https://github.com/sgl-project/sglang/pull/44302
- Status/date: merged / 2026-10-30
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `5035bc97fbc6`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +3/-3, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-3
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47990 - [Refactor] imports: Import names from where they are defined; remove re-export shims

- Link: https://github.com/sgl-project/sglang/pull/47990
- Status/date: merged / 2026-11-03
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_397b.mdx`, `python/sglang/srt/models/qwen3_5.py`; associated commits `5bffd7427425`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 648 files, +1559/-3192, 13111 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -154,7 +154,7; `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_397b.mdx` modified +10/-10 (20 lines); hunks: -129,7 +129,7 @@ python3 -m sglang.launch_server \; -238,7 +238,7 @@ python3 -m sglang.launch_server \; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +4/-4 (8 lines); hunks: -1010,7 +1010,7 @@ SGLANG_USE_CUDA_IPC_TRANSPORT=1 python -m sglang.launch_se...; -1065,7 +1065,7 @@ Max ITL (ms): 58.03.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -154,7 +154,7
  - `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_397b.mdx` modified +10/-10 (20 lines); hunks: -129,7 +129,7 @@ python3 -m sglang.launch_server \; -238,7 +238,7 @@ python3 -m sglang.launch_server \
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +4/-4 (8 lines); hunks: -1010,7 +1010,7 @@ SGLANG_USE_CUDA_IPC_TRANSPORT=1 python -m sglang.launch_se...; -1065,7 +1065,7 @@ Max ITL (ms): 58.03
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -154,7 +154,7 @@
-from sglang.srt.utils.hf_transformers_utils import get_processor, get_rope_config
+from sglang.srt.utils.hf_transformers import get_processor, get_rope_config
diff -- docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_397b.mdx
@@ -129,7 +129,7 @@ python3 -m sglang.launch_server \
-python -m sglang.bench_serving \
+python -m sglang.benchmark.serving \
@@ -238,7 +238,7 @@ python3 -m sglang.launch_server \
-python -m sglang.bench_serving \
+python -m sglang.benchmark.serving \
@@ -353,7 +353,7 @@ We tested it based on the `generated-shared-prefix` dataset with 90% cache hit (
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -1010,7 +1010,7 @@ SGLANG_USE_CUDA_IPC_TRANSPORT=1 python -m sglang.launch_server \
-python3 -m sglang.bench_serving \
+python3 -m sglang.benchmark.serving \
@@ -1065,7 +1065,7 @@ Max ITL (ms):                            58.03
-python3 -m sglang.bench_serving \
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-1
  - docs: `docs/docs/hardware-platforms/ascend-npus/model-deployment/best-practices/qwen3_5_397b.mdx` modified +10/-10; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +4/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44491 - [Perf] qwen3: Fuse SiLU*mul with the NVFP4 quantization of down_proj in Qwen2MLP

- Link: https://github.com/sgl-project/sglang/pull/44491
- Status/date: merged / 2026-11-05
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`; associated commits `f85fef81a8a9`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 7 files, +205/-63, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` modified +93/-2 (95 lines); `python/sglang/srt/models/qwen3_5.py` modified +2/-29 (31 lines).
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` modified +93/-2 (95 lines)
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-29 (31 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` modified +93/-2
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-29
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48758 - [Refactor] utils: Move domain-dependent modules out of `srt.utils`

- Link: https://github.com/sgl-project/sglang/pull/48758
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `93cfea6b12a9`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 185 files, +355/-380, 2976 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -48,6 +48,7; -154,7 +155,6.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -48,6 +48,7; -154,7 +155,6
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -48,6 +48,7 @@
+from sglang.srt.hf_transformers import get_processor, get_rope_config
@@ -154,7 +155,6 @@
-from sglang.srt.utils.hf_transformers import get_processor, get_rope_config
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- Link: https://github.com/sgl-project/sglang/pull/48781
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py`, `test/registered/e2e/models/test_qwen35_9b_nvfp4_kv_cache_sm100.py`; associated commits `6b13469f91d6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 586 files, +6036/-5598, 13352 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +2/-3 (5 lines); hunks: -103,6 +103,8; -142,7 +144,6; `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-1 (3 lines); hunks: -29,6 +29,7; -39,7 +40,7; `python/sglang/srt/models/qwen3_5_text.py` modified +2/-1 (3 lines); hunks: -27,14 +27,15; `test/registered/e2e/models/test_qwen35_9b_nvfp4_kv_cache_sm100.py` modified +1/-1 (2 lines); hunks: -2,7 +2,7.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-3 (5 lines); hunks: -103,6 +103,8; -142,7 +144,6
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-1 (3 lines); hunks: -29,6 +29,7; -39,7 +40,7
  - `python/sglang/srt/models/qwen3_5_text.py` modified +2/-1 (3 lines); hunks: -27,14 +27,15
  - `test/registered/e2e/models/test_qwen35_9b_nvfp4_kv_cache_sm100.py` modified +1/-1 (2 lines); hunks: -2,7 +2,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -103,6 +103,8 @@
+from sglang.srt.layers.utils.common import add_prefix, set_weight_attrs
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -142,7 +144,6 @@
-    add_prefix,
@@ -151,8 +152,6 @@
-    make_pp_layers,
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -29,6 +29,7 @@
+from sglang.srt.layers.utils.common import add_prefix
@@ -39,7 +40,7 @@
-from sglang.srt.utils import add_prefix, get_bool_env_var, is_hip, is_npu
+from sglang.srt.utils import get_bool_env_var, is_hip, is_npu
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -27,14 +27,15 @@
+from sglang.srt.layers.utils.common import add_prefix
-from sglang.srt.utils import LazyValue, add_prefix
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-3; `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-1; `python/sglang/srt/models/qwen3_5_text.py` modified +2/-1
  - tests: `test/registered/e2e/models/test_qwen35_9b_nvfp4_kv_cache_sm100.py` modified +1/-1
- Risk and verification: The selected diff files include tests in `test/registered/e2e/models/test_qwen35_9b_nvfp4_kv_cache_sm100.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48399 - [Refactor] env: Dispatch on the GPU architecture instead of env vars that restate it

- Link: https://github.com/sgl-project/sglang/pull/48399
- Status/date: merged / 2026-11-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `27bc1a0615b6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 111 files, +494/-717, 3440 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -293,7 +293,7 @@ def _linear_accepts_fp8_tuple(linear: nn.Module) -> bool:; symbols: _linear_accepts_fp8_tuple, _fp8_tuple_input, touching `_linear_accepts_fp8_tuple, _fp8_tuple_input`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-1 (2 lines); hunks: -293,7 +293,7 @@ def _linear_accepts_fp8_tuple(linear: nn.Module) -> bool:; symbols: _linear_accepts_fp8_tuple, _fp8_tuple_input
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -293,7 +293,7 @@ def _linear_accepts_fp8_tuple(linear: nn.Module) -> bool:
-    """Whether the producer hands ``linear`` a per-token FP8 (q, scale) pair (SGLANG_ROCM_SMALLM_FP8_PROJ)."""
+    """Whether the producer hands ``linear`` a per-token FP8 (q, scale) pair for the gfx950 small-M FP8 GEMM."""
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47695 - [Feat] [AMD] quark: Quark int4 W4A16 on ROCm, and gfx1151 kernels for Strix Halo decode and prefill

- Link: https://github.com/sgl-project/sglang/pull/47695
- Status/date: merged / 2026-11-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `92b1d7be5fbd`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 20 files, +2320/-33, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +15/-2 (17 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +15/-2 (17 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +15/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #47899 - [Fix] qwen3.5: Keep CPU-offloaded GDN input projections separate

- Link: https://github.com/sgl-project/sglang/pull/47899
- Status/date: merged / 2026-11-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`; associated commits `d18e36cb8204`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 3 files, +59/-1, 81 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-0 (4 lines); hunks: -718,6 +718,10 @@ def finalize_fused_in_proj(self) -> None:; symbols: finalize_fused_in_proj, touching `finalize_fused_in_proj`; `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +3/-1 (4 lines); hunks: -98,7 +98,9 @@ def _scope_gdn(model_type):; symbols: _scope_gdn, linear, touching `_scope_gdn, linear`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-0 (4 lines); hunks: -718,6 +718,10 @@ def finalize_fused_in_proj(self) -> None:; symbols: finalize_fused_in_proj
  - `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +3/-1 (4 lines); hunks: -98,7 +98,9 @@ def _scope_gdn(model_type):; symbols: _scope_gdn, linear
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -718,6 +718,10 @@ def finalize_fused_in_proj(self) -> None:
+        if qkvz.weight.device.type == "cpu" or ba.weight.device.type == "cpu":
+            # CPU offload stages registered parameters, but this derived cache
+            # would remain on the host. Keep the separate-projection path.
+            return
diff -- test/registered/amd/test_qwen35_gdn_packed_in_proj.py
@@ -98,7 +98,9 @@ def _scope_gdn(model_type):
-                    torch.arange(rows * 4, dtype=torch.bfloat16).reshape(rows, 4),
+                    torch.arange(rows * 4, dtype=torch.bfloat16, device="cuda").reshape(
+                        rows, 4
+                    ),
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-0
  - tests: `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +3/-1
- Risk and verification: The selected diff files include tests in `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #48126 - [Feat] [NPU] attention: Support Modelslim GQA mxfp8 kvcache for 950 NPU

- Link: https://github.com/sgl-project/sglang/pull/48126
- Status/date: merged / 2026-11-10
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `5f7f971d3f59`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 19 files, +865/-48, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +23/-0 (23 lines); `python/sglang/srt/models/qwen3_5_mtp.py` modified +8/-1 (9 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +23/-0 (23 lines)
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +8/-1 (9 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +23/-0; `python/sglang/srt/models/qwen3_5_mtp.py` modified +8/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49534 - [CI] [AMD] nightly-benchmark: Run InferenceX's AgentX Qwen3.5 MXFP4 MTP curve on MI35x

- Link: https://github.com/sgl-project/sglang/pull/49534
- Status/date: merged / 2026-11-11
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py`; associated commits `8d5712689432`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +618/-391, 1089 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: TestQwen35MXFP4AgentXMI35x, test_agentx_point, touching `TestQwen35MXFP4AgentXMI35x, test_agentx_point`.
- Code diff details:
  - `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py` added +38/-0 (38 lines); hunks: -0,0 +1,38; symbols: TestQwen35MXFP4AgentXMI35x, test_agentx_point
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py
@@ -0,0 +1,38 @@
+"""MI35x InferenceX AgentX curve for Qwen3.5-397B-A17B MXFP4 with EAGLE MTP,
+one point per run.
+Runs the point AGENTX_POINT (``tp2-c1``, ``tp2-c16``, ...) of InferenceX's
+``qwen3.5-fp4-mi355x-sglang-agentic-mtp`` row against this checkout; see
+``sglang.test.agentx_common``. From c16 the row offloads KV to host DRAM with
+HiCache. InferenceX runs this row on rocm720 and the nightly on rocm10, so its
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py` added +38/-0
- Risk and verification: The selected diff files include tests in `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_agentx_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #44017 - [Feat] [XPU] GDN: support speculative decoding

- Link: https://github.com/sgl-project/sglang/pull/44017
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py`, `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b_spec_decode.py`; associated commits `46dc69747c72`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 12 files, +786/-233, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-44 (45 lines); `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b_spec_decode.py` added +107/-0 (107 lines); `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` modified +6/-12 (18 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-44 (45 lines)
  - `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b_spec_decode.py` added +107/-0 (107 lines)
  - `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` modified +6/-12 (18 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-44
  - tests: `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b_spec_decode.py` added +107/-0; `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py` modified +6/-12
- Risk and verification: The selected diff files include tests in `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b_spec_decode.py`, `test/registered/xpu/llm_models/test_xpu_qwen3_5_9b.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #49775 - [Fix] mem_cache: Size a fused draft's KV region in the dtype the draft resolves

- Link: https://github.com/sgl-project/sglang/pull/49775
- Status/date: merged / 2026-11-13
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/e2e/models/test_qwen35_fp4_mtp_unified_memory.py`, `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py`; associated commits `bddf8d012658`
- Generated inventory (not a manual audit): GitHub files API, 22 files, +627/-96, 1098 patch lines available.

- `test/registered/unit/models/test_qwen3_5_mtp_quant_config.py` modified +36/-0 (36 lines); hunks: -1,4 +1,6; -65,6 +67,40 @@ def test_non_quark_quant_config_is_untouched(self):; symbols: test_non_quark_quant_config_is_untouched, test_the_loader_reads_the_quant_config_the_mtp_keeps, test_mtp_reuses_target_packed_modules_mapping
- `python/sglang/srt/models/qwen3_5_mtp.py` modified +5/-2 (7 lines); hunks: -102,6 +102,10 @@ class Qwen3_5ForCausalLMMTP(nn.Module):; -116,6 +120,7 @@ def __init__(; symbols: Qwen3_5ForCausalLMMTP, own_quant_config, shared_experts_fusion_disable_reason, __init__
- `test/registered/e2e/models/test_qwen35_fp4_mtp_unified_memory.py` modified +0/-4 (4 lines); hunks: -36,10 +36,6 @@ def setUpClass(cls):; symbols: setUpClass

```diff
diff -- test/registered/unit/models/test_qwen3_5_mtp_quant_config.py
@@ -1,4 +1,6 @@
+from types import SimpleNamespace
+from unittest.mock import patch
@@ -65,6 +67,40 @@ def test_non_quark_quant_config_is_untouched(self):
+    def test_the_loader_reads_the_quant_config_the_mtp_keeps(self):
+        """Before the draft is built, the loader answers with the quant config
+        the MTP head keeps, so its `auto` KV cache dtype can be resolved then:
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -102,6 +102,10 @@ class Qwen3_5ForCausalLMMTP(nn.Module):
+    @staticmethod
+    def own_quant_config(hf_config, quant_config):
+        return _mtp_quant_config(quant_config)
@@ -116,6 +120,7 @@ def __init__(
+        quant_config = self.own_quant_config(config, quant_config)
@@ -124,8 +129,6 @@ def __init__(
diff -- test/registered/e2e/models/test_qwen35_fp4_mtp_unified_memory.py
@@ -36,10 +36,6 @@ def setUpClass(cls):
```

### PR #34353 - [Fix] [NPU] modelslime: Fix NEXTN startup and mamba scatter UB overflow

- Link: https://github.com/sgl-project/sglang/pull/34353
- Status/date: merged / 2026-11-14
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `ac939dfaa8dc`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +147/-0, 203 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +18/-0 (18 lines); hunks: -92,6 +92,24 @@ def _mtp_quant_config(quant_config):; symbols: _mtp_quant_config

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -92,6 +92,24 @@ def _mtp_quant_config(quant_config):
+    # ModelSlim (NPU) ships the MTP module of an otherwise-quantized checkpoint
+    # in bf16: every `mtp.*` entry in quant_model_description.json is "FLOAT".
+    # Drop the quant config so the whole draft model -- not just the layers that
+    # individually fall back -- takes the unquantized path, including the bf16
+    # MoE dispatch overrides in Qwen3_5ForCausalLMMTP.forward().
+    if quant_config and quant_config.get_name() == "modelslim":
```

### PR #39741 - [Fix] quantization: Determine Qwen3.5 GDN dense vs. GPTQ init from checkpoint precision and dynamic exclusions (#38854)

- Link: https://github.com/sgl-project/sglang/pull/39741
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py`; associated commits `5a31013d6b30`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 9 files, +1995/-63, 2524 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` added +1201/-0 (1201 lines); hunks: -0,0 +1,1201; symbols: _make_gptq_marlin_config, _make_dummy_loader_module, _DummyModel, __init__, touching `_make_gptq_marlin_config, _make_dummy_loader_module, _DummyModel`; `python/sglang/srt/models/qwen3_5.py` modified +37/-8 (45 lines); hunks: -99,6 +99,7; -548,17 +549,27 @@ def _override_weight_loader(param, loader):; symbols: _override_weight_loader, _bind_packed_weight_loaders, _get_split_sizes_for_param, touching `_override_weight_loader, _bind_packed_weight_loaders, _get_split_sizes_for_param`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` added +1201/-0 (1201 lines); hunks: -0,0 +1,1201; symbols: _make_gptq_marlin_config, _make_dummy_loader_module, _DummyModel, __init__
  - `python/sglang/srt/models/qwen3_5.py` modified +37/-8 (45 lines); hunks: -99,6 +99,7; -548,17 +549,27 @@ def _override_weight_loader(param, loader):; symbols: _override_weight_loader, _bind_packed_weight_loaders, _get_split_sizes_for_param
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py
@@ -0,0 +1,1201 @@
+import json
+import tempfile
+import unittest
+from copy import deepcopy
+from fractions import Fraction
+from pathlib import Path
diff -- python/sglang/srt/models/qwen3_5.py
@@ -99,6 +99,7 @@
+from sglang.srt.layers.quantization.utils import validate_quant_param_compatibility
@@ -548,17 +549,27 @@ def _override_weight_loader(param, loader):
-    def _bind_packed_weight_loaders(self, module):
+    @classmethod
+    def _bind_packed_weight_loaders(cls, module):
-        for attr_name in ("weight", "weight_scale_inv", "weight_scale", "input_scale"):
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` added +1201/-0
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +37/-8
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50402 - [Doc] [AMD] cookbook: Add the Qwen3.5 MI300X FP8 agentic recipe

- Link: https://github.com/sgl-project/sglang/pull/50402
- Status/date: merged / 2026-11-16
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; associated commits `a75b6bffe90e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +52/-1, 67 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +52/-1 (53 lines); hunks: -227,7 +227,7 @@ This section provides deployment configurations optimized fo...; -326,6 +326,57 @@ A few notes on the command:.
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +52/-1 (53 lines); hunks: -227,7 +227,7 @@ This section provides deployment configurations optimized fo...; -326,6 +326,57 @@ A few notes on the command:
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -227,7 +227,7 @@ This section provides deployment configurations optimized for different hardware
-**FP8 KV Cache**: `--kv-cache-dtype fp8_e4m3` quantizes the KV cache to FP8 at runtime. Since these FP8 model checkpoints do not include pre-calibrated KV cache scaling factors, S
+**FP8 KV Cache**: `--kv-cache-dtype fp8_e4m3` quantizes the KV cache to FP8 at runtime. Since these FP8 model checkpoints do not include pre-calibrated KV cache scaling factors, S
@@ -326,6 +326,57 @@ A few notes on the command:
+#### 3.3.2 Agentic Long-Context on MI300X (FP8, MTP)
+Agentic replay on MI300X serves `Qwen/Qwen3.5-397B-A17B-FP8` with MTP on eight GPUs (TP8), benchmarked on the `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi30x-20261109` image. Concurren
+The braced values in the command follow concurrency. **Max running** is `--max-running-requests`, and **Graph max batch** is `--cuda-graph-max-bs-decode`:
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +52/-1
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #41683 - [Perf] [AMD] qwen3_5: use strided GDN prefill projection views on HIP

- Link: https://github.com/sgl-project/sglang/pull/41683
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `f549aa8b7b92`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +8/-5, 43 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +4/-4 (8 lines); hunks: -199,7 +199,8; -1024,9 +1025,8 @@ def forward(; symbols: forward, touching `forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +4/-4 (8 lines); hunks: -199,7 +199,8; -1024,9 +1025,8 @@ def forward(; symbols: forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -199,7 +199,8 @@
-# tuple so their control flow is unchanged.
+# tuple so their control flow is unchanged. Plain extend batches skip the fused
+# kernel on both CUDA and HIP and use qwen3_5_gdn_prefill_projection_views.
@@ -1024,9 +1025,8 @@ def forward(
-                _is_cuda
-                and forward_batch.logical_forward_mode.is_extend_without_speculative()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +4/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51152 - [Doc] [AMD] cookbook: Qwen3.5 MI355X FP8 agentic sets SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 on the v0.5.23 image

- Link: https://github.com/sgl-project/sglang/pull/51152
- Status/date: merged / 2026-11-18
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `9d3c71cbbe0e`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +11/-4, 57 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +6/-4 (10 lines); hunks: -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest; -127,7 +127,7 @@ This section provides deployment configurations optimized fo...; `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-0 (5 lines); hunks: -538,6 +538,11 @@ export const Qwen35Deployment = () => {.
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +6/-4 (10 lines); hunks: -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest; -127,7 +127,7 @@ This section provides deployment configurations optimized fo...
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-0 (5 lines); hunks: -538,6 +538,11 @@ export const Qwen35Deployment = () => {
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -106,7 +106,7 @@ docker pull lmsysorg/sglang:latest
-docker pull lmsysorg/sglang-rocm:v0.5.22-rocm720-mi35x-20261020
+docker pull lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261109
@@ -127,7 +127,7 @@ This section provides deployment configurations optimized for different hardware
-- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
+- **KV cache offloading (397B FP8 on MI355X):** A separate recipe from the MXFP4 one above, for long-context agentic serving of the FP8 checkpoint. Selecting **Host DRAM (HiCache)
@@ -249,7 +249,7 @@ import { agentx } from "/src/snippets/agentx/Qwen/qwen3.5.jsx";
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -538,6 +538,11 @@ export const Qwen35Deployment = () => {
+      // 397B FP8 HiCache agentic recipe: aiter scales an explicit --mem-fraction-static
+      // by 0.85 above 8k context; honor the 0.8 below as-is (KV pool +45%).
+      if (model === '397b' && hardware === 'mi355x' && quantization === 'fp8' && kvOffload === 'hicache') {
+        amdEnv += "SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1 \\\n";
+      }
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +6/-4; `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +5/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #49790 - [Fix] [NPU] qwen3_5_mtp: adapt mtp.fc quantization as ReplicatedLinear

- Link: https://github.com/sgl-project/sglang/pull/49790
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `2886093fa9b6`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +14/-2, 44 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-2 (16 lines); hunks: -27,6 +27,7; -151,7 +152,6 @@ def __init__(; symbols: __init__, forward, touching `__init__, forward`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-2 (16 lines); hunks: -27,6 +27,7; -151,7 +152,6 @@ def __init__(; symbols: __init__, forward
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -27,6 +27,7 @@
+from sglang.srt.layers.linear import ReplicatedLinear
@@ -151,7 +152,6 @@ def __init__(
-        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
@@ -166,6 +166,13 @@ def __init__(
+        self.fc = ReplicatedLinear(
+            2 * config.hidden_size,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5_mtp.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #49995 - [Refactor] [NPU] operators: Migrate sgl-kernel-npu calls to public operators entry points

- Link: https://github.com/sgl-project/sglang/pull/49995
- Status/date: merged / 2026-11-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `401d0c792902`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 67 files, +283/-287, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +7/-7 (14 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +7/-7 (14 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +7/-7
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #52609 - [Doc] cookbook: Document FP32 state for Qwen3.5-122B FP8 on two H200s

- Link: https://github.com/sgl-project/sglang/pull/52609
- Status/date: merged / 2026-11-24
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; associated commits `42c1baa1c255`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +18/-0, 22 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +18/-0 (18 lines); hunks: -1218,3 +1218,21 @@ python3 -m sglang.benchmark.serving \.
- Code diff details:
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +18/-0 (18 lines); hunks: -1218,3 +1218,21 @@ python3 -m sglang.benchmark.serving \
- Key code excerpts:

```diff
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -1218,3 +1218,21 @@ python3 -m sglang.benchmark.serving \
+### 5.4 Long text on two H200 GPUs with Qwen3.5-122B-A10B-FP8
+Use this recipe for text-only serving on two 141 GB H200 GPUs (TP2), with speculative decoding disabled. It was tested at 128 concurrent requests with 8192 input tokens before cha
+'''bash
+python3 -m sglang.launch_server \
+  --model-path "$MODEL_PATH" --served-model-name Qwen/Qwen3.5-122B-A10B-FP8 --tp-size 2 \
+  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --tokenizer-worker-num 6 \
```

- Extracted files (not manually reviewed):
  - docs: `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +18/-0
- Risk and verification: The matched documentation or recipe is in `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53253 - [Doc] cookbook: Add Qwen3.5 GB300 PP2 AgentX deployments / 补充 Qwen3.5 GB300 PP2 AgentX 部署

- Link: https://github.com/sgl-project/sglang/pull/53253
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`; associated commits `6387ceafcc0c`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +1388/-132, 1948 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +1371/-129 (1500 lines); hunks: -1,9 +1,9; -42,6 +42,11 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +1371/-129 (1500 lines); hunks: -1,9 +1,9; -42,6 +42,11 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.5.jsx
@@ -1,9 +1,9 @@
-// (SemiAnalysisAI/InferenceX main@ad39ddd246b7 plus open PRs #5065, #5137, #5143, #5186, #5194, #5235, #5236), with SA-specific settings removed.
+// (SemiAnalysisAI/InferenceX main@ad39ddd246b7 plus open PRs #5065, #5137, #5143, #5186, #5194, #5233, #5235, #5236), with SA-specific settings removed.
- "generatedOn": "2026-11-24",
+ "generatedOn": "2026-11-25",
@@ -42,6 +42,11 @@ export const agentx = {
+   },
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +1371/-129
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53280 - [Doc] cookbook: Pin the Qwen3.5 H200 AgentX lanes of InferenceX #5236 to its measured run

- Link: https://github.com/sgl-project/sglang/pull/53280
- Status/date: merged / 2026-11-26
- Trace source: `git log --name-only -- <model-files>` found it through `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`; associated commits `b0f145c8feda`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +34/-45, 160 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +34/-45 (79 lines); hunks: -9,9 +9,9 @@ export const agentx = {; -13512,9 +13512,11 @@ export const agentx = {.
- Code diff details:
  - `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +34/-45 (79 lines); hunks: -9,9 +9,9 @@ export const agentx = {; -13512,9 +13512,11 @@ export const agentx = {
- Key code excerpts:

```diff
diff -- docs/src/snippets/agentx/Qwen/qwen3.5.jsx
@@ -9,9 +9,9 @@ export const agentx = {
-    "run": null,
-    "sha": "4d5230ad975779820c5b22954d55466209a554ea",
-    "status": "in-progress"
+    "run": "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/45715126870",
+    "sha": "d7862e6d04fbee1d07e7ca2a85aead6f504b20e0",
+    "status": "verified-pr"
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/agentx/Qwen/qwen3.5.jsx` modified +34/-45
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/agentx/Qwen/qwen3.5.jsx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #53781 - [CI] hicache: Set Qwen3.5 file-backend page size explicitly

- Link: https://github.com/sgl-project/sglang/pull/53781
- Status/date: merged / 2026-11-28
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/hicache/test_qwen35_hicache.py`; associated commits `7c483341e819`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 1 files, +3/-0, 10 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/hicache/test_qwen35_hicache.py` modified +3/-0 (3 lines); hunks: -56,6 +56,9 @@ def setUpClass(cls):; symbols: setUpClass, touching `setUpClass`.
- Code diff details:
  - `test/registered/hicache/test_qwen35_hicache.py` modified +3/-0 (3 lines); hunks: -56,6 +56,9 @@ def setUpClass(cls):; symbols: setUpClass
- Key code excerpts:

```diff
diff -- test/registered/hicache/test_qwen35_hicache.py
@@ -56,6 +56,9 @@ def setUpClass(cls):
+                # Avoid a separate storage file for every KV token.
+                "--page-size",
+                "128",
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/hicache/test_qwen35_hicache.py` modified +3/-0
- Risk and verification: The selected diff files include tests in `test/registered/hicache/test_qwen35_hicache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #53774 - [Test] hicache: Migrate Qwen3.5 accuracy evaluation to sgl-eval

- Link: https://github.com/sgl-project/sglang/pull/53774
- Status/date: merged / 2026-11-29
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/hicache/test_qwen35_hicache.py`; associated commits `2dfccb84d229`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +9/-9, 49 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/hicache/test_qwen35_hicache.py` modified +5/-7 (12 lines); hunks: -10,10 +10,7; -101,19 +98,20 @@ def _run_gsm8k(self):; symbols: _run_gsm8k, test_gsm8k, touching `_run_gsm8k, test_gsm8k`.
- Code diff details:
  - `test/registered/hicache/test_qwen35_hicache.py` modified +5/-7 (12 lines); hunks: -10,10 +10,7; -101,19 +98,20 @@ def _run_gsm8k(self):; symbols: _run_gsm8k, test_gsm8k
- Key code excerpts:

```diff
diff -- test/registered/hicache/test_qwen35_hicache.py
@@ -10,10 +10,7 @@
-# This eval harness applies the chat_template, which is critical for qwen3.5
-# to get good accuracy on gsm8k
-from sglang.test.run_eval import run_eval
+from sglang.test.sgl_eval_utils import run_sgl_eval
@@ -101,19 +98,20 @@ def _run_gsm8k(self):
-            num_shots=5,
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/hicache/test_qwen35_hicache.py` modified +5/-7
- Risk and verification: The selected diff files include tests in `test/registered/hicache/test_qwen35_hicache.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #50024 - [Perf] [AMD] Qwen3.8-Flash-Next: Pack the FP8 GDN input projections on ROCm

- Link: https://github.com/sgl-project/sglang/pull/50024
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`; associated commits `37c6b4cf167b`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 4 files, +50/-13, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +15/-4 (19 lines); `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` modified +18/-7 (25 lines); `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +12/-2 (14 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +15/-4 (19 lines)
  - `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` modified +18/-7 (25 lines)
  - `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +12/-2 (14 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +15/-4
  - tests: `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py` modified +18/-7; `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +12/-2
- Risk and verification: The selected diff files include tests in `test/registered/amd/test_qwen35_gdn_packed_fp8_in_proj.py`, `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54331 - [Refactor] cleanup: Remove dead code left by recent refactors, with no behavior change

- Link: https://github.com/sgl-project/sglang/pull/54331
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `918b20cc1a62`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 129 files, +31/-1605, 2940 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-4 (5 lines); hunks: -15,7 +15,6; -48,7 +47,7; symbols: _disable_shared_experts_fusion, touching `_disable_shared_experts_fusion`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-4 (5 lines); hunks: -15,7 +15,6; -48,7 +47,7; symbols: _disable_shared_experts_fusion
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -15,7 +15,6 @@
-from functools import lru_cache
@@ -48,7 +47,7 @@
-from sglang.srt.hf_transformers import get_processor, get_rope_config
+from sglang.srt.hf_transformers import get_rope_config
@@ -209,8 +208,6 @@
-cached_get_processor = lru_cache(get_processor)
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-4
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55051 - [Refactor] attention: Resolve linear-attention kernels once per model

- Link: https://github.com/sgl-project/sglang/pull/55051
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `49a73ae3b9a0`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 30 files, +1438/-275, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +0/-2 (2 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +0/-2 (2 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +0/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55052 - [Refactor] moe: Resolve MoE backends and the shared-expert layout once per model

- Link: https://github.com/sgl-project/sglang/pull/55052
- Status/date: merged / 2026-12-03
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `bc223cc43157`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 42 files, +1345/-262, 0 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +2/-2 (4 lines).
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-2 (4 lines)
- Key code excerpts:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #54380 - [CI] [AMD] nightly-benchmark: Add a daily fixed-length serving benchmark for Qwen3.5 on MI35x

- Link: https://github.com/sgl-project/sglang/pull/54380
- Status/date: merged / 2026-12-05
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py`, `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py`; associated commits `4d2b0aea4af1`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 6 files, +826/-0, 848 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: _server_args, TestQwen35FP8FixedLengthBenchMI35x, test_fixed_length_bench, touching `_server_args, TestQwen35FP8FixedLengthBenchMI35x, test_fixed_length_bench`; `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: _server_args, TestQwen35MXFP4FixedLengthBenchMI35x, test_fixed_length_bench, touching `_server_args, TestQwen35MXFP4FixedLengthBenchMI35x, test_fixed_length_bench`.
- Code diff details:
  - `test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: _server_args, TestQwen35FP8FixedLengthBenchMI35x, test_fixed_length_bench
  - `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py` added +81/-0 (81 lines); hunks: -0,0 +1,81; symbols: _server_args, TestQwen35MXFP4FixedLengthBenchMI35x, test_fixed_length_bench
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py
@@ -0,0 +1,88 @@
+"""MI35x fixed-length benchmark for Qwen3.5-397B-A17B FP8 with EAGLE MTP on TP4.
+--max-running-requests is the concurrency, so each concurrency is its own
+server cell (``tp4-c<conc>``) and runs 1K/1K, 8K/1K and 70K/300 on it.
+Concurrency 1 to 8 adds the AMD monokernel, which serves steps of 1 to 8
+running requests. See ``sglang.test.amd.fixed_length_bench_common``.
+Registry: nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench suite
diff -- test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py
@@ -0,0 +1,81 @@
+"""MI35x fixed-length benchmark for Qwen3.5-397B-A17B MXFP4 with EAGLE MTP on TP2.
+--max-running-requests is the concurrency, so each concurrency is its own
+server cell (``tp2-c<conc>``) and runs 1K/1K, 8K/1K and 70K/300 on it. See
+``sglang.test.amd.fixed_length_bench_common``.
+Registry: nightly-perf-test-8-gpu-amd-mi35x-fixed-length-bench suite
+"""
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py` added +88/-0; `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py` added +81/-0
- Risk and verification: The selected diff files include tests in `test/registered/amd/perf/mi35x/test_qwen35_fp8_fixed_length_bench_mi35x.py`, `test/registered/amd/perf/mi35x/test_qwen35_mxfp4_fixed_length_bench_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55790 - [Refactor] qwen: Decide shared-expert fusion once per model

- Link: https://github.com/sgl-project/sglang/pull/55790
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py`, `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; associated commits `436aaf05c23f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 16 files, +893/-179, 1562 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +95/-12 (107 lines); hunks: -1,3 +1,4; -7,10 +8,7; symbols: _make_mtp_weight_loader_stub, _get_num_fused_shared_experts, _load_shared_expert_into_stub, test_mtp_loads_fused_shared_expert_into_the_slot_after_routed, touching `_make_mtp_weight_loader_stub, _get_num_fused_shared_experts, _load_shared_expert_into_stub`; `python/sglang/srt/models/qwen3_5.py` modified +30/-47 (77 lines); hunks: -87,6 +87,7; -122,6 +123,7; symbols: _disable_shared_experts_fusion, _use_mnnvl_cutedsl_fusion, __init__, touching `_disable_shared_experts_fusion, _use_mnnvl_cutedsl_fusion, __init__`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-16 (30 lines); hunks: -31,6 +31,7; -44,13 +45,10; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, own_quant_config, shared_experts_fusion_disable_reason, touching `_mtp_quant_config, Qwen3_5ForCausalLMMTP, own_quant_config`; `python/sglang/srt/models/qwen3_5_text.py` modified +6/-1 (7 lines); hunks: -52,13 +52,18 @@ class Qwen3_5ForCausalLM(nn.Module):; symbols: Qwen3_5ForCausalLM, shared_experts_fusion_disable_reason, num_fusable_shared_experts, __init__, touching `Qwen3_5ForCausalLM, shared_experts_fusion_disable_reason, num_fusable_shared_experts`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +95/-12 (107 lines); hunks: -1,3 +1,4; -7,10 +8,7; symbols: _make_mtp_weight_loader_stub, _get_num_fused_shared_experts, _load_shared_expert_into_stub, test_mtp_loads_fused_shared_expert_into_the_slot_after_routed
  - `python/sglang/srt/models/qwen3_5.py` modified +30/-47 (77 lines); hunks: -87,6 +87,7; -122,6 +123,7; symbols: _disable_shared_experts_fusion, _use_mnnvl_cutedsl_fusion, __init__
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-16 (30 lines); hunks: -31,6 +31,7; -44,13 +45,10; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, own_quant_config, shared_experts_fusion_disable_reason
  - `python/sglang/srt/models/qwen3_5_text.py` modified +6/-1 (7 lines); hunks: -52,13 +52,18 @@ class Qwen3_5ForCausalLM(nn.Module):; symbols: Qwen3_5ForCausalLM, shared_experts_fusion_disable_reason, num_fusable_shared_experts, __init__
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_pipeline_parallel.py
@@ -1,3 +1,4 @@
+import contextlib
@@ -7,10 +8,7 @@
-from sglang.srt.models.qwen3_5 import (
-    Qwen3_5MoeForConditionalGeneration,
-    _refreshes_rope_cos_sin,
-)
diff -- python/sglang/srt/models/qwen3_5.py
@@ -87,6 +87,7 @@
+    get_num_fused_shared_experts,
@@ -122,6 +123,7 @@
+    num_fusable_qwen_shared_experts,
@@ -212,12 +214,7 @@
-    # Resolved lazily: the flag is written by the owning model's gate before
-    # its layers build (per runner); models without a gate see the config
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -31,6 +31,7 @@
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py` modified +95/-12
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +30/-47; `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-16; `python/sglang/srt/models/qwen3_5_text.py` modified +6/-1
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_pipeline_parallel.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55787 - [Refactor] model-execution: Bind each model's quantization method in its model scope

- Link: https://github.com/sgl-project/sglang/pull/55787
- Status/date: merged / 2026-12-06
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `53bf6d95d8a8`
- Generated inventory (not a manual audit): GitHub files API, 13 files, +194/-22, 437 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-2 (4 lines); hunks: -23,6 +23,7; -40,7 +41,6; symbols: forward

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -23,6 +23,7 @@
+from sglang.srt.configs.model_execution import target_model_quantization
@@ -40,7 +41,6 @@
-    get_model,
@@ -230,7 +230,7 @@ def forward(
-            and get_model().quantization is not None
+            and target_model_quantization() is not None
```

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- Link: https://github.com/sgl-project/sglang/pull/55842
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`; associated commits `a64280166190`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 57 files, +854/-1102, 2985 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` modified +9/-73 (82 lines); hunks: -1,18 +1,5; -30,14 +17,13; symbols: TestModelOptFp4AttentionExclusion, test_moe_only_checkpoint_excludes_attention, test_uniform_w4a4_checkpoint_quantizes_attention, touching `TestModelOptFp4AttentionExclusion, test_moe_only_checkpoint_excludes_attention, test_uniform_w4a4_checkpoint_quantizes_attention`; `python/sglang/srt/models/qwen3_5.py` modified +8/-6 (14 lines); hunks: -94,7 +94,14; -128,12 +135,7.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` modified +9/-73 (82 lines); hunks: -1,18 +1,5; -30,14 +17,13; symbols: TestModelOptFp4AttentionExclusion, test_moe_only_checkpoint_excludes_attention, test_uniform_w4a4_checkpoint_quantizes_attention
  - `python/sglang/srt/models/qwen3_5.py` modified +8/-6 (14 lines); hunks: -94,7 +94,14; -128,12 +135,7
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_modelopt_fp4.py
@@ -1,18 +1,5 @@
-"""Unit tests for modelopt_fp4 checkpoints that quantize Qwen3.5 attention.
-Covers four things:
-  1. ModelOptFp4Config.is_layer_excluded() decides per prefix whether attention is
-     quantized or kept in BF16.
-  2. RadixAttention registers k_scale/v_scale when built with a quant_config that
-     declares kv_cache_quant_algo; without them, baked KV scales have nowhere to
diff -- python/sglang/srt/models/qwen3_5.py
@@ -94,7 +94,14 @@
+from sglang.srt.layers.qk_norm import (
+    fused_qk_gemma_rmsnorm,
+    fused_qk_gemma_rmsnorm_with_gate,
+)
+from sglang.srt.layers.quantization.silu_fp4_quant_fusion import (
+    maybe_enable_silu_fp4_quant_fusion,
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py` modified +9/-73
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +8/-6
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_modelopt_fp4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55847 - [Refactor] aiter: Decide whether AITER is on in one use_aiter() helper

- Link: https://github.com/sgl-project/sglang/pull/55847
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `f59ded83a258`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +254/-199, 1807 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +2/-1 (3 lines); hunks: -156,6 +156,7; -170,7 +171,7.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +2/-1 (3 lines); hunks: -156,6 +156,7; -170,7 +171,7
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -156,6 +156,7 @@
+from sglang.srt.utils.aiter import use_aiter
@@ -170,7 +171,7 @@
-_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
+_use_aiter = use_aiter()
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +2/-1
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #51579 - [Fix] qwen3_5: Map fused expert scale tensors in the VL MoE loader

- Link: https://github.com/sgl-project/sglang/pull/51579
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`; associated commits `fc22d8c1eb8d`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +57/-4, 81 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py` modified +54/-1 (55 lines); hunks: -19,7 +19,11; -129,5 +133,54 @@ def original_loader(p, chunk, shard_id):; symbols: _make_mock_module, original_loader, TestFusedExpertScaleLoading, test_scale_tensor_loads_without_its_weight_tensor, touching `_make_mock_module, original_loader, TestFusedExpertScaleLoading`; `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -2838,9 +2838,9 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights, touching `load_fused_expert_weights`.
- Code diff details:
  - `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py` modified +54/-1 (55 lines); hunks: -19,7 +19,11; -129,5 +133,54 @@ def original_loader(p, chunk, shard_id):; symbols: _make_mock_module, original_loader, TestFusedExpertScaleLoading, test_scale_tensor_loads_without_its_weight_tensor
  - `python/sglang/srt/models/qwen3_5.py` modified +3/-3 (6 lines); hunks: -2838,9 +2838,9 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights
- Key code excerpts:

```diff
diff -- test/registered/unit/models/test_qwen3_5_packed_weight_loader.py
@@ -19,7 +19,11 @@
-from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
+from sglang.srt.models.qwen3_5 import (
+    Qwen3_5GatedDeltaNet,
+    Qwen3_5MoeForConditionalGeneration,
+)
+from sglang.test.test_utils import CustomTestCase
diff -- python/sglang/srt/models/qwen3_5.py
@@ -2838,9 +2838,9 @@ def load_fused_expert_weights(
-                if name.endswith("experts.gate_up_proj") or name.endswith(
-                    "experts.down_proj"
-                ):
+                # Substring match: fused expert scales carry a suffix
+                # (e.g. `experts.gate_up_proj_scale_inv`).
+                if "experts.gate_up_proj" in name or "experts.down_proj" in name:
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py` modified +54/-1
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_packed_weight_loader.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #54135 - [Doc] [Ascend] cookbook: Add Atlas A3 deployment for Qwen3.5

- Link: https://github.com/sgl-project/sglang/pull/54135
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `f61c8c97cdde`
- Extracted diff scope (not a manual audit): GitHub GraphQL file inventory and upstream unified diff returned 2 files, +107/-6, 195 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +81/-5 (86 lines); hunks: -37,6 +37,62 @@ export const Qwen35Deployment = () => {; -68,7 +124,10 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +26/-1 (27 lines); hunks: -112,9 +112,11 @@ docker pull lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-2026...; -380,6 +382,29 @@ A few notes on the command:.
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +81/-5 (86 lines); hunks: -37,6 +37,62 @@ export const Qwen35Deployment = () => {; -68,7 +124,10 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +26/-1 (27 lines); hunks: -112,9 +112,11 @@ docker pull lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-2026...; -380,6 +382,29 @@ A few notes on the command:
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -37,6 +37,62 @@ export const Qwen35Deployment = () => {
+  // Atlas A3 single-node PD mixed recipe (3.5K input, 1.5K output).
+  const ascendA3Command = String.raw`MODEL_PATH=/path/to/model-weights
+unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING
+source /usr/local/Ascend/cann/set_env.sh
+source /usr/local/Ascend/nnal/atb/set_env.sh
+export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -112,9 +112,11 @@ docker pull lmsysorg/sglang-rocm:v0.5.23-rocm720-mi35x-20261109
+For the Atlas A3 setup and the quantized checkpoint, see [Ascend NPU deployment](#3-4-ascend-npu-deployment).
-This section provides deployment configurations optimized for different hardware platforms including NVIDIA GPUs, AMD GPUs, Intel Arc Pro B-Series GPUs(codename: BMG (Battlemage))
+This section provides deployment configurations optimized for different hardware platforms including NVIDIA GPUs, AMD GPUs, Intel Arc Pro B-Series GPUs(codename: BMG (Battlemage))
@@ -380,6 +382,29 @@ A few notes on the command:
+### 3.4 Ascend NPU deployment
+This recipe serves Qwen3.5-397B-A17B in PD mixed mode, with prefill and decode on one Atlas A3 node. Use **8 physical cards** with **16 visible NPU devices** (two dies per card) a
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +81/-5; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +26/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55977 - [Doc] [NPU] docs: pdate npu cookbook about qwen3.5 and mimo v2.5 pro

- Status/date: merged / 2026-12-07T12:22:58Z

The Qwen3.5 Ascend A3 selector previously offered the 397B-A17B quantized command. It now also selects BF16 122B-A10B and 35B-A3B commands. The 397B setup still uses W4A8 with eight physical cards and 16 visible dies at TP16. Both smaller recipes use four cards with eight visible dies at TP8; 122B is text-only and 35B enables multimodal serving. These A3 recipes colocate prefill and decode.

```text
--attention-backend ascend
```

Match checkpoint precision, card-to-die mapping, CANN image, and multimodal setting before exercising the generated command. The patch updates the Qwen3.5 and MiMo-V2.5 pages and both deployment selectors. MiMo's separate A5 PD and DFlash settings belong to that model. The PR reports documentation changes with no new accuracy or speed results. [Full diff, 579 lines across four files, +361/−40](https://github.com/sgl-project/sglang/pull/55977/files) · [Qwen A3 selector](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/docs/src/snippets/autoregressive/qwen35-deployment.jsx#L515-L530).

### PR #46755 - [Fix] attention: Synchronize Qwen3.5 text MIS MRoPE positions

- Status/date: merged / 2026-12-07T14:31:19Z

FlashInfer multi-item scoring packs a common query with several independent items. The attention mask hides earlier items, but Qwen3.5 text can take rotary indices from three MRoPE axes while MIS previously rewrote only scalar positions. A later item then appeared farther from the query when another item preceded it. The per-request text path now copies the existing item-relative assignment into all three axes.

```python
forward_batch.mrope_positions[:, token_slice] = forward_batch.positions[
    token_slice
].clamp_min(0)
```

An empty query retains −1 as the scalar delimiter position used by the attention predicate. Only the indices used for rotary-cache lookup are clamped. In a mixed batch an actual multimodal request keeps its spatial axes. Reviewed the backend and the registered prefill-only and unit tests. Compare a text item's score when packed after different preceding items; also check disabled MIS, ordinary prefill and decode. [Full diff, 228 lines across three files, +197/−1](https://github.com/sgl-project/sglang/pull/46755/files) · [Per-request assignment](https://github.com/sgl-project/sglang/blob/cb342085b159fc20efd112958d7a9728c3c84db2/python/sglang/srt/layers/attention/flashinfer_backend.py#L860-L878).

### PR #55674 - [Feat] config: Load qwen4 and qwen4_moe checkpoints as Qwen4-Exp

- Status/date: merged / 2026-12-07T22:34:16Z

Public dense and MoE checkpoint types use different architecture names from the experimental runtime. Normalize architecture and nested text/vision configuration on a copy, retain the source model type, and clear absent experts for dense checkpoints. The config regression checks both aliases; layernorm sequence parallelism is rejected for dense variants.

`normalized = copy.deepcopy(config_dict)` · [Changed source: `python/sglang/srt/configs/qwen4_exp.py`](https://github.com/sgl-project/sglang/blob/16f6c2486550c81cb373efd13c5e02c74035cb1f/python/sglang/srt/configs/qwen4_exp.py) · [Full patch, 383 lines, 6 files, +232/−10](https://github.com/sgl-project/sglang/pull/55674/files)

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- Status/date: merged / 2026-12-07T22:50:30Z

Weight-name mapping and automatic loading were imported from the models package by loaders and model implementations. Their common home is now model_loader.auto_loader; the changed checkpoint classes import the shared implementation there. Check importability and a load with remapped names. This refactor alone establishes no change in serving speed.

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [Changed source: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [Full patch, 1,231 lines, 42 files, +290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #56161 - [Doc] [NPU] cookbook: add Qwen3.5 dense Atlas A3 recipes

- Link: https://github.com/sgl-project/sglang/pull/56161
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`, `docs/src/snippets/autoregressive/qwen35-deployment.jsx`; associated commits `214cdae83982`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +134/-15, 219 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +126/-14 (140 lines); hunks: -4,7 +4,7 @@ export const Qwen35Deployment = () => {; -21,6 +21,10 @@ export const Qwen35Deployment = () => {; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +8/-1 (9 lines); hunks: -389,8 +389,15 @@ The Atlas A3 recipes use `swr.cn-southwest-2.myhuaweicloud.....
- Code diff details:
  - `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +126/-14 (140 lines); hunks: -4,7 +4,7 @@ export const Qwen35Deployment = () => {; -21,6 +21,10 @@ export const Qwen35Deployment = () => {
  - `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +8/-1 (9 lines); hunks: -389,8 +389,15 @@ The Atlas A3 recipes use `swr.cn-southwest-2.myhuaweicloud....
- Key code excerpts:

```diff
diff -- docs/src/snippets/autoregressive/qwen35-deployment.jsx
@@ -4,7 +4,7 @@ export const Qwen35Deployment = () => {
-  // Dense models (standard transformer):
+  // Dense models (Gated Delta Networks + full attention, hybrid architecture):
@@ -21,6 +21,10 @@ export const Qwen35Deployment = () => {
+  //
+  // Ascend A3 requirements (each card exposes two dies):
+  //   397B-A17B: 8 cards / 16 dies, W4A8, TP16; 122B-A10B / 35B-A3B: 4 cards / 8 dies, BF16, TP8;
diff -- docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx
@@ -389,8 +389,15 @@ The Atlas A3 recipes use `swr.cn-southwest-2.myhuaweicloud.com/base_image/docker
+- **27B**: 1 card / 2 dies, BF16, TP2. Weights: [Qwen/Qwen3.5-27B](https://www.modelscope.cn/models/Qwen/Qwen3.5-27B).
+- **9B**: 1 card / 2 dies, BF16, TP2. Weights: [Qwen/Qwen3.5-9B](https://www.modelscope.cn/models/Qwen/Qwen3.5-9B).
+- **4B**: 1 card (single die), BF16, TP1. Weights: [Qwen/Qwen3.5-4B](https://www.modelscope.cn/models/Qwen/Qwen3.5-4B).
+- **2B**: 1 card (single die), BF16, TP1. Weights: [Qwen/Qwen3.5-2B](https://www.modelscope.cn/models/Qwen/Qwen3.5-2B).
+- **0.8B**: 1 card (single die), BF16, TP1. Weights: [Qwen/Qwen3.5-0.8B](https://www.modelscope.cn/models/Qwen/Qwen3.5-0.8B).
-Select the size and **Atlas A3** in the [command generator](#3-1-basic-configuration), set `MODEL_PATH`, and run the generated command inside that image. Host setup and verificati
```

- Extracted files (not manually reviewed):
  - docs: `docs/src/snippets/autoregressive/qwen35-deployment.jsx` modified +126/-14; `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx` modified +8/-1
- Risk and verification: The matched documentation or recipe is in `docs/src/snippets/autoregressive/qwen35-deployment.jsx`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`; validation should confirm the documented command still maps to current CLI flags and model repo names.

### PR #55848 - [CI] [AMD] nightly: Drop the MI35x Qwen3.5 FP8 perf step covered by the fixed-length bench

- Link: https://github.com/sgl-project/sglang/pull/55848
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py`; associated commits `9936ae103f7b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2 files, +4/-15, 33 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` modified +4/-1 (5 lines); hunks: -16,7 +16,10.
- Code diff details:
  - `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` modified +4/-1 (5 lines); hunks: -16,7 +16,10
- Key code excerpts:

```diff
diff -- test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py
@@ -16,7 +16,10 @@
-    est_time=5400, suite="nightly-perf-test-8-gpu-amd-mi35x-qwen35-fp8", nightly=True
+    est_time=5400,
+    suite="nightly-perf-test-8-gpu-amd-mi35x-qwen35-fp8",
+    nightly=True,
+    disabled="Covered by the MI35x fixed-length bench in nightly-benchmark-amd.yml",
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py` modified +4/-1
- Risk and verification: The selected diff files include tests in `test/registered/amd/perf/mi35x/test_qwen35_fp8_perf_mi35x.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #55193 - [Perf] [AMD] qwen4-exp: Qwen4 Day0-4 Pack the BF16 GDN input projections and take tuned row-major small-M GEMMs on gfx950

- Link: https://github.com/sgl-project/sglang/pull/55193
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `8e172904b779`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 4 files, +103/-11, 181 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +13/-9 (22 lines); hunks: -166,7 +166,7; -176,6 +176,10; symbols: finalize_fused_in_proj, _forward_input_proj, touching `finalize_fused_in_proj, _forward_input_proj`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +13/-9 (22 lines); hunks: -166,7 +166,7; -176,6 +176,10; symbols: finalize_fused_in_proj, _forward_input_proj
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -166,7 +166,7 @@
-# qwen4_exp shares these classes; on ROCm it packs only the Quark FP8 projections.
+# qwen4_exp shares these classes; on ROCm the FP8 allowlist also covers BF16 in_proj packing.
@@ -176,6 +176,10 @@
+    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
+        rowmajor_gemm,
+        rowmajor_gemm_applies,
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +13/-9
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #55785 - [Chore] model-execution: Trim redundant comments and tests

- Link: https://github.com/sgl-project/sglang/pull/55785
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `c8a0c0108df4`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 17 files, +21/-178, 329 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -3004,8 +3004,7 @@ def get_model_config_for_expert_location(cls, config):; symbols: get_model_config_for_expert_location, _qwen3_5_shared_experts_fusion_disable_reason, touching `get_model_config_for_expert_location, _qwen3_5_shared_experts_fusion_disable_reason`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +1/-2 (3 lines); hunks: -3004,8 +3004,7 @@ def get_model_config_for_expert_location(cls, config):; symbols: get_model_config_for_expert_location, _qwen3_5_shared_experts_fusion_disable_reason
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -3004,8 +3004,7 @@ def get_model_config_for_expert_location(cls, config):
-    """Why this Qwen3.5 checkpoint cannot fuse its shared expert, or None.
-    ROCm MXFP4 and CuTe DSL all-reduce fusion need a standalone shared expert.
+    """ROCm MXFP4 and CuTe DSL all-reduce fusion need a standalone shared expert.
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +1/-2
- Risk and verification: Runtime changes concentrate in `python/sglang/srt/models/qwen3_5.py`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

### PR #44702 - [Feat] model-loader: Add model-aware checkpoint shard selection for Qwen MTP

- Link: https://github.com/sgl-project/sglang/pull/44702
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `python/sglang/srt/models/qwen3_5_text.py`, `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py`; associated commits `b98ec870b89d`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 15 files, +454/-40, 750 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `python/sglang/srt/models/qwen3_5.py` modified +14/-12 (26 lines); hunks: -1713,6 +1713,10 @@ def forward(; -2023,9 +2027,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: forward, Qwen3_5ForCausalLM, is_unused_checkpoint_weight, load_weights, touching `forward, Qwen3_5ForCausalLM, is_unused_checkpoint_weight`; `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-9 (23 lines); hunks: -112,7 +112,19 @@ def _mtp_quant_config(quant_config):; -380,10 +392,7 @@ def load_fused_expert_weights(; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, is_unused_checkpoint_weight, and, touching `_mtp_quant_config, Qwen3_5ForCausalLMMTP, is_unused_checkpoint_weight`; `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` modified +8/-0 (8 lines); hunks: -71,6 +71,14 @@ def _make_dummy_loader_module(; symbols: _make_dummy_loader_module, _DummyModel, __init__, touching `_make_dummy_loader_module, _DummyModel, __init__`; `python/sglang/srt/models/qwen3_5_text.py` modified +3/-0 (3 lines); hunks: -49,6 +49,9; symbols: Qwen3_5ForCausalLM, is_unused_checkpoint_weight, touching `Qwen3_5ForCausalLM, is_unused_checkpoint_weight`.
- Code diff details:
  - `python/sglang/srt/models/qwen3_5.py` modified +14/-12 (26 lines); hunks: -1713,6 +1713,10 @@ def forward(; -2023,9 +2027,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: forward, Qwen3_5ForCausalLM, is_unused_checkpoint_weight, load_weights
  - `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-9 (23 lines); hunks: -112,7 +112,19 @@ def _mtp_quant_config(quant_config):; -380,10 +392,7 @@ def load_fused_expert_weights(; symbols: _mtp_quant_config, Qwen3_5ForCausalLMMTP, is_unused_checkpoint_weight, and
  - `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` modified +8/-0 (8 lines); hunks: -71,6 +71,14 @@ def _make_dummy_loader_module(; symbols: _make_dummy_loader_module, _DummyModel, __init__
  - `python/sglang/srt/models/qwen3_5_text.py` modified +3/-0 (3 lines); hunks: -49,6 +49,9; symbols: Qwen3_5ForCausalLM, is_unused_checkpoint_weight
- Key code excerpts:

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1713,6 +1713,10 @@ def forward(
+    @staticmethod
+    def is_unused_checkpoint_weight(name: str) -> bool:
+        return "rotary_emb.inv_freq" in name or "mtp" in name
@@ -2023,9 +2027,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
-            if "rotary_emb.inv_freq" in name:
-                continue
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -112,7 +112,19 @@ def _mtp_quant_config(quant_config):
+_EMBEDDING_WEIGHT_NAMES = (
+    "model.embed_tokens.weight",
+    "model.language_model.embed_tokens.weight",
+)
+    @staticmethod
+    def is_unused_checkpoint_weight(name: str) -> bool:
diff -- test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py
@@ -71,6 +71,14 @@ def _make_dummy_loader_module(
```

- Extracted files (not manually reviewed):
  - runtime: `python/sglang/srt/models/qwen3_5.py` modified +14/-12; `python/sglang/srt/models/qwen3_5_mtp.py` modified +14/-9; `python/sglang/srt/models/qwen3_5_text.py` modified +3/-0
  - tests: `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` modified +8/-0
- Risk and verification: The selected diff files include tests in `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #56813 - [CI] [AMD] qwen3.5: Expect BF16 GDN in_proj packing for qwen4_exp on ROCm

- Link: https://github.com/sgl-project/sglang/pull/56813
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`; associated commits `9f2ac72f7e33`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +3/-3, 23 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +3/-3 (6 lines); hunks: -115,11 +115,11 @@ def linear(rows):; -146,7 +146,7 @@ def test_cuda_packing_keeps_qwen4_support(self):; symbols: linear, test_rocm_packing_is_limited_to_qwen35, test_rocm_packing_is_limited_to_allowlist, test_cuda_packing_keeps_qwen4_support, touching `linear, test_rocm_packing_is_limited_to_qwen35, test_rocm_packing_is_limited_to_allowlist`.
- Code diff details:
  - `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +3/-3 (6 lines); hunks: -115,11 +115,11 @@ def linear(rows):; -146,7 +146,7 @@ def test_cuda_packing_keeps_qwen4_support(self):; symbols: linear, test_rocm_packing_is_limited_to_qwen35, test_rocm_packing_is_limited_to_allowlist, test_cuda_packing_keeps_qwen4_support
- Key code excerpts:

```diff
diff -- test/registered/amd/test_qwen35_gdn_packed_in_proj.py
@@ -115,11 +115,11 @@ def linear(rows):
-    def test_rocm_packing_is_limited_to_qwen35(self):
+    def test_rocm_packing_is_limited_to_allowlist(self):
-            ("qwen4_exp_text", False),
+            ("qwen4_exp_text", True),
@@ -146,7 +146,7 @@ def test_cuda_packing_keeps_qwen4_support(self):
-        # qwen4_exp runs the hook for FP8 packing; finalize keeps its BF16 path off.
```

- Extracted files (not manually reviewed):
  - tests: `test/registered/amd/test_qwen35_gdn_packed_in_proj.py` modified +3/-3
- Risk and verification: The selected diff files include tests in `test/registered/amd/test_qwen35_gdn_packed_in_proj.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #35441 - [Feat] [Intel] quantization: Support AutoRound MXFP exports and loader for XPU

- Link: https://github.com/sgl-project/sglang/pull/35441
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `f78d9ce1234d`
- Generated inventory (not a manual audit): GitHub files API, 17 files, +1539/-220, 2366 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +7/-0 (7 lines); hunks: -125,6 +125,7; -2287,6 +2288,9 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -125,6 +125,7 @@
+    resolve_expert_param_name,
@@ -2287,6 +2288,9 @@ def load_fused_expert_weights(
+                    resolved = resolve_expert_param_name(name_mapped, params_dict)
+                    if resolved is not None:
+                        name_mapped = resolved
@@ -2874,6 +2878,9 @@ def load_fused_expert_weights(
```

### PR #44364 - [Fix] [NPU] qwen3.5: :bug: Support ModelSlim mixed gate/up precision

- Link: https://github.com/sgl-project/sglang/pull/44364
- Status/date: merged / 2026-12-15
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `525bcaafb357`
- Generated inventory (not a manual audit): GitHub files API, 6 files, +513/-9, 621 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +8/-0 (8 lines); hunks: -1158,6 +1158,7 @@ def __init__(; -1372,6 +1373,7 @@ def __init__(; symbols: __init__, load_weights

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1158,6 +1158,7 @@ def __init__(
+                allow_mixed_precision=True,
@@ -1372,6 +1373,7 @@ def __init__(
+                allow_mixed_precision=True,
@@ -2039,6 +2041,9 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+                # Mixed-precision dense MLPs keep separate checkpoint parameters.
+                if weight_name in ("gate_proj", "up_proj") and name in params_dict:
```

### PR #51581 - [Perf] moe: Load fused expert tensors in one copy

- Link: https://github.com/sgl-project/sglang/pull/51581
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `025d7e90dd3f`
- Generated inventory (not a manual audit): GitHub files API, 10 files, +567/-130, 963 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +12/-32 (44 lines); hunks: -2196,22 +2196,15 @@ def load_fused_expert_weights(; -2301,14 +2294,12 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights
- `python/sglang/srt/models/qwen3_5_mtp.py` modified +6/-16 (22 lines); hunks: -369,20 +369,13 @@ def load_fused_expert_weights(; -485,14 +478,12 @@ def load_fused_expert_weights(; symbols: load_fused_expert_weights

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -2196,22 +2196,15 @@ def load_fused_expert_weights(
-            num_experts: int,
-            param = params_dict[name]
-            weight_loader = param.weight_loader
-            # let ep moe layer to gracefully handle expert_ids that do not belong to local moe rank
-            for expert_id in range(num_experts):
-                curr_expert_weight = loaded_weight[expert_id]
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -369,20 +369,13 @@ def load_fused_expert_weights(
-            num_experts: int,
-            param = params_dict[name]
-            weight_loader = param.weight_loader
-            # Let EP MoE layer handle expert_ids that do not belong to local moe rank
-            for expert_id in range(num_experts):
-                curr_expert_weight = loaded_weight[expert_id]
```

### PR #50772 - [Fix] models: Load Qwen3.5 text checkpoints with a VL prefix and skip RoPE-free layers in the Transformers backend

- Link: https://github.com/sgl-project/sglang/pull/50772
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_text.py`; associated commits `1497fb2d3360`
- Generated inventory (not a manual audit): GitHub files API, 3 files, +47/-5, 67 patch lines available.

- `python/sglang/srt/models/qwen3_5_text.py` modified +3/-0 (3 lines); hunks: -263,6 +263,9 @@ def body_weights():; symbols: body_weights

```diff
diff -- python/sglang/srt/models/qwen3_5_text.py
@@ -263,6 +263,9 @@ def body_weights():
+                elif name.startswith(_BASE_TEXT_PREFIX):
+                    # Text-only checkpoints exported from the VL stack keep its prefix.
+                    yield name[len(_BASE_TEXT_PREFIX) :], loaded_weight
```

### PR #56410 - [Fix] [AMD] qwen3_5: Apply online MXFP4 GDN only to quantized checkpoints

- Link: https://github.com/sgl-project/sglang/pull/56410
- Status/date: merged / 2026-12-16
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/unit/models/test_qwen3_5_gdn_online_mxfp4_gate.py`; associated commits `d470851ee754`
- Generated inventory (not a manual audit): GitHub files API, 4 files, +99/-4, 125 patch lines available.

- `test/registered/unit/models/test_qwen3_5_gdn_online_mxfp4_gate.py` added +88/-0 (88 lines); hunks: -0,0 +1,88; symbols: _build_gdn, TestQwen35GdnOnlineMxfp4Gate, setUp, _methods
- `python/sglang/srt/models/qwen3_5.py` modified +7/-1 (8 lines); hunks: -524,7 +524,13 @@ def __init__(; symbols: __init__

```diff
diff -- test/registered/unit/models/test_qwen3_5_gdn_online_mxfp4_gate.py
@@ -0,0 +1,88 @@
+"""Online MXFP4 on the Qwen3.5 GDN projections applies only to quantized checkpoints."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
+from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
diff -- python/sglang/srt/models/qwen3_5.py
@@ -524,7 +524,13 @@ def __init__(
-        if _gdn_online_mxfp4 and config.model_type in _QWEN3_5_ROCM_PACKED_MODEL_TYPES:
+        # A BF16 checkpoint keeps BF16 projections: RL weight sync reloads them
+        # and compares log-probs with a BF16 trainer.
+        if (
+            _gdn_online_mxfp4
+            and quant_config is not None
```

### PR #45529 - [Perf] [AMD] qwen3.5: Fuse self-attn prepare on gfx950 (norm+RoPE+gate)

- Link: https://github.com/sgl-project/sglang/pull/45529
- Status/date: merged / 2026-12-18
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `fffc4505ff82`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +65/-2, 109 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +40/-1 (41 lines); hunks: -271,10 +271,25 @@ def _qwen3_5_stage_facts(; -1473,6 +1488,15 @@ def _apply_qk_norm(; symbols: _qwen3_5_stage_facts, _apply_qk_norm, forward_prepare_cuda_fused, _prepare_qkv_gate

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -271,10 +271,25 @@ def _qwen3_5_stage_facts(
+# Single-launch fused QK-GemmaRMSNorm + partial-RoPE + gate-deinterleave kernel,
+# the same Triton kernel the CUDA path uses. It replaces the aiter/HIP 2-kernel
+# prepare (fused_qk_gemma_rmsnorm_with_gate + rotary_emb). Enabled on gfx950 only,
+# where it was measured; elsewhere the name stays None and _prepare_qkv_gate keeps
+# the 2-kernel path, as it does when a ROCm Triton cannot import the kernel.
+# (aiter's fused_qk_norm_rope_gate_fp8_quant is NOT a fit: it takes
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- Link: https://github.com/sgl-project/sglang/pull/59086
- Status/date: merged / 2026-12-20
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/configs/qwen3_5.py`, `python/sglang/srt/models/qwen3_5.py`, `python/sglang/srt/models/qwen3_5_mtp.py`, `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py`; associated commits `38aa6c343b0e`
- Generated inventory (not a manual audit): GitHub files API, 331 files, +7634/-15000, 36306 patch lines available.

- `test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py` modified +103/-174 (277 lines); hunks: -104,6 +104,60 @@ def __init__(self):; -202,62 +256,26 @@ def test_gptq_marlin_is_linear_unquantized(self):; symbols: __init__, _make_ba_layer, _make_column, _make_qkvz_proj
- `python/sglang/srt/models/qwen3_5.py` modified +74/-193 (267 lines); hunks: -1758,6 +1758,66 @@ def forward(; -2058,19 +2118,6 @@ def forward(; symbols: forward, _make_expert_mappings, _load_fused_expert_weights, Qwen3_5ForCausalLM
- `python/sglang/srt/configs/qwen3_5.py` modified +2/-10 (12 lines); hunks: -1,7 +1,7; -92,15 +92,7 @@ def __init__(; symbols: Qwen3_5VisionConfig, __init__
- `python/sglang/srt/models/qwen3_5_mtp.py` modified +2/-8 (10 lines); hunks: -35,6 +35,7; -319,14 +320,7 @@ def load_weights(; symbols: load_weights

```diff
diff -- test/registered/unit/models/test_qwen3_5_gdn_gptq_unquant_fallback.py
@@ -104,6 +104,60 @@ def __init__(self):
+def _make_ba_layer(input_size):
+    return MergedColumnParallelLinear(
+        input_size=input_size,
+        output_sizes=[48, 48],
+        bias=False,
+        quant_config=None,
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1758,6 +1758,66 @@ def forward(
+_STACKED_PARAMS_MAPPING = (
+    # (param_name, shard_name, shard_id)
+    ("qkv_proj", "q_proj", "q"),
+    ("qkv_proj", "k_proj", "k"),
+    ("qkv_proj", "v_proj", "v"),
+    ("gate_up_proj", "gate_proj", 0),
diff -- python/sglang/srt/configs/qwen3_5.py
@@ -1,7 +1,7 @@
```

### PR #59333 - [Perf] pd-decode: Skip unused vision tower and VLM cache reservation on pure PD decode

- Link: https://github.com/sgl-project/sglang/pull/59333
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `21a0050bd822`
- Generated inventory (not a manual audit): GitHub files API, 43 files, +508/-212, 2014 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +4/-0 (4 lines); hunks: -2496,6 +2496,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; -2711,6 +2713,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch....; symbols: load_weights

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -2496,6 +2496,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            if "visual" in name and self.visual is None:
+                continue
@@ -2711,6 +2713,8 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
+            if "visual" in name and self.visual is None:
+                continue
```

### PR #59852 - [Feat] ora: Support Amazon-FAR Ora (Real-time Omni Action Model)

- Link: https://github.com/sgl-project/sglang/pull/59852
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `89884902ff1f`
- Generated inventory (not a manual audit): GitHub files API, 56 files, +2874/-124, 4384 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +51/-0 (51 lines); hunks: -99,6 +99,12; -1842,6 +1848,11 @@ def __init__(; symbols: __init__, forward, load_weights

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -99,6 +99,12 @@
+from sglang.srt.layers.quantization.row_fp8_weights import (
+    expand_row_scale_weights,
+    get_row_fp8_precision,
+    reject_unexpanded_row_fp8_weight,
+    should_apply_row_fp8_w8a8_corrections,
+)
```

### PR #57450 - [Fix] qwen3.5: resolve Mamba cache strategy before attention defaults

- Link: https://github.com/sgl-project/sglang/pull/57450
- Status/date: merged / 2026-12-21
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/arg_groups/model_overrides/qwen3_5.py`; associated commits `8e80e5343527`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +29/-10, 67 patch lines available.

- `python/sglang/srt/arg_groups/model_overrides/qwen3_5.py` modified +29/-10 (39 lines); hunks: -3,11 +3,11; -25,25 +25,44 @@ def _qwen3_5_hybrid_overrides(server_args: Any, hf_config: A...; symbols: _qwen3_5_hybrid_overrides

```diff
diff -- python/sglang/srt/arg_groups/model_overrides/qwen3_5.py
@@ -3,11 +3,11 @@
+    ResolvedView,
-    resolved_view,
@@ -25,25 +25,44 @@ def _qwen3_5_hybrid_overrides(server_args: Any, hf_config: Any) -> dict:
-    sm100_default_attn_backend = "triton"
-    # trtllm_mha requires speculative_eagle_topk == 1 and page_size > 1.
-    # get_default_attn_backend handles the eagle_topk check.
```

### PR #60336 - [Fix] qwen: Pass M-RoPE positions in multimodal Qwen 3.5 and Qwen 4 MTP

- Link: https://github.com/sgl-project/sglang/pull/60336
- Status/date: merged / 2026-12-23
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5_mtp.py`; associated commits `6e842578fa10`
- Generated inventory (not a manual audit): GitHub files API, 2 files, +16/-0, 51 patch lines available.

- `python/sglang/srt/models/qwen3_5_mtp.py` modified +13/-0 (13 lines); hunks: -151,6 +151,16 @@ def num_fusable_shared_experts(hf_config) -> int:; -160,6 +170,7 @@ def __init__(; symbols: num_fusable_shared_experts, _is_mrope_enabled, __init__, forward

```diff
diff -- python/sglang/srt/models/qwen3_5_mtp.py
@@ -151,6 +151,16 @@ def num_fusable_shared_experts(hf_config) -> int:
+    @staticmethod
+    def _is_mrope_enabled(hf_config) -> bool:
+        if getattr(hf_config, "language_model_only", False):
+            return False
+        text_cfg = getattr(hf_config, "text_config", hf_config)
+        rope_cfg = getattr(text_cfg, "rope_parameters", None) or getattr(
```

### PR #57340 - [Fix] qwen3_5: Use z.shape[0] instead of len(z) in GatedDeltaNet

- Link: https://github.com/sgl-project/sglang/pull/57340
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`; associated commits `17ca6d293a84`
- Generated inventory (not a manual audit): GitHub files API, 1 files, +3/-1, 11 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +3/-1 (4 lines); hunks: -1099,7 +1099,9 @@ def forward(; symbols: forward

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -1099,7 +1099,9 @@ def forward(
-        if not use_strided_prefill_z and _fp8_tuple_input(self.out_proj, len(z) // nv):
+        if not use_strided_prefill_z and _fp8_tuple_input(
+            self.out_proj, z.shape[0] // nv
+        ):
```

### PR #60271 - [Refactor] env: Remove redundant runtime switches and unused private arguments

- Link: https://github.com/sgl-project/sglang/pull/60271
- Status/date: merged / 2026-12-24
- Trace source: `git log --name-only -- <model-files>` found it through `python/sglang/srt/models/qwen3_5.py`, `test/registered/cpu/test_qwen35_35b_fp8.py`; associated commits `2bc4165345a5`
- Generated inventory (not a manual audit): GitHub files API, 321 files, +1749/-2781, 11192 patch lines available.

- `python/sglang/srt/models/qwen3_5.py` modified +1/-4 (5 lines); hunks: -199,9 +199,6; -1043,7 +1040,7 @@ def forward(; symbols: forward
- `test/registered/cpu/test_qwen35_35b_fp8.py` modified +0/-2 (2 lines); hunks: -14,8 +14,6

```diff
diff -- python/sglang/srt/models/qwen3_5.py
@@ -199,9 +199,6 @@
-_gdn_decode_fused_proj_conv = (
-    _is_cuda and envs.SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV.get()
-)
@@ -1043,7 +1040,7 @@ def forward(
-            _gdn_decode_fused_proj_conv
+            _is_cuda
diff -- test/registered/cpu/test_qwen35_35b_fp8.py
@@ -14,8 +14,6 @@
-# export SGLANG_DEEPSEEK_FP8A8=1
-# build sgl-kernel using SGLANG_CPU_FP8_BRGEMM=1 on DMR
```

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
