# SGLang Ring 2.5 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` | [#32123](https://github.com/sgl-project/sglang/pull/32123), [#41215](https://github.com/sgl-project/sglang/pull/41215), [#54271](https://github.com/sgl-project/sglang/pull/54271), [#57938](https://github.com/sgl-project/sglang/pull/57938), [#58989](https://github.com/sgl-project/sglang/pull/58989), [#61350](https://github.com/sgl-project/sglang/pull/61350) |
| `docs/src/snippets/configs/inclusionAI/ring-25-1t.jsx` | [#58989](https://github.com/sgl-project/sglang/pull/58989) |
| `python/sglang/srt/models/bailing_moe_linear.py` | [#9744](https://github.com/sgl-project/sglang/pull/9744), [#18598](https://github.com/sgl-project/sglang/pull/18598), [#18793](https://github.com/sgl-project/sglang/pull/18793), [#21126](https://github.com/sgl-project/sglang/pull/21126), [#23732](https://github.com/sgl-project/sglang/pull/23732), [#23748](https://github.com/sgl-project/sglang/pull/23748), [#23837](https://github.com/sgl-project/sglang/pull/23837), [#23906](https://github.com/sgl-project/sglang/pull/23906), [#26474](https://github.com/sgl-project/sglang/pull/26474), [#26623](https://github.com/sgl-project/sglang/pull/26623), [#27116](https://github.com/sgl-project/sglang/pull/27116), [#27120](https://github.com/sgl-project/sglang/pull/27120), ... (69 total) |
| `test/registered/e2e/models_large/test_ring_2_5_1t.py` | [#37436](https://github.com/sgl-project/sglang/pull/37436) |

## PR 覆盖总览

- Git 时间线核对至 [eb5e1dfe32d4](https://github.com/sgl-project/sglang/commit/eb5e1dfe32d4a53798f3f066ce9e22d7bae59be3)（2026-12-26）
- git 追溯 PR 数: 76
- 原文档显式引用补充 PR 数: 34
- 当前文档总 PR 数: 110
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2025-08-06 | [#8680](https://github.com/sgl-project/sglang/pull/8680) | merged | Support bailing moe | `python/sglang/srt/models/bailing_moe.py`, `test/srt/models/test_generation_models.py`, `docs/supported_models/generative_models.md` |
| 2025-09-12 | [#10359](https://github.com/sgl-project/sglang/pull/10359) | merged | Support LingV2 model | `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json` |
| 2025-09-12 | [#10362](https://github.com/sgl-project/sglang/pull/10362) | merged | Fix Bailing MoE model bugs | `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/server_args.py` |
| 2025-09-15 | [#9338](https://github.com/sgl-project/sglang/pull/9338) | merged | Refactor TopK to ensure readability and extensibility | `python/sglang/srt/layers/moe/topk.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` |
| 2025-09-24 | [#10860](https://github.com/sgl-project/sglang/pull/10860) | merged | fix bailing_moe with enable_dp_attention | `python/sglang/srt/models/bailing_moe.py` |
| 2025-09-26 | [#10749](https://github.com/sgl-project/sglang/pull/10749) | merged | Fuse write kv buffer into rope for qwen3 moe & bailing moe | `python/sglang/srt/models/utils.py`, `python/sglang/srt/models/gpt_oss.py`, `python/sglang/srt/models/bailing_moe.py` |
| 2025-10-12 | [#11331](https://github.com/sgl-project/sglang/pull/11331) | merged | Deprecate `global_server_args_dict` | `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py` |
| 2025-10-12 | [#11465](https://github.com/sgl-project/sglang/pull/11465) | merged | bailingMoE: Fix Key error of deepep_mode | `python/sglang/srt/models/bailing_moe.py` |
| 2025-10-13 | [#11520](https://github.com/sgl-project/sglang/pull/11520) | merged | Revert "Deprecate `global_server_args_dict`" | `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py` |
| 2025-10-13 | [#11528](https://github.com/sgl-project/sglang/pull/11528) | merged | Depreate `global_server_args_dict` | `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py` |
| 2025-10-17 | [#11685](https://github.com/sgl-project/sglang/pull/11685) | merged | [Lint] Add `python/sglang` to ruff F401 checks and remove unused imports in files | `python/sglang/srt/layers/quantization/w8a8_int8.py`, `python/sglang/srt/models/qwen2_audio.py`, `python/sglang/srt/models/longcat_flash.py` |
| 2025-10-20 | [#11847](https://github.com/sgl-project/sglang/pull/11847) | merged | [9/N] MoE Refactor: cleanup dispatcher interfaces | `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`, `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` |
| 2025-10-31 | [#12369](https://github.com/sgl-project/sglang/pull/12369) | merged | Enable bailing_moe to support TP=16 | `python/sglang/srt/models/bailing_moe.py` |
| 2025-12-07 | [#14337](https://github.com/sgl-project/sglang/pull/14337) | merged | remove unecessary dual stream token threshold from the rest of models (qwen moe, kimi linear, etc.) | `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/kimi_linear.py`, `python/sglang/srt/models/llada2.py` |
| 2025-12-12 | [#13730](https://github.com/sgl-project/sglang/pull/13730) | merged | [bugfix] fix TBO crashes when attn_tp_size > 1 | `python/sglang/srt/layers/communicator.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/models/bailing_moe.py` |
| 2025-12-21 | [#15526](https://github.com/sgl-project/sglang/pull/15526) | merged | Optimize Bailing-MoE with FlashInfer Fused All-Reduce | `python/sglang/srt/models/bailing_moe.py` |
| 2025-12-28 | [#15835](https://github.com/sgl-project/sglang/pull/15835) | merged | [Feature] JIT Fused QK norm + qk norm clean up | `python/sglang/srt/models/utils.py`, `python/sglang/srt/models/qwen3_moe.py`, `python/sglang/srt/models/qwen3.py` |
| 2026-01-10 | [#13715](https://github.com/sgl-project/sglang/pull/13715) | merged | Fix EPLB + FP4 Quantization Compatibility Issue | `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/qwen2_moe.py` |
| 2026-01-24 | [#17570](https://github.com/sgl-project/sglang/pull/17570) | merged | Use attn tp group in embedding for more models | `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/models/falcon_h1.py` |
| 2026-01-30 | [#17808](https://github.com/sgl-project/sglang/pull/17808) | merged | Fix the scenario where eh_proj is quantized in the bailing moe nextn weights | `python/sglang/srt/models/bailing_moe_nextn.py` |
| 2026-02-01 | [#15119](https://github.com/sgl-project/sglang/pull/15119) | merged | feat: Add Ling Flash v2.0 support for Eagle3 | `python/sglang/srt/models/bailing_moe.py` |
| 2026-02-13 | [#18598](https://github.com/sgl-project/sglang/pull/18598) | merged | Support LingV2_5 model | `python/sglang/srt/models/bailing_moe_linear.py`, `python/sglang/srt/layers/attention/linear/seg_la.py`, `python/sglang/srt/layers/attention/linear/lightning_attn.py` |
| 2026-02-13 | [#18793](https://github.com/sgl-project/sglang/pull/18793) | merged | Cleanup debug log for Ring model | `python/sglang/srt/models/bailing_moe_linear.py`, `python/sglang/srt/configs/mamba_utils.py` |
| 2026-02-14 | [#18829](https://github.com/sgl-project/sglang/pull/18829) | merged | Add ci test for ring model | `test/registered/8-gpu-models/test_ring_2_5_1t.py`, `python/sglang/test/accuracy_test_runner.py` |
| 2026-02-15 | [#18860](https://github.com/sgl-project/sglang/pull/18860) | merged | update pre-commit config | `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/pixtral.py`, `python/sglang/srt/layers/quantization/modelslim/modelslim_moe.py` |
| 2026-02-25 | [#19201](https://github.com/sgl-project/sglang/pull/19201) | merged | Add server CUDA graph warmup CI step for cold H200 nodes | `scripts/ci/cuda/warmup_deep_gemm.py`, `scripts/ci/cuda/warmup_server.py`, `.github/workflows/pr-test.yml` |
| 2026-03-18 | [#17784](https://github.com/sgl-project/sglang/pull/17784) | merged | Upgrade transformers==5.3.0 | `python/sglang/srt/models/gemma3_causal.py`, `python/sglang/srt/layers/rotary_embedding/factory.py`, `python/sglang/srt/configs/model_config.py` |
| 2026-03-19 | [#9744](https://github.com/sgl-project/sglang/pull/9744) | merged | [CPU] Add FP8 Bmm support | `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py`, `python/sglang/srt/models/longcat_flash.py`, `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py` |
| 2026-03-23 | [#20316](https://github.com/sgl-project/sglang/pull/20316) | merged | fix fused_set_kv_buffer for rope with Ling-v2 | `python/sglang/srt/models/bailing_moe.py` |
| 2026-03-31 | [#21751](https://github.com/sgl-project/sglang/pull/21751) | merged | [CI] Fix ring test timeout | `test/registered/8-gpu-models/test_ring_2_5_1t.py` |
| 2026-04-03 | [#22045](https://github.com/sgl-project/sglang/pull/22045) | merged | [CI] Adjust CI server launch timeout | `python/sglang/test/accuracy_test_runner.py`, `python/sglang/test/test_utils.py`, `test/registered/8-gpu-models/test_ring_2_5_1t.py` |
| 2026-04-07 | [#22267](https://github.com/sgl-project/sglang/pull/22267) | merged | Move ring test to nightly | `test/registered/8-gpu-models/test_ring_2_5_1t.py` |
| 2026-04-10 | [#22305](https://github.com/sgl-project/sglang/pull/22305) | merged | [CI] Update est_time for 64 tests based on actual elapsed times | `test/registered/models/test_nvidia_nemotron_3_nano.py`, `test/registered/models/test_transformers_backend_eval.py`, `test/registered/models/test_transformers_models.py` |
| 2026-04-20 | [#23001](https://github.com/sgl-project/sglang/pull/23001) | merged | Add new Mintlify documentation site (docs_new/) | `docs_new/docs/advanced_features/tool_parser.mdx`, `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx`, `docs_new/docs/advanced_features/separate_reasoning.mdx` |
| 2026-04-21 | [#23337](https://github.com/sgl-project/sglang/pull/23337) | merged | [Docs] Sync docs_new with legacy docs and update migration redirects | `docs_new/docs/supported-models/multimodal_language_models.mdx`, `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` |
| 2026-04-26 | [#23732](https://github.com/sgl-project/sglang/pull/23732) | merged | Apply should_use_dp_reduce_scatterv guard to remaining MoE models (follow-up to #23731) | `python/sglang/srt/models/llada2.py`, `python/sglang/srt/models/hunyuan_v3.py`, `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-04-27 | [#23748](https://github.com/sgl-project/sglang/pull/23748) | merged | refactor(moe): centralize post-experts all-reduce skip predicate | `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/sarvam_moe.py`, `python/sglang/srt/models/deepseek_v2.py` |
| 2026-04-30 | [#21126](https://github.com/sgl-project/sglang/pull/21126) | merged | [4/N] Quantization Refactor: AWQ schemes and Kernel call and weight init split | `python/sglang/srt/layers/quantization/awq.py`, `python/sglang/srt/layers/quantization/awq/awq.py`, `python/sglang/srt/layers/quantization/awq/schemes/awq_moe.py` |
| 2026-05-04 | [#24333](https://github.com/sgl-project/sglang/pull/24333) | merged | nextn subclass owns post_load_weights is_nextn | `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/model_loader/loader.py` |
| 2026-05-27 | [#23837](https://github.com/sgl-project/sglang/pull/23837) | merged | Add Ling_2_6 | `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e_down.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20_down.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json` |
| 2026-05-29 | [#26474](https://github.com/sgl-project/sglang/pull/26474) | merged | [HotFix][Ling 2.6] Fix HybridLinearAttn dispatcher for Ling-2.6 | `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`, `test/registered/8-gpu-models/test_ling_2_6_flash.py` |
| 2026-06-02 | [#26623](https://github.com/sgl-project/sglang/pull/26623) | merged | Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T) | `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`, `test/registered/8-gpu-models/test_ling_2_6_flash.py` |
| 2026-06-03 | [#27116](https://github.com/sgl-project/sglang/pull/27116) | merged | Revert "Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T)" | `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-06-03 | [#27120](https://github.com/sgl-project/sglang/pull/27120) | merged | Fix hybrid linear attention dispatch by layer id with draft-worker awareness | `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-06-10 | [#23906](https://github.com/sgl-project/sglang/pull/23906) | merged | [Refactor] Cuda Graph Runner/Backend Refactor | `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` |
| 2026-06-18 | [#28567](https://github.com/sgl-project/sglang/pull/28567) | merged | Add get_parallel(): a structured accessor for parallel-topology state | `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py` |
| 2026-06-19 | [#28697](https://github.com/sgl-project/sglang/pull/28697) | merged | [docs] Add B300 cookbook deployment options | `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` |
| 2026-07-05 | [#30137](https://github.com/sgl-project/sglang/pull/30137) | merged | [refactor] Config resolution pipeline: full-stack review (10-PR series, review only) | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-08 | [#30346](https://github.com/sgl-project/sglang/pull/30346) | merged | [refactor] Read resolved config from server_args fields; retire the flags mirror tier | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-08 | [#30348](https://github.com/sgl-project/sglang/pull/30348) | merged | [refactor] ctx.resources: named slots, stream leases, and workspace buffer leases | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-09 | [#30493](https://github.com/sgl-project/sglang/pull/30493) | merged | [refactor] Retire the legacy config accessor and the remaining process singletons | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-11 | [#30802](https://github.com/sgl-project/sglang/pull/30802) | merged | [refactor] Move MLP collective flags onto ForwardFlags | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-13 | [#30784](https://github.com/sgl-project/sglang/pull/30784) | merged | [Kernel] Migrate scattered quantization kernels to sglang.kernels (RFC #29630, Phase 2.5, 1/7) | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-15 | [#30795](https://github.com/sgl-project/sglang/pull/30795) | merged | [Kernel] Relocate vendored fla and mamba kernel trees to sglang.kernels (RFC #29630, Phase 2.5, 7/7) | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-22 | [#31814](https://github.com/sgl-project/sglang/pull/31814) | merged | config: read resolved config via namespace accessors | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-22 | [#31816](https://github.com/sgl-project/sglang/pull/31816) | merged | config: read parallel config leaves via get_parallel() | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-22 | [#32100](https://github.com/sgl-project/sglang/pull/32100) | merged | Revert RuntimeContext config-namespace reads/roles (#31813–#31817) | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-07-31 | [#33013](https://github.com/sgl-project/sglang/pull/33013) | merged | config: read resolved config via namespace accessors | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-08-01 | [#33170](https://github.com/sgl-project/sglang/pull/33170) | merged | config: route parallel config-leaf reads through get_parallel() | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-08-03 | [#32123](https://github.com/sgl-project/sglang/pull/32123) | merged | [Docs] Rename docs_new/ to docs/ | `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`, `docs/src/snippets/autoregressive/ring-25-1t-deployment.jsx`, `python/sglang/lang/api.py` |
| 2026-08-26 | [#36250](https://github.com/sgl-project/sglang/pull/36250) | merged | config: spell the parallel config tier at the call site | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-08-27 | [#36620](https://github.com/sgl-project/sglang/pull/36620) | merged | config: a parallel leaf with no live counterpart is read bare | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-08-30 | [#37086](https://github.com/sgl-project/sglang/pull/37086) | merged | [Config] Round 5.1: the published-side readers ask the bags, and a platform fact gets one address | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-03 | [#37210](https://github.com/sgl-project/sglang/pull/37210) | merged | [CI][RFC] Replace black-jupyter with ruff-format | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-07 | [#37436](https://github.com/sgl-project/sglang/pull/37436) | merged | [Test] Consolidate test cleanup and CI taxonomy (net -11.4K lines) | `test/registered/e2e/models_large/test_ring_2_5_1t.py`, `.github/workflows/pr-test-multimodal-gen.yml`, `python/sglang/srt/arg_groups/model_overrides/minicpm.py` |
| 2026-09-10 | [#32114](https://github.com/sgl-project/sglang/pull/32114) | merged | Delete cutlass_mla, non-Marlin GPTQ, AWQ AOT kernel, and Dual Chunk Flash Attention | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-19 | [#40068](https://github.com/sgl-project/sglang/pull/40068) | merged | Read process groups through the runtime context | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-23 | [#40868](https://github.com/sgl-project/sglang/pull/40868) | merged | [Fix] Stop deferring the last layer's FFN all-reduce in five models | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-23 | [#40871](https://github.com/sgl-project/sglang/pull/40871) | merged | [Refactor] Move eleven more MoE models to LayerCommunicator.ffn_exit | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-24 | [#41079](https://github.com/sgl-project/sglang/pull/41079) | merged | [Fix] Complete the deferred FFN all-reduce before a pipeline-parallel send | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-24 | [#41081](https://github.com/sgl-project/sglang/pull/41081) | merged | [Refactor] Pass each layer stack's output through a communicator exit | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-24 | [#41097](https://github.com/sgl-project/sglang/pull/41097) | merged | [Refactor] Share the MoE output all-reduce between models | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-25 | [#41194](https://github.com/sgl-project/sglang/pull/41194) | merged | [Fix] Plan NextN / MTP draft layers as one-layer models and fix the Bailing V2 NextN draft | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-25 | [#41199](https://github.com/sgl-project/sglang/pull/41199) | merged | [Refactor] Take a layer's last-layer fact from its scatter-mode plan | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-25 | [#41215](https://github.com/sgl-project/sglang/pull/41215) | merged | [Test] Remove dead eval modules and point GSM8K/MMLU docs to sgl-eval | `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`, `python/sglang/srt/debug_utils/text_comparator.py` |
| 2026-09-27 | [#41443](https://github.com/sgl-project/sglang/pull/41443) | merged | [Refactor] Replace LayerScatterModes with LayerFacts and remove ScatterMode | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-29 | [#41548](https://github.com/sgl-project/sglang/pull/41548) | merged | [Refactor] Centralize decoder output access | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-29 | [#41549](https://github.com/sgl-project/sglang/pull/41549) | merged | [Refactor] Carry residual state across stage boundaries | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-29 | [#41551](https://github.com/sgl-project/sglang/pull/41551) | merged | [Refactor] Select reduction fusion at the consumer | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-29 | [#41552](https://github.com/sgl-project/sglang/pull/41552) | merged | [Refactor] Construct independent decoder stage boundaries | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-29 | [#41554](https://github.com/sgl-project/sglang/pull/41554) | merged | [Refactor] Retire the layer facade and simplify boundary internals | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-29 | [#41555](https://github.com/sgl-project/sglang/pull/41555) | merged | [Refactor] Rename the module to layer_boundary | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-29 | [#40980](https://github.com/sgl-project/sglang/pull/40980) | merged | [Fix] MoE: require TopK layer_id to ensure routed expert captures | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-30 | [#41750](https://github.com/sgl-project/sglang/pull/41750) | merged | [Refactor] Rename layer boundary protocols, contracts and helpers | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-30 | [#41812](https://github.com/sgl-project/sglang/pull/41812) | merged | [Refactor] Drop model placement attributes and parameters nothing reads | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-09-30 | [#41816](https://github.com/sgl-project/sglang/pull/41816) | merged | [Refactor] Add make_pp_layers so models stop handing their PP position down | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-03 | [#42301](https://github.com/sgl-project/sglang/pull/42301) | merged | [Refactor] Let stage boundaries complete every stage-output sum | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-03 | [#42312](https://github.com/sgl-project/sglang/pull/42312) | merged | [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-04 | [#42481](https://github.com/sgl-project/sglang/pull/42481) | merged | [Refactor] Build layer stacks in order with append_stages | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-07 | [#42426](https://github.com/sgl-project/sglang/pull/42426) | merged | [Refactor] Let linear layers select their parallel group | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-07 | [#42589](https://github.com/sgl-project/sglang/pull/42589) | merged | [Refactor] Load auxiliary and expert checkpoints using owner partitions | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-10 | [#43460](https://github.com/sgl-project/sglang/pull/43460) | merged | [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-19 | [#44690](https://github.com/sgl-project/sglang/pull/44690) | merged | [Refactor] kernels/diffusion/tests: Prune dead code and fix tests that never ran | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-20 | [#44993](https://github.com/sgl-project/sglang/pull/44993) | merged | [Refactor] moe: Derive layer contracts from the selected quant method | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-21 | [#45662](https://github.com/sgl-project/sglang/pull/45662) | merged | [Fix] bailing: Renormalize top-k routing weights by default for Ling-2.5/2.6 | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-10-23 | [#45917](https://github.com/sgl-project/sglang/pull/45917) | merged | [Fix] moe: Preserve CUTLASS routing metadata and execution budgets | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-11-02 | [#38719](https://github.com/sgl-project/sglang/pull/38719) | merged | [Fix] moe: Preserve FP32 router precision across model gates | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-11-06 | [#48781](https://github.com/sgl-project/sglang/pull/48781) | merged | [Refactor] utils: Split `common.py` into topic modules and owner packages | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-11-06 | [#48399](https://github.com/sgl-project/sglang/pull/48399) | merged | [Refactor] env: Dispatch on the GPU architecture instead of env vars that restate it | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-11-13 | [#48629](https://github.com/sgl-project/sglang/pull/48629) | merged | [Perf] models: use fused apply_qk_norm in Exaone, HunYuan-V3, AfMoE, and BailingMoE | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-11-20 | [#50823](https://github.com/sgl-project/sglang/pull/50823) | merged | [Feat] xpu: Consolidate simple XPU enablements | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-11-25 | [#50804](https://github.com/sgl-project/sglang/pull/50804) | merged | [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4) | `python/sglang/srt/models/bailing_moe_linear.py`, `test/registered/unit/models/test_bailing_moe_linear.py` |
| 2026-11-28 | [#52304](https://github.com/sgl-project/sglang/pull/52304) | merged | [Fix] awq: Match modules_to_not_convert against a fused layer's shards | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-12-02 | [#54271](https://github.com/sgl-project/sglang/pull/54271) | merged | [Doc] cookbook: Browse models by modality and use case from page tags | `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` |
| 2026-12-07 | [#55842](https://github.com/sgl-project/sglang/pull/55842) | merged | [Refactor] layers: Move shared helpers out of model modules to their owners | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-12-07 | [#56084](https://github.com/sgl-project/sglang/pull/56084) | merged | [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-12-14 | [#57938](https://github.com/sgl-project/sglang/pull/57938) | merged | [Doc] cookbook: Link recipe and directory tags to matching models | `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` |
| 2026-12-17 | [#58989](https://github.com/sgl-project/sglang/pull/58989) | merged | [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy | `docs/src/snippets/configs/inclusionAI/ring-25-1t.jsx`, `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` |
| 2026-12-20 | [#59086](https://github.com/sgl-project/sglang/pull/59086) | merged | [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup | `python/sglang/srt/models/bailing_moe_linear.py` |
| 2026-12-25 | [#61350](https://github.com/sgl-project/sglang/pull/61350) | merged | [Doc] docs: Unify Cookbook overviews, refine modals, tables, and HIG | `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` |

## 逐 PR diff 审计卡

### PR #8680 - Support bailing moe

- 链接: https://github.com/sgl-project/sglang/pull/8680
- 状态/时间: merged / 2025-08-06
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+427/-0，可读 patch 441 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Support bailing moe」；模型线: Ring 2.5；类别: 文档/测试/CI；主要 diff: `python/sglang/srt/models/bailing_moe.py`, `test/srt/models/test_generation_models.py`, `docs/supported_models/generative_models.md`；技术摘要: 覆盖「Support bailing moe」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`, `test/srt/models/test_generation_models.py`, `docs/supported_models/generative_models.md`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: BailingAttention, __init__, forward, BailingMLP，涉及 `BailingAttention, __init__, forward`；`test/srt/models/test_generation_models.py` modified +1/-0 (1 lines); hunks: -67,6 +67,7 @@ class ModelCase:; symbols: ModelCase，涉及 `ModelCase`；`docs/supported_models/generative_models.md` modified +1/-0 (1 lines); hunks: -47,5 +47,6 @@ in the GitHub search bar.。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` added +425/-0 (425 lines); hunks: -0,0 +1,425; symbols: BailingAttention, __init__, forward, BailingMLP
  - `test/srt/models/test_generation_models.py` modified +1/-0 (1 lines); hunks: -67,6 +67,7 @@ class ModelCase:; symbols: ModelCase
  - `docs/supported_models/generative_models.md` modified +1/-0 (1 lines); hunks: -47,5 +47,6 @@ in the GitHub search bar.
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -0,0 +1,425 @@
+# Copyright 2023-2024 SGLang Team
+# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/bailing_moe.py
+from collections.abc import Iterable
+from typing import Optional, Tuple
+import torch
+import torch.nn.functional as F
diff -- test/srt/models/test_generation_models.py
@@ -67,6 +67,7 @@ class ModelCase:
+    ModelCase("inclusionAI/Ling-lite", trust_remote_code=True),
diff -- docs/supported_models/generative_models.md
@@ -47,5 +47,6 @@ in the GitHub search bar.
+| **Ling** (16.8B–290B) | `inclusionAI/Ling-lite`, `inclusionAI/Ling-plus` | InclusionAI’s open MoE models. Ling-Lite has 16.8B total / 2.75B active parameters, and Ling-Plus has
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` added +425/-0
  - tests: `test/srt/models/test_generation_models.py` modified +1/-0
  - docs: `docs/supported_models/generative_models.md` modified +1/-0
- 验证与风险: diff 自带测试面 `test/srt/models/test_generation_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #10359 - Support LingV2 model

- 链接: https://github.com/sgl-project/sglang/pull/10359
- 状态/时间: merged / 2025-09-12
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 7 个文件，+1165/-221，可读 patch 1642 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Support LingV2 model」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json`；技术摘要: 覆盖「Support LingV2 model」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +795/-218 (1013 lines); hunks: -1,19 +1,51; -22,356 +54,828; symbols: BailingAttention, BailingMoEMLP, __init__, forward，涉及 `BailingAttention, BailingMoEMLP, __init__`；`python/sglang/srt/models/bailing_moe_nextn.py` added +168/-0 (168 lines); hunks: -0,0 +1,168; symbols: BailingMoEModelNextN, __init__, forward, BailingMoeForCausalLMNextN，涉及 `BailingMoEModelNextN, __init__, forward`；`python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json` added +146/-0 (146 lines); hunks: -0,0 +1,146；`python/sglang/srt/layers/linear.py` modified +32/-0 (32 lines); hunks: -893,6 +893,35 @@ def _load_fused_module_from_checkpoint(; -906,6 +935,9 @@ def weight_loader_v2(; symbols: _load_fused_module_from_checkpoint, _load_qkv_block_scale, weight_loader_v2，涉及 `_load_fused_module_from_checkpoint, _load_qkv_block_scale, weight_loader_v2`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +795/-218 (1013 lines); hunks: -1,19 +1,51; -22,356 +54,828; symbols: BailingAttention, BailingMoEMLP, __init__, forward
  - `python/sglang/srt/models/bailing_moe_nextn.py` added +168/-0 (168 lines); hunks: -0,0 +1,168; symbols: BailingMoEModelNextN, __init__, forward, BailingMoeForCausalLMNextN
  - `python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json` added +146/-0 (146 lines); hunks: -0,0 +1,146
  - `python/sglang/srt/layers/linear.py` modified +32/-0 (32 lines); hunks: -893,6 +893,35 @@ def _load_fused_module_from_checkpoint(; -906,6 +935,9 @@ def weight_loader_v2(; symbols: _load_fused_module_from_checkpoint, _load_qkv_block_scale, weight_loader_v2
  - `python/sglang/srt/configs/model_config.py` modified +5/-0 (5 lines); hunks: -141,6 +141,11 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -1,19 +1,51 @@
-# Copyright 2023-2024 SGLang Team
-# Adapted from https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/bailing_moe.py
-from collections.abc import Iterable
-from typing import Optional, Tuple
+# coding=utf-8
+# Copyright 2023 Antgroup and The HuggingFace Inc. team. All rights reserved.
diff -- python/sglang/srt/models/bailing_moe_nextn.py
@@ -0,0 +1,168 @@
+# coding=utf-8
+# Copyright 2023 Antgroup and The HuggingFace Inc. team. All rights reserved.
+#
+# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
+# and OPT implementations in this library. It has been modified from its
+# original forms to accommodate minor architectural differences compared
diff -- python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json
@@ -0,0 +1,146 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +795/-218; `python/sglang/srt/models/bailing_moe_nextn.py` added +168/-0; `python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json` added +146/-0; `python/sglang/srt/layers/linear.py` modified +32/-0; `python/sglang/srt/configs/model_config.py` modified +5/-0; `python/sglang/srt/server_args.py` modified +8/-1
  - other: `benchmark/kernels/fused_moe_triton/tuning_fused_moe_triton.py` modified +11/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/model_config.py`, `python/sglang/srt/layers/linear.py`, `python/sglang/srt/layers/moe/fused_moe_triton/configs/triton_3_4_0/E=256,N=512,device_name=NVIDIA_H20.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #10362 - Fix Bailing MoE model bugs

- 链接: https://github.com/sgl-project/sglang/pull/10362
- 状态/时间: merged / 2025-09-12
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+8/-5，可读 patch 41 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix Bailing MoE model bugs」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/server_args.py`；技术摘要: 覆盖「Fix Bailing MoE model bugs」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/server_args.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +7/-4 (11 lines); hunks: -128,7 +128,9 @@ def forward(; -328,7 +330,7 @@ def forward_normal_dual_stream(; symbols: forward, forward_normal_dual_stream, forward_normal，涉及 `forward, forward_normal_dual_stream, forward_normal`；`python/sglang/srt/server_args.py` modified +1/-1 (2 lines); hunks: -757,7 +757,7 @@ def __post_init__(self):; symbols: __post_init__，涉及 `__post_init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +7/-4 (11 lines); hunks: -128,7 +128,9 @@ def forward(; -328,7 +330,7 @@ def forward_normal_dual_stream(; symbols: forward, forward_normal_dual_stream, forward_normal
  - `python/sglang/srt/server_args.py` modified +1/-1 (2 lines); hunks: -757,7 +757,7 @@ def __post_init__(self):; symbols: __post_init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -128,7 +128,9 @@ def forward(
-        hidden_states, _ = self.down_proj(hidden_states)
+        hidden_states, _ = self.down_proj(
+            hidden_states, skip_all_reduce=use_reduce_scatter
+        )
@@ -328,7 +330,7 @@ def forward_normal_dual_stream(
-        shared_output = self._forward_shared_experts(hidden_states)
diff -- python/sglang/srt/server_args.py
@@ -757,7 +757,7 @@ def __post_init__(self):
-                "BailingMoeV2ForCausalLM",
+                "BailingMoeForCausalLM",
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +7/-4; `python/sglang/srt/server_args.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/server_args.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #9338 - Refactor TopK to ensure readability and extensibility

- 链接: https://github.com/sgl-project/sglang/pull/9338
- 状态/时间: merged / 2025-09-15
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 14 个文件，+52/-47，可读 patch 296 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Refactor TopK to ensure readability and extensibility」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/moe/topk.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`；技术摘要: 覆盖「Refactor TopK to ensure readability and extensibility」；主要实现面是 `python/sglang/srt/layers/moe/topk.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/moe/topk.py` modified +30/-9 (39 lines); hunks: -19,6 +19,7; -51,6 +52,9; symbols: TopKConfig, __init__, forward_native，涉及 `TopKConfig, __init__, forward_native`；`python/sglang/srt/models/deepseek_v2.py` modified +7/-12 (19 lines); hunks: -65,14 +65,10; -375,21 +371,20 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +0/-10 (10 lines); hunks: -74,16 +74,6; symbols: _is_fp4_quantization_enabled, selection, _get_tile_tokens_dim，涉及 `_is_fp4_quantization_enabled, selection, _get_tile_tokens_dim`；`python/sglang/srt/layers/moe/ep_moe/layer.py` modified +4/-4 (8 lines); hunks: -888,7 +888,7 @@ def _forward_ll(dispatch_output: DeepEPLLOutput):; -901,8 +901,7 @@ def get_moe_impl_class(quant_config: Optional[QuantizationCo...; symbols: _forward_ll, get_moe_impl_class，涉及 `_forward_ll, get_moe_impl_class`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/moe/topk.py` modified +30/-9 (39 lines); hunks: -19,6 +19,7; -51,6 +52,9; symbols: TopKConfig, __init__, forward_native
  - `python/sglang/srt/models/deepseek_v2.py` modified +7/-12 (19 lines); hunks: -65,14 +65,10; -375,21 +371,20 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +0/-10 (10 lines); hunks: -74,16 +74,6; symbols: _is_fp4_quantization_enabled, selection, _get_tile_tokens_dim
  - `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +4/-4 (8 lines); hunks: -888,7 +888,7 @@ def _forward_ll(dispatch_output: DeepEPLLOutput):; -901,8 +901,7 @@ def get_moe_impl_class(quant_config: Optional[QuantizationCo...; symbols: _forward_ll, get_moe_impl_class
  - `python/sglang/srt/models/longcat_flash.py` modified +2/-2 (4 lines); hunks: -260,7 +260,7 @@ def __init__(; -853,7 +853,7 @@ def load_weights(self, weights: Iterable[Tuple[str, torch.Te...; symbols: __init__, load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/moe/topk.py
@@ -19,6 +19,7 @@
+    TYPE_CHECKING,
@@ -51,6 +52,9 @@
+if TYPE_CHECKING:
+    from sglang.srt.layers.quantization import QuantizationConfig
@@ -94,6 +98,7 @@ class TopKConfig:
+    output_format: Optional[TopKOutputFormat] = None
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -65,14 +65,10 @@
-    should_use_flashinfer_trtllm_moe,
-from sglang.srt.layers.moe.fused_moe_triton.layer import (
-    FusedMoE,
-    _is_fp4_quantization_enabled,
-)
-from sglang.srt.layers.moe.topk import TopK
diff -- python/sglang/srt/layers/moe/fused_moe_triton/layer.py
@@ -74,16 +74,6 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/moe/topk.py` modified +30/-9; `python/sglang/srt/models/deepseek_v2.py` modified +7/-12; `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +0/-10; `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +4/-4; `python/sglang/srt/models/longcat_flash.py` modified +2/-2; `python/sglang/srt/models/qwen3_next.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`, `python/sglang/srt/layers/moe/topk.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #10860 - fix bailing_moe with enable_dp_attention

- 链接: https://github.com/sgl-project/sglang/pull/10860
- 状态/时间: merged / 2025-09-24
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 23 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「fix bailing_moe with enable_dp_attention」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「fix bailing_moe with enable_dp_attention」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +2/-2 (4 lines); hunks: -45,12 +45,12; -702,7 +702,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +2/-2 (4 lines); hunks: -45,12 +45,12; -702,7 +702,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -45,12 +45,12 @@
+    is_dp_attention_enabled,
-    ReplicatedLinear,
@@ -702,7 +702,7 @@ def __init__(
-                use_attn_tp_group=global_server_args_dict["enable_dp_lm_head"],
+                enable_tp=not is_dp_attention_enabled(),
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #10749 - Fuse write kv buffer into rope for qwen3 moe & bailing moe

- 链接: https://github.com/sgl-project/sglang/pull/10749
- 状态/时间: merged / 2025-09-26
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+105/-34，可读 patch 207 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fuse write kv buffer into rope for qwen3 moe & bailing moe」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/utils.py`, `python/sglang/srt/models/gpt_oss.py`, `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「Fuse write kv buffer into rope for qwen3 moe & bailing moe」；主要实现面是 `python/sglang/srt/models/utils.py`, `python/sglang/srt/models/gpt_oss.py`, `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/utils.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: enable_fused_set_kv_buffer, create_fused_set_kv_buffer_arg，涉及 `enable_fused_set_kv_buffer, create_fused_set_kv_buffer_arg`；`python/sglang/srt/models/gpt_oss.py` modified +7/-30 (37 lines); hunks: -66,6 +66,10; -193,33 +197,6 @@ def forward_normal(; symbols: forward_normal, _enable_fused_set_kv_buffer, _create_fused_set_kv_buffer_arg, GptOssAttention，涉及 `forward_normal, _enable_fused_set_kv_buffer, _create_fused_set_kv_buffer_arg`；`python/sglang/srt/models/bailing_moe.py` modified +25/-2 (27 lines); hunks: -72,6 +72,10; -555,8 +559,27 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/qwen3_moe.py` modified +22/-2 (24 lines); hunks: -60,6 +60,10; -412,15 +416,31 @@ def forward_prepare(; symbols: forward_prepare, forward_core，涉及 `forward_prepare, forward_core`。
- 代码 diff 细节:
  - `python/sglang/srt/models/utils.py` added +51/-0 (51 lines); hunks: -0,0 +1,51; symbols: enable_fused_set_kv_buffer, create_fused_set_kv_buffer_arg
  - `python/sglang/srt/models/gpt_oss.py` modified +7/-30 (37 lines); hunks: -66,6 +66,10; -193,33 +197,6 @@ def forward_normal(; symbols: forward_normal, _enable_fused_set_kv_buffer, _create_fused_set_kv_buffer_arg, GptOssAttention
  - `python/sglang/srt/models/bailing_moe.py` modified +25/-2 (27 lines); hunks: -72,6 +72,10; -555,8 +559,27 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/qwen3_moe.py` modified +22/-2 (24 lines); hunks: -60,6 +60,10; -412,15 +416,31 @@ def forward_prepare(; symbols: forward_prepare, forward_core
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/utils.py
@@ -0,0 +1,51 @@
+# Copyright 2023-2025 SGLang Team
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
+#
+#     http://www.apache.org/licenses/LICENSE-2.0
diff -- python/sglang/srt/models/gpt_oss.py
@@ -66,6 +66,10 @@
+from sglang.srt.models.utils import (
+    create_fused_set_kv_buffer_arg,
+    enable_fused_set_kv_buffer,
+)
@@ -193,33 +197,6 @@ def forward_normal(
-def _enable_fused_set_kv_buffer(forward_batch: ForwardBatch):
diff -- python/sglang/srt/models/bailing_moe.py
@@ -72,6 +72,10 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/utils.py` added +51/-0; `python/sglang/srt/models/gpt_oss.py` modified +7/-30; `python/sglang/srt/models/bailing_moe.py` modified +25/-2; `python/sglang/srt/models/qwen3_moe.py` modified +22/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/gpt_oss.py`, `python/sglang/srt/models/qwen3_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #11331 - Deprecate `global_server_args_dict`

- 链接: https://github.com/sgl-project/sglang/pull/11331
- 状态/时间: merged / 2025-10-12
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 54 个文件，+240/-321，可读 patch 1946 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Deprecate `global_server_args_dict`」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py`；技术摘要: 覆盖「Deprecate `global_server_args_dict`」；主要实现面是 `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_v2.py` modified +23/-21 (44 lines); hunks: -35,7 +35,6; -108,10 +107,11; symbols: __init__，涉及 `__init__`；`python/sglang/srt/model_executor/model_runner.py` modified +16/-21 (37 lines); hunks: -83,10 +83,6; -125,7 +121,11; symbols: __init__, initialize, _get_attention_backend, _get_attention_backend_from_str，涉及 `__init__, initialize, _get_attention_backend`；`python/sglang/srt/models/glm4_moe.py` modified +8/-12 (20 lines); hunks: -56,18 +56,13; -77,6 +72,7; symbols: __init__, determine_num_fused_shared_experts，涉及 `__init__, determine_num_fused_shared_experts`；`python/sglang/srt/layers/logits_processor.py` modified +6/-10 (16 lines); hunks: -38,17 +38,15; -230,8 +228,8 @@ def __init__(; symbols: __init__, compute_logprobs_for_multi_item_scoring, forward，涉及 `__init__, compute_logprobs_for_multi_item_scoring, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v2.py` modified +23/-21 (44 lines); hunks: -35,7 +35,6; -108,10 +107,11; symbols: __init__
  - `python/sglang/srt/model_executor/model_runner.py` modified +16/-21 (37 lines); hunks: -83,10 +83,6; -125,7 +121,11; symbols: __init__, initialize, _get_attention_backend, _get_attention_backend_from_str
  - `python/sglang/srt/models/glm4_moe.py` modified +8/-12 (20 lines); hunks: -56,18 +56,13; -77,6 +72,7; symbols: __init__, determine_num_fused_shared_experts
  - `python/sglang/srt/layers/logits_processor.py` modified +6/-10 (16 lines); hunks: -38,17 +38,15; -230,8 +228,8 @@ def __init__(; symbols: __init__, compute_logprobs_for_multi_item_scoring, forward
  - `python/sglang/srt/models/qwen3_vl_moe.py` modified +3/-11 (14 lines); hunks: -38,20 +38,12
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -35,7 +35,6 @@
-from sglang.srt.debug_utils.dumper import dumper
@@ -108,10 +107,11 @@
-from sglang.srt.managers.schedule_batch import global_server_args_dict
+from sglang.srt.server_args import get_global_server_args
+from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
@@ -520,7 +520,7 @@ def __init__(
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -83,10 +83,6 @@
-from sglang.srt.managers.schedule_batch import (
-    GLOBAL_SERVER_ARGS_KEYS,
-    global_server_args_dict,
-)
@@ -125,7 +121,11 @@
-from sglang.srt.server_args import ServerArgs
diff -- python/sglang/srt/models/glm4_moe.py
@@ -56,18 +56,13 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_v2.py` modified +23/-21; `python/sglang/srt/model_executor/model_runner.py` modified +16/-21; `python/sglang/srt/models/glm4_moe.py` modified +8/-12; `python/sglang/srt/layers/logits_processor.py` modified +6/-10; `python/sglang/srt/models/qwen3_vl_moe.py` modified +3/-11; `python/sglang/srt/layers/communicator.py` modified +8/-5
- 验证与风险: diff 自带测试面 `test/srt/rl/test_fp32_lm_head.py`, `test/srt/test_gptqmodel_dynamic.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11465 - bailingMoE: Fix Key error of deepep_mode

- 链接: https://github.com/sgl-project/sglang/pull/11465
- 状态/时间: merged / 2025-10-12
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 18 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「bailingMoE: Fix Key error of deepep_mode」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「bailingMoE: Fix Key error of deepep_mode」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +2/-2 (4 lines); hunks: -54,7 +54,7; -293,7 +293,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +2/-2 (4 lines); hunks: -54,7 +54,7; -293,7 +293,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -54,7 +54,7 @@
-from sglang.srt.layers.moe import get_moe_a2a_backend
+from sglang.srt.layers.moe import get_deepep_mode, get_moe_a2a_backend
@@ -293,7 +293,7 @@ def __init__(
-                deepep_mode=DeepEPMode[global_server_args_dict["deepep_mode"]],
+                deepep_mode=get_deepep_mode(),
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #11520 - Revert "Deprecate `global_server_args_dict`"

- 链接: https://github.com/sgl-project/sglang/pull/11520
- 状态/时间: merged / 2025-10-13
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 54 个文件，+321/-240，可读 patch 1946 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Revert "Deprecate `global_server_args_dict`"」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py`；技术摘要: 覆盖「Revert "Deprecate `global_server_args_dict`"」；主要实现面是 `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_v2.py` modified +21/-23 (44 lines); hunks: -35,6 +35,7; -107,11 +108,10; symbols: __init__，涉及 `__init__`；`python/sglang/srt/model_executor/model_runner.py` modified +21/-16 (37 lines); hunks: -83,6 +83,10; -121,11 +125,7; symbols: __init__, initialize, _get_attention_backend, _get_attention_backend_from_str，涉及 `__init__, initialize, _get_attention_backend`；`python/sglang/srt/models/glm4_moe.py` modified +12/-8 (20 lines); hunks: -56,13 +56,18; -72,7 +77,6; symbols: __init__, determine_num_fused_shared_experts，涉及 `__init__, determine_num_fused_shared_experts`；`python/sglang/srt/layers/logits_processor.py` modified +10/-6 (16 lines); hunks: -38,15 +38,17; -228,8 +230,8 @@ def __init__(; symbols: __init__, compute_logprobs_for_multi_item_scoring, forward，涉及 `__init__, compute_logprobs_for_multi_item_scoring, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v2.py` modified +21/-23 (44 lines); hunks: -35,6 +35,7; -107,11 +108,10; symbols: __init__
  - `python/sglang/srt/model_executor/model_runner.py` modified +21/-16 (37 lines); hunks: -83,6 +83,10; -121,11 +125,7; symbols: __init__, initialize, _get_attention_backend, _get_attention_backend_from_str
  - `python/sglang/srt/models/glm4_moe.py` modified +12/-8 (20 lines); hunks: -56,13 +56,18; -72,7 +77,6; symbols: __init__, determine_num_fused_shared_experts
  - `python/sglang/srt/layers/logits_processor.py` modified +10/-6 (16 lines); hunks: -38,15 +38,17; -228,8 +230,8 @@ def __init__(; symbols: __init__, compute_logprobs_for_multi_item_scoring, forward
  - `python/sglang/srt/models/qwen3_vl_moe.py` modified +11/-3 (14 lines); hunks: -38,12 +38,20
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -35,6 +35,7 @@
+from sglang.srt.debug_utils.dumper import dumper
@@ -107,11 +108,10 @@
+from sglang.srt.managers.schedule_batch import global_server_args_dict
-from sglang.srt.server_args import get_global_server_args
-from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
@@ -520,7 +520,7 @@ def __init__(
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -83,6 +83,10 @@
+from sglang.srt.managers.schedule_batch import (
+    GLOBAL_SERVER_ARGS_KEYS,
+    global_server_args_dict,
+)
@@ -121,11 +125,7 @@
-from sglang.srt.server_args import (
diff -- python/sglang/srt/models/glm4_moe.py
@@ -56,13 +56,18 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_v2.py` modified +21/-23; `python/sglang/srt/model_executor/model_runner.py` modified +21/-16; `python/sglang/srt/models/glm4_moe.py` modified +12/-8; `python/sglang/srt/layers/logits_processor.py` modified +10/-6; `python/sglang/srt/models/qwen3_vl_moe.py` modified +11/-3; `python/sglang/srt/layers/communicator.py` modified +5/-8
- 验证与风险: diff 自带测试面 `test/srt/rl/test_fp32_lm_head.py`, `test/srt/test_gptqmodel_dynamic.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11528 - Depreate `global_server_args_dict`

- 链接: https://github.com/sgl-project/sglang/pull/11528
- 状态/时间: merged / 2025-10-13
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 54 个文件，+240/-321，可读 patch 1946 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Depreate `global_server_args_dict`」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py`；技术摘要: 覆盖「Depreate `global_server_args_dict`」；主要实现面是 `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/model_executor/model_runner.py`, `python/sglang/srt/models/glm4_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_v2.py` modified +23/-21 (44 lines); hunks: -35,7 +35,6; -108,10 +107,11; symbols: __init__，涉及 `__init__`；`python/sglang/srt/model_executor/model_runner.py` modified +16/-21 (37 lines); hunks: -83,10 +83,6; -125,7 +121,11; symbols: __init__, initialize, _get_attention_backend, _get_attention_backend_from_str，涉及 `__init__, initialize, _get_attention_backend`；`python/sglang/srt/models/glm4_moe.py` modified +8/-12 (20 lines); hunks: -56,18 +56,13; -77,6 +72,7; symbols: __init__, determine_num_fused_shared_experts，涉及 `__init__, determine_num_fused_shared_experts`；`python/sglang/srt/layers/logits_processor.py` modified +6/-10 (16 lines); hunks: -38,17 +38,15; -230,8 +228,8 @@ def __init__(; symbols: __init__, compute_logprobs_for_multi_item_scoring, forward，涉及 `__init__, compute_logprobs_for_multi_item_scoring, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_v2.py` modified +23/-21 (44 lines); hunks: -35,7 +35,6; -108,10 +107,11; symbols: __init__
  - `python/sglang/srt/model_executor/model_runner.py` modified +16/-21 (37 lines); hunks: -83,10 +83,6; -125,7 +121,11; symbols: __init__, initialize, _get_attention_backend, _get_attention_backend_from_str
  - `python/sglang/srt/models/glm4_moe.py` modified +8/-12 (20 lines); hunks: -56,18 +56,13; -77,6 +72,7; symbols: __init__, determine_num_fused_shared_experts
  - `python/sglang/srt/layers/logits_processor.py` modified +6/-10 (16 lines); hunks: -38,17 +38,15; -230,8 +228,8 @@ def __init__(; symbols: __init__, compute_logprobs_for_multi_item_scoring, forward
  - `python/sglang/srt/models/qwen3_vl_moe.py` modified +3/-11 (14 lines); hunks: -38,20 +38,12
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -35,7 +35,6 @@
-from sglang.srt.debug_utils.dumper import dumper
@@ -108,10 +107,11 @@
-from sglang.srt.managers.schedule_batch import global_server_args_dict
+from sglang.srt.server_args import get_global_server_args
+from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
@@ -520,7 +520,7 @@ def __init__(
diff -- python/sglang/srt/model_executor/model_runner.py
@@ -83,10 +83,6 @@
-from sglang.srt.managers.schedule_batch import (
-    GLOBAL_SERVER_ARGS_KEYS,
-    global_server_args_dict,
-)
@@ -125,7 +121,11 @@
-from sglang.srt.server_args import ServerArgs
diff -- python/sglang/srt/models/glm4_moe.py
@@ -56,18 +56,13 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_v2.py` modified +23/-21; `python/sglang/srt/model_executor/model_runner.py` modified +16/-21; `python/sglang/srt/models/glm4_moe.py` modified +8/-12; `python/sglang/srt/layers/logits_processor.py` modified +6/-10; `python/sglang/srt/models/qwen3_vl_moe.py` modified +3/-11; `python/sglang/srt/layers/communicator.py` modified +8/-5
- 验证与风险: diff 自带测试面 `test/srt/rl/test_fp32_lm_head.py`, `test/srt/test_gptqmodel_dynamic.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11685 - [Lint] Add `python/sglang` to ruff F401 checks and remove unused imports in files

- 链接: https://github.com/sgl-project/sglang/pull/11685
- 状态/时间: merged / 2025-10-17
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 151 个文件，+124/-406，可读 patch 1915 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Lint] Add `python/sglang` to ruff F401 checks and remove unused imports in files」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/quantization/w8a8_int8.py`, `python/sglang/srt/models/qwen2_audio.py`, `python/sglang/srt/models/longcat_flash.py`；技术摘要: 覆盖「[Lint] Add `python/sglang` to ruff F401 checks and remove unused imports in files」；主要实现面是 `python/sglang/srt/layers/quantization/w8a8_int8.py`, `python/sglang/srt/models/qwen2_audio.py`, `python/sglang/srt/models/longcat_flash.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/quantization/w8a8_int8.py` modified +2/-18 (20 lines); hunks: -1,28 +1,12；`python/sglang/srt/models/qwen2_audio.py` modified +2/-15 (17 lines); hunks: -23,30 +23,18; -60,7 +48,6；`python/sglang/srt/models/longcat_flash.py` modified +1/-14 (15 lines); hunks: -44,9 +44,7; -87,20 +85,15；`python/sglang/srt/models/longcat_flash_nextn.py` modified +2/-13 (15 lines); hunks: -32,14 +32,10; -75,7 +71,6。
- 代码 diff 细节:
  - `python/sglang/srt/layers/quantization/w8a8_int8.py` modified +2/-18 (20 lines); hunks: -1,28 +1,12
  - `python/sglang/srt/models/qwen2_audio.py` modified +2/-15 (17 lines); hunks: -23,30 +23,18; -60,7 +48,6
  - `python/sglang/srt/models/longcat_flash.py` modified +1/-14 (15 lines); hunks: -44,9 +44,7; -87,20 +85,15
  - `python/sglang/srt/models/longcat_flash_nextn.py` modified +2/-13 (15 lines); hunks: -32,14 +32,10; -75,7 +71,6
  - `python/sglang/srt/models/mimo.py` modified +2/-13 (15 lines); hunks: -1,28 +1,17
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/quantization/w8a8_int8.py
@@ -1,28 +1,12 @@
-import importlib
-import sys
-from typing import (
-    TYPE_CHECKING,
-    Any,
-    Callable,
diff -- python/sglang/srt/models/qwen2_audio.py
@@ -23,30 +23,18 @@
-import math
-from functools import lru_cache, partial
-from typing import Any, Iterable, List, Optional, Tuple, Type, TypedDict
+from typing import Any, Iterable, List, Optional, Tuple
-import torch.nn.functional as F
-from einops import rearrange
diff -- python/sglang/srt/models/longcat_flash.py
@@ -44,9 +44,7 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/quantization/w8a8_int8.py` modified +2/-18; `python/sglang/srt/models/qwen2_audio.py` modified +2/-15; `python/sglang/srt/models/longcat_flash.py` modified +1/-14; `python/sglang/srt/models/longcat_flash_nextn.py` modified +2/-13; `python/sglang/srt/models/mimo.py` modified +2/-13; `python/sglang/srt/layers/quantization/compressed_tensors/compressed_tensors_moe.py` modified +3/-10
- 验证与风险: diff 自带测试面 `python/sglang/test/attention/test_flashattn_mla_backend.py`, `python/sglang/test/attention/test_prefix_chunk_info.py`, `python/sglang/test/few_shot_gsm8k_engine.py`, `python/sglang/test/simple_eval_gpqa.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #11847 - [9/N] MoE Refactor: cleanup dispatcher interfaces

- 链接: https://github.com/sgl-project/sglang/pull/11847
- 状态/时间: merged / 2025-10-20
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 24 个文件，+394/-428，可读 patch 1948 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[9/N] MoE Refactor: cleanup dispatcher interfaces」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`, `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`；技术摘要: 覆盖「[9/N] MoE Refactor: cleanup dispatcher interfaces」；主要实现面是 `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`, `python/sglang/srt/layers/moe/ep_moe/layer.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +86/-91 (177 lines); hunks: -7,6 +7,7; -15,6 +16,7; symbols: DeepEPNormalOutput, format, DeepEPLLOutput, __init__，涉及 `DeepEPNormalOutput, format, DeepEPLLOutput`；`python/sglang/srt/layers/moe/ep_moe/layer.py` modified +69/-99 (168 lines); hunks: -20,18 +20,14; -109,23 +105,6 @@ def __init__(; symbols: __init__, forward, dispatch，涉及 `__init__, forward, dispatch`；`python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +44/-35 (79 lines); hunks: -11,14 +11,19; -32,6 +37,7; symbols: _get_tile_tokens_dim, create_moe_dispatcher, FusedMoeWeightScaleSupported, __init__，涉及 `_get_tile_tokens_dim, create_moe_dispatcher, FusedMoeWeightScaleSupported`；`python/sglang/srt/layers/moe/token_dispatcher/mooncake.py` modified +37/-39 (76 lines); hunks: -5,13 +5,15; -27,16 +29,15; symbols: MooncakeDispatchOutput, __init__, dispatch_a, dispatch_b，涉及 `MooncakeDispatchOutput, __init__, dispatch_a`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +86/-91 (177 lines); hunks: -7,6 +7,7; -15,6 +16,7; symbols: DeepEPNormalOutput, format, DeepEPLLOutput, __init__
  - `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +69/-99 (168 lines); hunks: -20,18 +20,14; -109,23 +105,6 @@ def __init__(; symbols: __init__, forward, dispatch
  - `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +44/-35 (79 lines); hunks: -11,14 +11,19; -32,6 +37,7; symbols: _get_tile_tokens_dim, create_moe_dispatcher, FusedMoeWeightScaleSupported, __init__
  - `python/sglang/srt/layers/moe/token_dispatcher/mooncake.py` modified +37/-39 (76 lines); hunks: -5,13 +5,15; -27,16 +29,15; symbols: MooncakeDispatchOutput, __init__, dispatch_a, dispatch_b
  - `python/sglang/srt/models/deepseek_v2.py` modified +14/-46 (60 lines); hunks: -74,7 +74,6; -113,10 +112,7; symbols: __init__, forward_deepep, _forward_shared_experts_and_put_results, op_select_experts
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/moe/token_dispatcher/deepep.py
@@ -7,6 +7,7 @@
+from sglang.srt.layers.dp_attention import get_is_extend_in_batch
@@ -15,6 +16,7 @@
+from sglang.srt.layers.moe.topk import TopKOutput
@@ -51,8 +53,6 @@
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch
@@ -61,9 +61,9 @@
diff -- python/sglang/srt/layers/moe/ep_moe/layer.py
@@ -20,18 +20,14 @@
+from sglang.srt.layers.moe.topk import TopKOutput
-from sglang.srt.layers.quantization.modelopt_quant import (
-    CUTEDSL_MOE_NVFP4_DISPATCH,
-    ModelOptNvFp4FusedMoEMethod,
-)
-from sglang.srt.model_executor.forward_batch_info import ForwardBatch
diff -- python/sglang/srt/layers/moe/fused_moe_triton/layer.py
@@ -11,14 +11,19 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/moe/token_dispatcher/deepep.py` modified +86/-91; `python/sglang/srt/layers/moe/ep_moe/layer.py` modified +69/-99; `python/sglang/srt/layers/moe/fused_moe_triton/layer.py` modified +44/-35; `python/sglang/srt/layers/moe/token_dispatcher/mooncake.py` modified +37/-39; `python/sglang/srt/models/deepseek_v2.py` modified +14/-46; `python/sglang/srt/layers/moe/token_dispatcher/standard.py` modified +46/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/dp_attention.py`, `python/sglang/srt/layers/moe/ep_moe/kernels.py`, `python/sglang/srt/layers/moe/ep_moe/layer.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #12369 - Enable bailing_moe to support TP=16

- 链接: https://github.com/sgl-project/sglang/pull/12369
- 状态/时间: merged / 2025-10-31
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+9/-2，可读 patch 24 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Enable bailing_moe to support TP=16」；模型线: Ring 2.5；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「Enable bailing_moe to support TP=16」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +9/-2 (11 lines); hunks: -420,14 +420,21 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +9/-2 (11 lines); hunks: -420,14 +420,21 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -420,14 +420,21 @@ def __init__(
-        assert self.total_kv_heads % attn_tp_size == 0
+        if self.total_kv_heads >= attn_tp_size:
+            # Number of KV heads is greater than TP size, so we partition
+            # the KV heads across multiple tensor parallel GPUs.
+            assert self.total_kv_heads % attn_tp_size == 0
+        else:
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +9/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #14337 - remove unecessary dual stream token threshold from the rest of models (qwen moe, kimi linear, etc.)

- 链接: https://github.com/sgl-project/sglang/pull/14337
- 状态/时间: merged / 2025-12-07
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+0/-8，可读 patch 50 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「remove unecessary dual stream token threshold from the rest of models (qwen moe, kimi linear, etc.)」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/kimi_linear.py`, `python/sglang/srt/models/llada2.py`；技术摘要: 覆盖「remove unecessary dual stream token threshold from the rest of models (qwen moe, kimi linear, etc.)」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/kimi_linear.py`, `python/sglang/srt/models/llada2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +0/-2 (2 lines); hunks: -349,11 +349,9 @@ def forward_normal(; symbols: forward_normal，涉及 `forward_normal`；`python/sglang/srt/models/kimi_linear.py` modified +0/-2 (2 lines); hunks: -125,13 +125,11 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward，涉及 `forward`；`python/sglang/srt/models/llada2.py` modified +0/-2 (2 lines); hunks: -349,11 +349,9 @@ def forward_normal(; symbols: forward_normal，涉及 `forward_normal`；`python/sglang/srt/models/qwen2_moe.py` modified +0/-2 (2 lines); hunks: -275,11 +275,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +0/-2 (2 lines); hunks: -349,11 +349,9 @@ def forward_normal(; symbols: forward_normal
  - `python/sglang/srt/models/kimi_linear.py` modified +0/-2 (2 lines); hunks: -125,13 +125,11 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Te...; symbols: forward
  - `python/sglang/srt/models/llada2.py` modified +0/-2 (2 lines); hunks: -349,11 +349,9 @@ def forward_normal(; symbols: forward_normal
  - `python/sglang/srt/models/qwen2_moe.py` modified +0/-2 (2 lines); hunks: -275,11 +275,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -349,11 +349,9 @@ def forward_normal(
-        DUAL_STREAM_TOKEN_THRESHOLD = 1024
-            and hidden_states.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
diff -- python/sglang/srt/models/kimi_linear.py
@@ -125,13 +125,11 @@ def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        DUAL_STREAM_TOKEN_THRESHOLD = 1024
-            and hidden_states.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
diff -- python/sglang/srt/models/llada2.py
@@ -349,11 +349,9 @@ def forward_normal(
-        DUAL_STREAM_TOKEN_THRESHOLD = 1024
-            and hidden_states.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
diff -- python/sglang/srt/models/qwen2_moe.py
@@ -275,11 +275,9 @@ def forward(
-        DUAL_STREAM_TOKEN_THRESHOLD = 1024
-            and hidden_states.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +0/-2; `python/sglang/srt/models/kimi_linear.py` modified +0/-2; `python/sglang/srt/models/llada2.py` modified +0/-2; `python/sglang/srt/models/qwen2_moe.py` modified +0/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/kimi_linear.py`, `python/sglang/srt/models/llada2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #13730 - [bugfix] fix TBO crashes when attn_tp_size > 1

- 链接: https://github.com/sgl-project/sglang/pull/13730
- 状态/时间: merged / 2025-12-12
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 20 个文件，+285/-16，可读 patch 617 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[bugfix] fix TBO crashes when attn_tp_size > 1」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/communicator.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「[bugfix] fix TBO crashes when attn_tp_size > 1」；主要实现面是 `python/sglang/srt/layers/communicator.py`, `python/sglang/srt/model_executor/forward_batch_info.py`, `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/communicator.py` modified +14/-1 (15 lines); hunks: -217,14 +217,16 @@ class _LayerModeComputationContext:; -273,6 +275,15 @@ def _compute_mlp_mode(cls, context: _LayerModeComputationCo...; symbols: _LayerModeComputationContext, previous_layer, _compute_mlp_mode, _should_gather_for_tbo，涉及 `_LayerModeComputationContext, previous_layer, _compute_mlp_mode`；`python/sglang/srt/model_executor/forward_batch_info.py` modified +9/-0 (9 lines); hunks: -376,6 +376,7 @@ class ForwardBatch:; -852,6 +853,14 @@ def prepare_mlp_sync_batch(self, model_runner: ModelRunner):; symbols: ForwardBatch, prepare_mlp_sync_batch, _pad_inputs_to_size，涉及 `ForwardBatch, prepare_mlp_sync_batch, _pad_inputs_to_size`；`python/sglang/srt/models/bailing_moe.py` modified +4/-0 (4 lines); hunks: -582,12 +582,16 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/falcon_h1.py` modified +3/-1 (4 lines); hunks: -198,15 +198,17 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/communicator.py` modified +14/-1 (15 lines); hunks: -217,14 +217,16 @@ class _LayerModeComputationContext:; -273,6 +275,15 @@ def _compute_mlp_mode(cls, context: _LayerModeComputationCo...; symbols: _LayerModeComputationContext, previous_layer, _compute_mlp_mode, _should_gather_for_tbo
  - `python/sglang/srt/model_executor/forward_batch_info.py` modified +9/-0 (9 lines); hunks: -376,6 +376,7 @@ class ForwardBatch:; -852,6 +853,14 @@ def prepare_mlp_sync_batch(self, model_runner: ModelRunner):; symbols: ForwardBatch, prepare_mlp_sync_batch, _pad_inputs_to_size
  - `python/sglang/srt/models/bailing_moe.py` modified +4/-0 (4 lines); hunks: -582,12 +582,16 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/falcon_h1.py` modified +3/-1 (4 lines); hunks: -198,15 +198,17 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/longcat_flash.py` modified +4/-0 (4 lines); hunks: -380,6 +380,8 @@ def __init__(; -398,6 +400,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/communicator.py
@@ -217,14 +217,16 @@ class _LayerModeComputationContext:
+    is_next_layer_sparse: Optional[bool]
+            num_layers=self.num_layers,
-            num_layers=self.num_layers,
+            is_next_layer_sparse=self.is_layer_sparse,
@@ -273,6 +275,15 @@ def _compute_mlp_mode(cls, context: _LayerModeComputationContext):
+    @classmethod
diff -- python/sglang/srt/model_executor/forward_batch_info.py
@@ -376,6 +376,7 @@ class ForwardBatch:
+    tbo_padded_len: Optional[int] = None
@@ -852,6 +853,14 @@ def prepare_mlp_sync_batch(self, model_runner: ModelRunner):
+        # TODO: The following is added to make sure sub-batch input_ids are padded
+        # to the multiple of attn_tp_size. It can likely be removed after this
+        # function is refactored and merged into the Scheduler.
+        if self.tbo_children:
diff -- python/sglang/srt/models/bailing_moe.py
@@ -582,12 +582,16 @@ def __init__(
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/communicator.py` modified +14/-1; `python/sglang/srt/model_executor/forward_batch_info.py` modified +9/-0; `python/sglang/srt/models/bailing_moe.py` modified +4/-0; `python/sglang/srt/models/falcon_h1.py` modified +3/-1; `python/sglang/srt/models/longcat_flash.py` modified +4/-0; `python/sglang/srt/models/qwen3_next.py` modified +4/-0
- 验证与风险: diff 自带测试面 `test/srt/ep/test_deepep_small.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #15526 - Optimize Bailing-MoE with FlashInfer Fused All-Reduce

- 链接: https://github.com/sgl-project/sglang/pull/15526
- 状态/时间: merged / 2025-12-21
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+58/-20，可读 patch 182 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Optimize Bailing-MoE with FlashInfer Fused All-Reduce」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「Optimize Bailing-MoE with FlashInfer Fused All-Reduce」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +58/-20 (78 lines); hunks: -19,7 +19,7; -54,7 +54,11; symbols: forward, forward_normal_dual_stream, forward_normal，涉及 `forward, forward_normal_dual_stream, forward_normal`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +58/-20 (78 lines); hunks: -19,7 +19,7; -54,7 +54,11; symbols: forward, forward_normal_dual_stream, forward_normal
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -19,7 +19,7 @@
-from typing import Iterable, Optional, Tuple, Union
+from typing import Iterable, List, Optional, Tuple, Union
@@ -54,7 +54,11 @@
-from sglang.srt.layers.moe import get_deepep_mode, get_moe_a2a_backend
+from sglang.srt.layers.moe import (
+    get_deepep_mode,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +58/-20
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15835 - [Feature] JIT Fused QK norm + qk norm clean up

- 链接: https://github.com/sgl-project/sglang/pull/15835
- 状态/时间: merged / 2025-12-28
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 15 个文件，+827/-127，可读 patch 1151 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Feature] JIT Fused QK norm + qk norm clean up」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/utils.py`, `python/sglang/srt/models/qwen3_moe.py`, `python/sglang/srt/models/qwen3.py`；技术摘要: 覆盖「[Feature] JIT Fused QK norm + qk norm clean up」；主要实现面是 `python/sglang/srt/models/utils.py`, `python/sglang/srt/models/qwen3_moe.py`, `python/sglang/srt/models/qwen3.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/utils.py` modified +80/-5 (85 lines); hunks: -11,24 +11,27; -113,6 +116,8 @@ def create_fused_set_kv_buffer_arg(; symbols: create_fused_set_kv_buffer_arg, rot_pos_ids, apply_qk_norm，涉及 `create_fused_set_kv_buffer_arg, rot_pos_ids, apply_qk_norm`；`python/sglang/srt/models/qwen3_moe.py` modified +9/-27 (36 lines); hunks: -57,12 +57,12; -498,31 +498,6 @@ def __init__(; symbols: __init__, _apply_qk_norm, op_prepare, apply_qk_norm_rope，涉及 `__init__, _apply_qk_norm, op_prepare`；`python/sglang/srt/models/qwen3.py` modified +9/-24 (33 lines); hunks: -21,14 +21,14; -138,32 +138,17 @@ def __init__(; symbols: __init__, _apply_qk_norm, forward_prepare_native，涉及 `__init__, _apply_qk_norm, forward_prepare_native`；`python/sglang/srt/models/bailing_moe.py` modified +9/-23 (32 lines); hunks: -75,6 +75,7; -507,28 +508,6 @@ def __init__(; symbols: __init__, _apply_qk_norm, forward，涉及 `__init__, _apply_qk_norm, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/utils.py` modified +80/-5 (85 lines); hunks: -11,24 +11,27; -113,6 +116,8 @@ def create_fused_set_kv_buffer_arg(; symbols: create_fused_set_kv_buffer_arg, rot_pos_ids, apply_qk_norm
  - `python/sglang/srt/models/qwen3_moe.py` modified +9/-27 (36 lines); hunks: -57,12 +57,12; -498,31 +498,6 @@ def __init__(; symbols: __init__, _apply_qk_norm, op_prepare, apply_qk_norm_rope
  - `python/sglang/srt/models/qwen3.py` modified +9/-24 (33 lines); hunks: -21,14 +21,14; -138,32 +138,17 @@ def __init__(; symbols: __init__, _apply_qk_norm, forward_prepare_native
  - `python/sglang/srt/models/bailing_moe.py` modified +9/-23 (32 lines); hunks: -75,6 +75,7; -507,28 +508,6 @@ def __init__(; symbols: __init__, _apply_qk_norm, forward
  - `python/sglang/srt/models/glm4_moe.py` modified +9/-23 (32 lines); hunks: -75,6 +75,7; -250,28 +251,6 @@ def __init__(; symbols: __init__, _apply_qk_norm, op_prepare, forward_prepare
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/utils.py
@@ -11,24 +11,27 @@
+from __future__ import annotations
-from typing import Any, Optional
+from typing import TYPE_CHECKING, Any, Optional, Tuple
+from sglang.jit_kernel.norm import can_use_fused_inplace_qknorm, fused_inplace_qknorm
+from sglang.jit_kernel.utils import register_jit_op
+from sglang.srt.environ import envs
diff -- python/sglang/srt/models/qwen3_moe.py
@@ -57,12 +57,12 @@
-from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode
+    apply_qk_norm,
@@ -498,31 +498,6 @@ def __init__(
-    def _apply_qk_norm(
-        self, q: torch.Tensor, k: torch.Tensor
-    ) -> Tuple[torch.Tensor, torch.Tensor]:
diff -- python/sglang/srt/models/qwen3.py
@@ -21,14 +21,14 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/utils.py` modified +80/-5; `python/sglang/srt/models/qwen3_moe.py` modified +9/-27; `python/sglang/srt/models/qwen3.py` modified +9/-24; `python/sglang/srt/models/bailing_moe.py` modified +9/-23; `python/sglang/srt/models/glm4_moe.py` modified +9/-23; `python/sglang/srt/models/llada2.py` modified +9/-23
- 验证与风险: diff 自带测试面 `python/sglang/jit_kernel/tests/test_qknorm.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #13715 - Fix EPLB + FP4 Quantization Compatibility Issue

- 链接: https://github.com/sgl-project/sglang/pull/13715
- 状态/时间: merged / 2026-01-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 8 个文件，+49/-3，可读 patch 157 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix EPLB + FP4 Quantization Compatibility Issue」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/qwen2_moe.py`；技术摘要: 覆盖「Fix EPLB + FP4 Quantization Compatibility Issue」；主要实现面是 `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/models/qwen2_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/moe/utils.py` modified +12/-0 (12 lines); hunks: -249,6 +249,18 @@ def get_tbo_token_distribution_threshold() -> float:; symbols: get_tbo_token_distribution_threshold, filter_moe_weight_param_global_expert, should_use_flashinfer_cutlass_moe_fp4_allgather，涉及 `get_tbo_token_distribution_threshold, filter_moe_weight_param_global_expert, should_use_flashinfer_cutlass_moe_fp4_allgather`；`python/sglang/srt/models/deepseek_v2.py` modified +7/-1 (8 lines); hunks: -103,7 +103,10; -587,6 +590,9 @@ def get_moe_weights(self):; symbols: get_moe_weights, forward，涉及 `get_moe_weights, forward`；`python/sglang/srt/models/qwen2_moe.py` modified +7/-1 (8 lines); hunks: -58,7 +58,10; -223,6 +226,9 @@ def get_moe_weights(self):; symbols: get_moe_weights, _forward_shared_experts，涉及 `get_moe_weights, _forward_shared_experts`；`python/sglang/srt/models/qwen3_moe.py` modified +7/-1 (8 lines); hunks: -51,7 +51,10; -281,6 +284,9 @@ def get_moe_weights(self):; symbols: get_moe_weights, forward_normal，涉及 `get_moe_weights, forward_normal`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/moe/utils.py` modified +12/-0 (12 lines); hunks: -249,6 +249,18 @@ def get_tbo_token_distribution_threshold() -> float:; symbols: get_tbo_token_distribution_threshold, filter_moe_weight_param_global_expert, should_use_flashinfer_cutlass_moe_fp4_allgather
  - `python/sglang/srt/models/deepseek_v2.py` modified +7/-1 (8 lines); hunks: -103,7 +103,10; -587,6 +590,9 @@ def get_moe_weights(self):; symbols: get_moe_weights, forward
  - `python/sglang/srt/models/qwen2_moe.py` modified +7/-1 (8 lines); hunks: -58,7 +58,10; -223,6 +226,9 @@ def get_moe_weights(self):; symbols: get_moe_weights, _forward_shared_experts
  - `python/sglang/srt/models/qwen3_moe.py` modified +7/-1 (8 lines); hunks: -51,7 +51,10; -281,6 +284,9 @@ def get_moe_weights(self):; symbols: get_moe_weights, forward_normal
  - `python/sglang/srt/models/bailing_moe.py` modified +4/-0 (4 lines); hunks: -63,6 +63,7; -324,6 +325,9 @@ def get_moe_weights(self):; symbols: get_moe_weights, _forward_shared_experts
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/moe/utils.py
@@ -249,6 +249,18 @@ def get_tbo_token_distribution_threshold() -> float:
+def filter_moe_weight_param_global_expert(name, x, num_local_experts):
+    """
+    Filter out for MoE expert parameters that requires global expert.
+    """
+    return (
+        not getattr(x, "_sglang_require_global_experts", False)
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -103,7 +103,10 @@
-from sglang.srt.layers.moe.utils import RoutingMethodType
+from sglang.srt.layers.moe.utils import (
+    RoutingMethodType,
+    filter_moe_weight_param_global_expert,
+)
@@ -587,6 +590,9 @@ def get_moe_weights(self):
diff -- python/sglang/srt/models/qwen2_moe.py
@@ -58,7 +58,10 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/moe/utils.py` modified +12/-0; `python/sglang/srt/models/deepseek_v2.py` modified +7/-1; `python/sglang/srt/models/qwen2_moe.py` modified +7/-1; `python/sglang/srt/models/qwen3_moe.py` modified +7/-1; `python/sglang/srt/models/bailing_moe.py` modified +4/-0; `python/sglang/srt/models/glm4_moe.py` modified +4/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/deepseek_v2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17570 - Use attn tp group in embedding for more models

- 链接: https://github.com/sgl-project/sglang/pull/17570
- 状态/时间: merged / 2026-01-24
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 19 个文件，+19/-19，可读 patch 171 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Use attn tp group in embedding for more models」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/models/falcon_h1.py`；技术摘要: 覆盖「Use attn tp group in embedding for more models」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/models/falcon_h1.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +1/-1 (2 lines); hunks: -717,7 +717,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/bailing_moe_nextn.py` modified +1/-1 (2 lines); hunks: -62,7 +62,7 @@ def __init__(; symbols: __init__，涉及 `__init__`；`python/sglang/srt/models/falcon_h1.py` modified +1/-1 (2 lines); hunks: -394,7 +394,7 @@ def __init__(; symbols: __init__, get_layer，涉及 `__init__, get_layer`；`python/sglang/srt/models/glm4.py` modified +1/-1 (2 lines); hunks: -307,7 +307,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +1/-1 (2 lines); hunks: -717,7 +717,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/bailing_moe_nextn.py` modified +1/-1 (2 lines); hunks: -62,7 +62,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/falcon_h1.py` modified +1/-1 (2 lines); hunks: -394,7 +394,7 @@ def __init__(; symbols: __init__, get_layer
  - `python/sglang/srt/models/glm4.py` modified +1/-1 (2 lines); hunks: -307,7 +307,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/models/glm4_moe.py` modified +1/-1 (2 lines); hunks: -895,7 +895,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -717,7 +717,7 @@ def __init__(
-                enable_tp=not is_dp_attention_enabled(),
+                use_attn_tp_group=is_dp_attention_enabled(),
diff -- python/sglang/srt/models/bailing_moe_nextn.py
@@ -62,7 +62,7 @@ def __init__(
-            enable_tp=not is_dp_attention_enabled(),
+            use_attn_tp_group=is_dp_attention_enabled(),
diff -- python/sglang/srt/models/falcon_h1.py
@@ -394,7 +394,7 @@ def __init__(
-            enable_tp=not is_dp_attention_enabled(),
+            use_attn_tp_group=is_dp_attention_enabled(),
diff -- python/sglang/srt/models/glm4.py
@@ -307,7 +307,7 @@ def __init__(
-                enable_tp=not is_dp_attention_enabled(),
+                use_attn_tp_group=is_dp_attention_enabled(),
diff -- python/sglang/srt/models/glm4_moe.py
@@ -895,7 +895,7 @@ def __init__(
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +1/-1; `python/sglang/srt/models/bailing_moe_nextn.py` modified +1/-1; `python/sglang/srt/models/falcon_h1.py` modified +1/-1; `python/sglang/srt/models/glm4.py` modified +1/-1; `python/sglang/srt/models/glm4_moe.py` modified +1/-1; `python/sglang/srt/models/glm4_moe_lite.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/models/falcon_h1.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #17808 - Fix the scenario where eh_proj is quantized in the bailing moe nextn weights

- 链接: https://github.com/sgl-project/sglang/pull/17808
- 状态/时间: merged / 2026-01-30
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+9/-2，可读 patch 32 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix the scenario where eh_proj is quantized in the bailing moe nextn weights」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/bailing_moe_nextn.py`；技术摘要: 覆盖「Fix the scenario where eh_proj is quantized in the bailing moe nextn weights」；主要实现面是 `python/sglang/srt/models/bailing_moe_nextn.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe_nextn.py` modified +9/-2 (11 lines); hunks: -28,6 +28,7; -69,7 +70,13 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_nextn.py` modified +9/-2 (11 lines); hunks: -28,6 +28,7; -69,7 +70,13 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_nextn.py
@@ -28,6 +28,7 @@
+from sglang.srt.layers.linear import ReplicatedLinear
@@ -69,7 +70,13 @@ def __init__(
-        self.eh_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
+        self.eh_proj = ReplicatedLinear(
+            2 * config.hidden_size,
+            config.hidden_size,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe_nextn.py` modified +9/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_nextn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #15119 - feat: Add Ling Flash v2.0 support for Eagle3

- 链接: https://github.com/sgl-project/sglang/pull/15119
- 状态/时间: merged / 2026-02-01
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+30/-1，可读 patch 76 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「feat: Add Ling Flash v2.0 support for Eagle3」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「feat: Add Ling Flash v2.0 support for Eagle3」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +30/-1 (31 lines); hunks: -738,6 +738,8 @@ def __init__(; -760,6 +762,10 @@ def forward(; symbols: __init__, forward, BailingMoEForCausalLM，涉及 `__init__, forward, BailingMoEForCausalLM`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +30/-1 (31 lines); hunks: -738,6 +738,8 @@ def __init__(; -760,6 +762,10 @@ def forward(; symbols: __init__, forward, BailingMoEForCausalLM
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -738,6 +738,8 @@ def __init__(
+        self.layers_to_capture = []
@@ -760,6 +762,10 @@ def forward(
+                if i in self.layers_to_capture:
+                    aux_hidden_states.append(
+                        hidden_states if residual is None else hidden_states + residual
+                    )
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +30/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18598 - Support LingV2_5 model

- 链接: https://github.com/sgl-project/sglang/pull/18598
- 状态/时间: merged / 2026-02-13
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 16 个文件，+4042/-23，可读 patch 4377 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Support LingV2_5 model」；模型线: Ring 2.5；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/bailing_moe_linear.py`, `python/sglang/srt/layers/attention/linear/seg_la.py`, `python/sglang/srt/layers/attention/linear/lightning_attn.py`；技术摘要: 覆盖「Support LingV2_5 model」；主要实现面是 `python/sglang/srt/models/bailing_moe_linear.py`, `python/sglang/srt/layers/attention/linear/seg_la.py`, `python/sglang/srt/layers/attention/linear/lightning_attn.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe_linear.py` added +1571/-0 (1571 lines); hunks: -0,0 +1,1571; symbols: DsV3MLA, __init__, is_linear_layer, is_pp_missing_parameter，涉及 `DsV3MLA, __init__, is_linear_layer`；`python/sglang/srt/layers/attention/linear/seg_la.py` added +909/-0 (909 lines); hunks: -0,0 +1,909; symbols: SegLaMeta, seg_la_kernel, seg_la_p_kernel, seg_la_s_kernel，涉及 `SegLaMeta, seg_la_kernel, seg_la_p_kernel`；`python/sglang/srt/layers/attention/linear/lightning_attn.py` added +767/-0 (767 lines); hunks: -0,0 +1,767; symbols: _fwd_diag_kernel, _fwd_kv_parallel, _fwd_kv_reduce, _fwd_none_diag_kernel，涉及 `_fwd_diag_kernel, _fwd_kv_parallel, _fwd_kv_reduce`；`python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +369/-0 (369 lines); hunks: -1,3 +1,5; -14,6 +16,12; symbols: forward_extend, LightningAttentionBackend, __init__, init_forward_metadata，涉及 `forward_extend, LightningAttentionBackend, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` added +1571/-0 (1571 lines); hunks: -0,0 +1,1571; symbols: DsV3MLA, __init__, is_linear_layer, is_pp_missing_parameter
  - `python/sglang/srt/layers/attention/linear/seg_la.py` added +909/-0 (909 lines); hunks: -0,0 +1,909; symbols: SegLaMeta, seg_la_kernel, seg_la_p_kernel, seg_la_s_kernel
  - `python/sglang/srt/layers/attention/linear/lightning_attn.py` added +767/-0 (767 lines); hunks: -0,0 +1,767; symbols: _fwd_diag_kernel, _fwd_kv_parallel, _fwd_kv_reduce, _fwd_none_diag_kernel
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +369/-0 (369 lines); hunks: -1,3 +1,5; -14,6 +16,12; symbols: forward_extend, LightningAttentionBackend, __init__, init_forward_metadata
  - `python/sglang/srt/configs/bailing_hybrid.py` added +188/-0 (188 lines); hunks: -0,0 +1,188; symbols: HybridLayerType, BailingHybridConfig, __init__, layers_block_type
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -0,0 +1,1571 @@
+# coding=utf-8
+# Copyright 2023 Antgroup and The HuggingFace Inc. team. All rights reserved.
+import copy
+import logging
+from typing import Callable, Iterable, Optional, Set, Tuple, Union
+import torch
diff -- python/sglang/srt/layers/attention/linear/seg_la.py
@@ -0,0 +1,909 @@
+# -*- coding: utf-8 -*-
+"""
+Copyright (c) Ant Financial Service Group and its affiliates.
+"""
+# Copied from https://code.alipay.com/pia/PainlessInferenceAcceleration/blob/v0.0.6/flood/flood/ops/seg_la.py
+from dataclasses import dataclass
diff -- python/sglang/srt/layers/attention/linear/lightning_attn.py
@@ -0,0 +1,767 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` added +1571/-0; `python/sglang/srt/layers/attention/linear/seg_la.py` added +909/-0; `python/sglang/srt/layers/attention/linear/lightning_attn.py` added +767/-0; `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +369/-0; `python/sglang/srt/configs/bailing_hybrid.py` added +188/-0; `python/sglang/srt/models/bailing_moe_nextn.py` modified +90/-15
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/__init__.py`, `python/sglang/srt/configs/bailing_hybrid.py`, `python/sglang/srt/configs/model_config.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18793 - Cleanup debug log for Ring model

- 链接: https://github.com/sgl-project/sglang/pull/18793
- 状态/时间: merged / 2026-02-13
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+9/-11，可读 patch 69 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Cleanup debug log for Ring model」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/bailing_moe_linear.py`, `python/sglang/srt/configs/mamba_utils.py`；技术摘要: 覆盖「Cleanup debug log for Ring model」；主要实现面是 `python/sglang/srt/models/bailing_moe_linear.py`, `python/sglang/srt/configs/mamba_utils.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe_linear.py` modified +8/-10 (18 lines); hunks: -77,6 +77,7; -423,7 +424,7 @@ def __init__(; symbols: __init__, layer_fn, post_load_weights，涉及 `__init__, layer_fn, post_load_weights`；`python/sglang/srt/configs/mamba_utils.py` modified +1/-1 (2 lines); hunks: -102,7 +102,7 @@ def mamba2_state_dtype(config=None) -> Mamba2StateDType:; symbols: mamba2_state_dtype，涉及 `mamba2_state_dtype`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +8/-10 (18 lines); hunks: -77,6 +77,7; -423,7 +424,7 @@ def __init__(; symbols: __init__, layer_fn, post_load_weights
  - `python/sglang/srt/configs/mamba_utils.py` modified +1/-1 (2 lines); hunks: -102,7 +102,7 @@ def mamba2_state_dtype(config=None) -> Mamba2StateDType:; symbols: mamba2_state_dtype
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -77,6 +77,7 @@
+from sglang.srt.utils.common import rank0_log
@@ -423,7 +424,7 @@ def __init__(
-        logger.info(f"linear_backend in bailing_moe_linear: {self.linear_backend}")
+        logger.debug(f"linear_backend in bailing_moe_linear: {self.linear_backend}")
@@ -740,7 +741,7 @@ def __init__(
-                logger.info(f"==={layer_id=} use gqa")
diff -- python/sglang/srt/configs/mamba_utils.py
@@ -102,7 +102,7 @@ def mamba2_state_dtype(config=None) -> Mamba2StateDType:
-    logger.info(f"Mamba2 state dtype: conv_dtype={conv_dtype}, ssm_dtype={ssm_dtype}")
+    logger.debug(f"Mamba2 state dtype: conv_dtype={conv_dtype}, ssm_dtype={ssm_dtype}")
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +8/-10; `python/sglang/srt/configs/mamba_utils.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/configs/mamba_utils.py`, `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #18829 - Add ci test for ring model

- 链接: https://github.com/sgl-project/sglang/pull/18829
- 状态/时间: merged / 2026-02-14
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+66/-1，可读 patch 103 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add ci test for ring model」；模型线: Ring 2.5；类别: 文档/测试/CI；主要 diff: `test/registered/8-gpu-models/test_ring_2_5_1t.py`, `python/sglang/test/accuracy_test_runner.py`；技术摘要: 覆盖「Add ci test for ring model」；主要实现面是 `test/registered/8-gpu-models/test_ring_2_5_1t.py`, `python/sglang/test/accuracy_test_runner.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_ring_2_5_1t.py` added +53/-0 (53 lines); hunks: -0,0 +1,53; symbols: TestRing2_5_1T, test_ring_2_5_1t，涉及 `TestRing2_5_1T, test_ring_2_5_1t`；`python/sglang/test/accuracy_test_runner.py` modified +13/-1 (14 lines); hunks: -26,6 +26,7 @@ class AccuracyTestParams:; -81,6 +82,7 @@ def _run_simple_eval(; symbols: AccuracyTestParams, _run_simple_eval, run_accuracy_test，涉及 `AccuracyTestParams, _run_simple_eval, run_accuracy_test`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_ring_2_5_1t.py` added +53/-0 (53 lines); hunks: -0,0 +1,53; symbols: TestRing2_5_1T, test_ring_2_5_1t
  - `python/sglang/test/accuracy_test_runner.py` modified +13/-1 (14 lines); hunks: -26,6 +26,7 @@ class AccuracyTestParams:; -81,6 +82,7 @@ def _run_simple_eval(; symbols: AccuracyTestParams, _run_simple_eval, run_accuracy_test
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_ring_2_5_1t.py
@@ -0,0 +1,53 @@
+import unittest
+from sglang.test.accuracy_test_runner import AccuracyTestParams
+from sglang.test.ci.ci_register import register_cuda_ci
+from sglang.test.run_combined_tests import run_combined_tests
+from sglang.test.test_utils import ModelLaunchSettings
+# register_cuda_ci(est_time=1000, suite="nightly-8-gpu-common", nightly=True)
diff -- python/sglang/test/accuracy_test_runner.py
@@ -26,6 +26,7 @@ class AccuracyTestParams:
+    top_p: Optional[float] = None
@@ -81,6 +82,7 @@ def _run_simple_eval(
+    top_p: Optional[float] = None,
@@ -117,6 +119,9 @@ def _run_simple_eval(
+        if top_p is not None:
+            args.top_p = top_p
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_ring_2_5_1t.py` added +53/-0; `python/sglang/test/accuracy_test_runner.py` modified +13/-1
- 验证与风险: diff 自带测试面 `python/sglang/test/accuracy_test_runner.py`, `test/registered/8-gpu-models/test_ring_2_5_1t.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #18860 - update pre-commit config

- 链接: https://github.com/sgl-project/sglang/pull/18860
- 状态/时间: merged / 2026-02-15
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 135 个文件，+239/-198，可读 patch 1632 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「update pre-commit config」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/pixtral.py`, `python/sglang/srt/layers/quantization/modelslim/modelslim_moe.py`；技术摘要: 覆盖「update pre-commit config」；主要实现面是 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/pixtral.py`, `python/sglang/srt/layers/quantization/modelslim/modelslim_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +6/-6 (12 lines); hunks: -670,9 +670,9 @@ def forward_decode(; -744,9 +744,9 @@ def forward_extend(; symbols: forward_decode, forward_extend，涉及 `forward_decode, forward_extend`；`python/sglang/srt/models/pixtral.py` modified +6/-2 (8 lines); hunks: -23,11 +23,15；`python/sglang/srt/layers/quantization/modelslim/modelslim_moe.py` modified +2/-4 (6 lines); hunks: -63,11 +63,9 @@ def get_moe_method(; symbols: get_moe_method，涉及 `get_moe_method`；`test/registered/layers/test_fla_layernorm_guard.py` modified +4/-1 (5 lines); hunks: -10,7 +10,10。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +6/-6 (12 lines); hunks: -670,9 +670,9 @@ def forward_decode(; -744,9 +744,9 @@ def forward_extend(; symbols: forward_decode, forward_extend
  - `python/sglang/srt/models/pixtral.py` modified +6/-2 (8 lines); hunks: -23,11 +23,15
  - `python/sglang/srt/layers/quantization/modelslim/modelslim_moe.py` modified +2/-4 (6 lines); hunks: -63,11 +63,9 @@ def get_moe_method(; symbols: get_moe_method
  - `test/registered/layers/test_fla_layernorm_guard.py` modified +4/-1 (5 lines); hunks: -10,7 +10,10
  - `python/sglang/srt/layers/attention/dual_chunk_flashattention_backend.py` modified +2/-2 (4 lines); hunks: -1,6 +1,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -670,9 +670,9 @@ def forward_decode(
-        (q_proj_states, k_proj_states, v_proj_states) = mixed_qkv
-        (q_conv_weights, k_conv_weights, v_conv_weights) = layer.conv_weights
-        (q_conv_bias, k_conv_bias, v_conv_bias) = layer.bias
+        q_proj_states, k_proj_states, v_proj_states = mixed_qkv
+        q_conv_weights, k_conv_weights, v_conv_weights = layer.conv_weights
+        q_conv_bias, k_conv_bias, v_conv_bias = layer.bias
diff -- python/sglang/srt/models/pixtral.py
@@ -23,11 +23,15 @@
-from transformers.models.pixtral.modeling_pixtral import PixtralRotaryEmbedding
+from transformers.models.pixtral.modeling_pixtral import (
+    PixtralRotaryEmbedding,
+)
-from transformers.models.pixtral.modeling_pixtral import position_ids_in_meshgrid
+from transformers.models.pixtral.modeling_pixtral import (
diff -- python/sglang/srt/layers/quantization/modelslim/modelslim_moe.py
@@ -63,11 +63,9 @@ def get_moe_method(
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +6/-6; `python/sglang/srt/models/pixtral.py` modified +6/-2; `python/sglang/srt/layers/quantization/modelslim/modelslim_moe.py` modified +2/-4; `python/sglang/srt/layers/attention/dual_chunk_flashattention_backend.py` modified +2/-2; `python/sglang/srt/models/qwen3_next.py` modified +2/-2; `python/sglang/srt/multimodal/processors/ernie45_vl.py` modified +3/-1
  - tests: `test/registered/layers/test_fla_layernorm_guard.py` modified +4/-1
- 验证与风险: diff 自带测试面 `sgl-kernel/tests/test_per_token_group_quant_8bit.py`, `test/manual/test_vlm_accuracy.py`, `test/registered/attention/test_triton_sliding_window.py`, `test/registered/layers/test_fla_layernorm_guard.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #19201 - Add server CUDA graph warmup CI step for cold H200 nodes

- 链接: https://github.com/sgl-project/sglang/pull/19201
- 状态/时间: merged / 2026-02-25
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+739/-7，可读 patch 771 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add server CUDA graph warmup CI step for cold H200 nodes」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `scripts/ci/cuda/warmup_deep_gemm.py`, `scripts/ci/cuda/warmup_server.py`, `.github/workflows/pr-test.yml`；技术摘要: 覆盖「Add server CUDA graph warmup CI step for cold H200 nodes」；主要实现面是 `scripts/ci/cuda/warmup_deep_gemm.py`, `scripts/ci/cuda/warmup_server.py`, `.github/workflows/pr-test.yml`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `scripts/ci/cuda/warmup_deep_gemm.py` added +399/-0 (399 lines); hunks: -0,0 +1,399; symbols: get_config_json, is_deepseek_v2v3, compute_deepseek_v2v3_shapes, get_architecture_key，涉及 `get_config_json, is_deepseek_v2v3, compute_deepseek_v2v3_shapes`；`scripts/ci/cuda/warmup_server.py` added +313/-0 (313 lines); hunks: -0,0 +1,313; symbols: get_version_key, get_marker_path, check_marker, write_marker，涉及 `get_version_key, get_marker_path, check_marker`；`.github/workflows/pr-test.yml` modified +27/-6 (33 lines); hunks: -1326,14 +1326,22 @@ jobs:; -1472,6 +1480,19 @@ jobs:；`test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +0/-1 (1 lines); hunks: -20,7 +20,6 @@ class TestRing2_5_1T(unittest.TestCase):; symbols: TestRing2_5_1T, test_ring_2_5_1t，涉及 `TestRing2_5_1T, test_ring_2_5_1t`。
- 代码 diff 细节:
  - `scripts/ci/cuda/warmup_deep_gemm.py` added +399/-0 (399 lines); hunks: -0,0 +1,399; symbols: get_config_json, is_deepseek_v2v3, compute_deepseek_v2v3_shapes, get_architecture_key
  - `scripts/ci/cuda/warmup_server.py` added +313/-0 (313 lines); hunks: -0,0 +1,313; symbols: get_version_key, get_marker_path, check_marker, write_marker
  - `.github/workflows/pr-test.yml` modified +27/-6 (33 lines); hunks: -1326,14 +1326,22 @@ jobs:; -1472,6 +1480,19 @@ jobs:
  - `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +0/-1 (1 lines); hunks: -20,7 +20,6 @@ class TestRing2_5_1T(unittest.TestCase):; symbols: TestRing2_5_1T, test_ring_2_5_1t
- 关键代码摘录:

```diff
diff -- scripts/ci/cuda/warmup_deep_gemm.py
@@ -0,0 +1,399 @@
+"""
+Lightweight DeepGEMM JIT compilation warmup without loading model weights.
+Reads model config.json from HF cache to derive kernel shapes, then compiles
+DeepGEMM kernels directly. This avoids the expensive model weight loading step
+that the full `sglang.compile_deep_gemm` requires.
+Supports DeepSeek V2/V3 family models. Falls back to `sglang.compile_deep_gemm`
diff -- scripts/ci/cuda/warmup_server.py
@@ -0,0 +1,313 @@
+"""
+Full server warmup to pre-warm Triton autotuning and CUDA graph capture.
+On cold H200 nodes (new nodes or after container recreation), CUDA graph capture
+triggers Triton autotuning which takes ~330s per server launch. This script
+launches actual servers with CUDA graphs enabled to cache the autotuned kernels,
+so subsequent test launches are fast (~30-60s).
diff -- .github/workflows/pr-test.yml
@@ -1326,14 +1326,22 @@ jobs:
```

- 已读文件:
  - other: `scripts/ci/cuda/warmup_deep_gemm.py` added +399/-0; `scripts/ci/cuda/warmup_server.py` added +313/-0
  - ci: `.github/workflows/pr-test.yml` modified +27/-6
  - tests: `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +0/-1
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_ring_2_5_1t.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #17784 - Upgrade transformers==5.3.0

- 链接: https://github.com/sgl-project/sglang/pull/17784
- 状态/时间: merged / 2026-03-18
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 95 个文件，+1136/-343，可读 patch 2752 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Upgrade transformers==5.3.0」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/gemma3_causal.py`, `python/sglang/srt/layers/rotary_embedding/factory.py`, `python/sglang/srt/configs/model_config.py`；技术摘要: 覆盖「Upgrade transformers==5.3.0」；主要实现面是 `python/sglang/srt/models/gemma3_causal.py`, `python/sglang/srt/layers/rotary_embedding/factory.py`, `python/sglang/srt/configs/model_config.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/gemma3_causal.py` modified +87/-14 (101 lines); hunks: -166,18 +166,36 @@ def __init__(; -325,9 +343,10 @@ class Gemma3RotaryEmbedding(nn.Module):; symbols: __init__, Gemma3RotaryEmbedding, _dynamic_frequency_update，涉及 `__init__, Gemma3RotaryEmbedding, _dynamic_frequency_update`；`python/sglang/srt/layers/rotary_embedding/factory.py` modified +63/-13 (76 lines); hunks: -2,6 +2,7; -26,6 +27,29; symbols: _get_rope_param, get_rope，涉及 `_get_rope_param, get_rope`；`python/sglang/srt/configs/model_config.py` modified +38/-18 (56 lines); hunks: -51,10 +51,20 @@ class ModelImpl(str, Enum):; -63,7 +73,7 @@ def is_deepseek_nsa(config: PretrainedConfig) -> bool:; symbols: ModelImpl, is_deepseek_nsa, _derive_model_shapes，涉及 `ModelImpl, is_deepseek_nsa, _derive_model_shapes`；`python/sglang/srt/models/qwen3_moe.py` modified +14/-7 (21 lines); hunks: -115,12 +115,19 @@ def compute_yarn_parameters(; -130,7 +137,7 @@ def compute_yarn_parameters(; symbols: compute_yarn_parameters, forward_prepare_native, apply_qk_norm_rope, __init__，涉及 `compute_yarn_parameters, forward_prepare_native, apply_qk_norm_rope`。
- 代码 diff 细节:
  - `python/sglang/srt/models/gemma3_causal.py` modified +87/-14 (101 lines); hunks: -166,18 +166,36 @@ def __init__(; -325,9 +343,10 @@ class Gemma3RotaryEmbedding(nn.Module):; symbols: __init__, Gemma3RotaryEmbedding, _dynamic_frequency_update
  - `python/sglang/srt/layers/rotary_embedding/factory.py` modified +63/-13 (76 lines); hunks: -2,6 +2,7; -26,6 +27,29; symbols: _get_rope_param, get_rope
  - `python/sglang/srt/configs/model_config.py` modified +38/-18 (56 lines); hunks: -51,10 +51,20 @@ class ModelImpl(str, Enum):; -63,7 +73,7 @@ def is_deepseek_nsa(config: PretrainedConfig) -> bool:; symbols: ModelImpl, is_deepseek_nsa, _derive_model_shapes
  - `python/sglang/srt/models/qwen3_moe.py` modified +14/-7 (21 lines); hunks: -115,12 +115,19 @@ def compute_yarn_parameters(; -130,7 +137,7 @@ def compute_yarn_parameters(; symbols: compute_yarn_parameters, forward_prepare_native, apply_qk_norm_rope, __init__
  - `python/sglang/srt/models/midashenglm.py` modified +6/-14 (20 lines); hunks: -476,20 +476,12 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/gemma3_causal.py
@@ -166,18 +166,36 @@ def __init__(
+        # In transformers v5, rope_parameters is nested per layer type:
+        #   {"sliding_attention": {"rope_theta": 10000}, "full_attention": {"rope_theta": 1000000}}
+        # In v4 it was flat: {"rope_type": "default", "rope_theta": ...}
+        rope_params = config.rope_parameters
+        is_nested = isinstance(rope_params, dict) and "full_attention" in rope_params
-            self.rope_theta = config.rope_local_base_freq
diff -- python/sglang/srt/layers/rotary_embedding/factory.py
@@ -2,6 +2,7 @@
+import logging
@@ -26,6 +27,29 @@
+logger = logging.getLogger(__name__)
+def _get_rope_param(rope_scaling, key, default, scaling_type):
+    """Get a parameter from rope_scaling dict, warn if missing.
+    In transformers v5, config.rope_scaling is an alias for rope_parameters
diff -- python/sglang/srt/configs/model_config.py
@@ -51,10 +51,20 @@ class ModelImpl(str, Enum):
```

- 已读文件:
  - runtime: `python/sglang/srt/models/gemma3_causal.py` modified +87/-14; `python/sglang/srt/layers/rotary_embedding/factory.py` modified +63/-13; `python/sglang/srt/configs/model_config.py` modified +38/-18; `python/sglang/srt/models/qwen3_moe.py` modified +14/-7; `python/sglang/srt/models/midashenglm.py` modified +6/-14; `python/sglang/srt/models/glm4.py` modified +3/-14
- 验证与风险: diff 自带测试面 `python/sglang/test/runners.py`, `test/registered/core/test_score_api.py`, `test/registered/quant/test_awq.py`, `test/registered/rl/test_multi_instance_release_memory_occupation.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #9744 - [CPU] Add FP8 Bmm support

- 链接: https://github.com/sgl-project/sglang/pull/9744
- 状态/时间: merged / 2026-03-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 14 个文件，+585/-84，可读 patch 1014 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CPU] Add FP8 Bmm support」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py`, `python/sglang/srt/models/longcat_flash.py`, `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`；技术摘要: 覆盖「[CPU] Add FP8 Bmm support」；主要实现面是 `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py`, `python/sglang/srt/models/longcat_flash.py`, `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +44/-28 (72 lines); hunks: -16,6 +16,7; -268,18 +269,24 @@ def forward_absorb_prepare(; symbols: forward_absorb_prepare, forward_absorb_core，涉及 `forward_absorb_prepare, forward_absorb_core`；`python/sglang/srt/models/longcat_flash.py` modified +0/-12 (12 lines); hunks: -760,18 +760,6 @@ def post_load_weights(self, weight_names=None):; symbols: post_load_weights，涉及 `post_load_weights`；`python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py` modified +0/-10 (10 lines); hunks: -46,8 +46,6; -583,14 +581,6 @@ def post_load_weights(; symbols: post_load_weights，涉及 `post_load_weights`；`python/sglang/srt/models/bailing_moe_linear.py` modified +0/-8 (8 lines); hunks: -1208,14 +1208,6 @@ def post_load_weights(self, is_nextn=False, weight_names=...; symbols: post_load_weights，涉及 `post_load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +44/-28 (72 lines); hunks: -16,6 +16,7; -268,18 +269,24 @@ def forward_absorb_prepare(; symbols: forward_absorb_prepare, forward_absorb_core
  - `python/sglang/srt/models/longcat_flash.py` modified +0/-12 (12 lines); hunks: -760,18 +760,6 @@ def post_load_weights(self, weight_names=None):; symbols: post_load_weights
  - `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py` modified +0/-10 (10 lines); hunks: -46,8 +46,6; -583,14 +581,6 @@ def post_load_weights(; symbols: post_load_weights
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-8 (8 lines); hunks: -1208,14 +1208,6 @@ def post_load_weights(self, is_nextn=False, weight_names=...; symbols: post_load_weights
  - `python/sglang/srt/models/longcat_flash_nextn.py` modified +0/-4 (4 lines); hunks: -426,10 +426,6 @@ def post_load_weights(self):; symbols: post_load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py
@@ -16,6 +16,7 @@
+    _is_cpu,
@@ -268,18 +269,24 @@ def forward_absorb_prepare(
-            # fix bmm_fp8 error under cublas12.9 caused by bumpallocator, detail in pr#11612
-            q_nope_val, q_nope_scale = per_tensor_quant_mla_fp8(
-                q_nope.transpose(0, 1),
-                (
diff -- python/sglang/srt/models/longcat_flash.py
@@ -760,18 +760,6 @@ def post_load_weights(self, weight_names=None):
-                    # TODO: remove this after adding FP8 support in bmm cpu kernel
-                    if (
-                        _is_cpu
-                        and _is_cpu_amx_available
-                        and w.dtype == torch.float8_e4m3fn
-                    ):
diff -- python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py
@@ -46,8 +46,6 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla.py` modified +44/-28; `python/sglang/srt/models/longcat_flash.py` modified +0/-12; `python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py` modified +0/-10; `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-8; `python/sglang/srt/models/longcat_flash_nextn.py` modified +0/-4; `python/sglang/srt/models/deepseek_common/attention_forward_methods/forward_mla_fused_rope_cpu.py` modified +2/-1
  - other: `sgl-kernel/csrc/cpu/gemm_fp8.cpp` modified +310/-1; `sgl-kernel/csrc/cpu/bmm.cpp` modified +93/-11
- 验证与风险: diff 自带测试面 `test/srt/cpu/test_bmm.py`, `test/srt/cpu/test_qkv_proj_with_rope.py`, `test/srt/run_suite.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #20316 - fix fused_set_kv_buffer for rope with Ling-v2

- 链接: https://github.com/sgl-project/sglang/pull/20316
- 状态/时间: merged / 2026-03-23
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+6/-2，可读 patch 29 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「fix fused_set_kv_buffer for rope with Ling-v2」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/models/bailing_moe.py`；技术摘要: 覆盖「fix fused_set_kv_buffer for rope with Ling-v2」；主要实现面是 `python/sglang/srt/models/bailing_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe.py` modified +6/-2 (8 lines); hunks: -532,6 +532,10 @@ def forward(; -542,7 +546,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe.py` modified +6/-2 (8 lines); hunks: -532,6 +532,10 @@ def forward(; -542,7 +546,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe.py
@@ -532,6 +532,10 @@ def forward(
+        can_fuse_set_kv = (
+            self.head_dim == self.rotary_emb.rotary_dim
+            and enable_fused_set_kv_buffer(forward_batch)
+        )
@@ -542,7 +546,7 @@ def forward(
-                if enable_fused_set_kv_buffer(forward_batch)
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe.py` modified +6/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21751 - [CI] Fix ring test timeout

- 链接: https://github.com/sgl-project/sglang/pull/21751
- 状态/时间: merged / 2026-03-31
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+2/-0，可读 patch 9 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Fix ring test timeout」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `test/registered/8-gpu-models/test_ring_2_5_1t.py`；技术摘要: 覆盖「[CI] Fix ring test timeout」；主要实现面是 `test/registered/8-gpu-models/test_ring_2_5_1t.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +2/-0 (2 lines); hunks: -23,6 +23,8 @@ def test_ring_2_5_1t(self):; symbols: test_ring_2_5_1t，涉及 `test_ring_2_5_1t`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +2/-0 (2 lines); hunks: -23,6 +23,8 @@ def test_ring_2_5_1t(self):; symbols: test_ring_2_5_1t
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_ring_2_5_1t.py
@@ -23,6 +23,8 @@ def test_ring_2_5_1t(self):
+            "--watchdog-timeout",
+            "1800",
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +2/-0
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_ring_2_5_1t.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22045 - [CI] Adjust CI server launch timeout

- 链接: https://github.com/sgl-project/sglang/pull/22045
- 状态/时间: merged / 2026-04-03
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+5/-2，可读 patch 41 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Adjust CI server launch timeout」；模型线: Ring 2.5；类别: 文档/测试/CI；主要 diff: `python/sglang/test/accuracy_test_runner.py`, `python/sglang/test/test_utils.py`, `test/registered/8-gpu-models/test_ring_2_5_1t.py`；技术摘要: 覆盖「[CI] Adjust CI server launch timeout」；主要实现面是 `python/sglang/test/accuracy_test_runner.py`, `python/sglang/test/test_utils.py`, `test/registered/8-gpu-models/test_ring_2_5_1t.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/test/accuracy_test_runner.py` modified +2/-2 (4 lines); hunks: -98,7 +98,7 @@ def _run_simple_eval(; -275,7 +275,7 @@ def _run_nemo_skills_eval(; symbols: _run_simple_eval, _run_nemo_skills_eval，涉及 `_run_simple_eval, _run_nemo_skills_eval`；`python/sglang/test/test_utils.py` modified +2/-0 (2 lines); hunks: -2181,12 +2181,14 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +1/-0 (1 lines); hunks: -33,6 +33,7 @@ def test_ring_2_5_1t(self):; symbols: test_ring_2_5_1t，涉及 `test_ring_2_5_1t`。
- 代码 diff 细节:
  - `python/sglang/test/accuracy_test_runner.py` modified +2/-2 (4 lines); hunks: -98,7 +98,7 @@ def _run_simple_eval(; -275,7 +275,7 @@ def _run_nemo_skills_eval(; symbols: _run_simple_eval, _run_nemo_skills_eval
  - `python/sglang/test/test_utils.py` modified +2/-0 (2 lines); hunks: -2181,12 +2181,14 @@ def __init__(; symbols: __init__
  - `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +1/-0 (1 lines); hunks: -33,6 +33,7 @@ def test_ring_2_5_1t(self):; symbols: test_ring_2_5_1t
- 关键代码摘录:

```diff
diff -- python/sglang/test/accuracy_test_runner.py
@@ -98,7 +98,7 @@ def _run_simple_eval(
-            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
+            timeout=model.launch_timeout or DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
@@ -275,7 +275,7 @@ def _run_nemo_skills_eval(
-            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
+            timeout=model.launch_timeout or DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
diff -- python/sglang/test/test_utils.py
@@ -2181,12 +2181,14 @@ def __init__(
+        launch_timeout: Optional[float] = None,
+        self.launch_timeout = launch_timeout
diff -- test/registered/8-gpu-models/test_ring_2_5_1t.py
@@ -33,6 +33,7 @@ def test_ring_2_5_1t(self):
+                launch_timeout=1800,
```

- 已读文件:
  - tests: `python/sglang/test/accuracy_test_runner.py` modified +2/-2; `python/sglang/test/test_utils.py` modified +2/-0; `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +1/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/accuracy_test_runner.py`, `python/sglang/test/test_utils.py`, `test/registered/8-gpu-models/test_ring_2_5_1t.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22267 - Move ring test to nightly

- 链接: https://github.com/sgl-project/sglang/pull/22267
- 状态/时间: merged / 2026-04-07
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 1 个文件，+3/-2，可读 patch 19 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Move ring test to nightly」；模型线: Ring 2.5；类别: 文档/测试/CI；主要 diff: `test/registered/8-gpu-models/test_ring_2_5_1t.py`；技术摘要: 覆盖「Move ring test to nightly」；主要实现面是 `test/registered/8-gpu-models/test_ring_2_5_1t.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +3/-2 (5 lines); hunks: -5,8 +5,7; -25,6 +24,8 @@ def test_ring_2_5_1t(self):; symbols: test_ring_2_5_1t，涉及 `test_ring_2_5_1t`。
- 代码 diff 细节:
  - `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +3/-2 (5 lines); hunks: -5,8 +5,7; -25,6 +24,8 @@ def test_ring_2_5_1t(self):; symbols: test_ring_2_5_1t
- 关键代码摘录:

```diff
diff -- test/registered/8-gpu-models/test_ring_2_5_1t.py
@@ -5,8 +5,7 @@
-# register_cuda_ci(est_time=1000, suite="nightly-8-gpu-common", nightly=True)
-register_cuda_ci(est_time=1000, suite="stage-c-test-8-gpu-h200")
+register_cuda_ci(est_time=1800, suite="nightly-8-gpu-common", nightly=True)
@@ -25,6 +24,8 @@ def test_ring_2_5_1t(self):
+            "--soft-watchdog-timeout",
+            "1800",
```

- 已读文件:
  - tests: `test/registered/8-gpu-models/test_ring_2_5_1t.py` modified +3/-2
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_ring_2_5_1t.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22305 - [CI] Update est_time for 64 tests based on actual elapsed times

- 链接: https://github.com/sgl-project/sglang/pull/22305
- 状态/时间: merged / 2026-04-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 61 个文件，+61/-61，可读 patch 546 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[CI] Update est_time for 64 tests based on actual elapsed times」；模型线: Ring 2.5；类别: 文档/测试/CI；主要 diff: `test/registered/models/test_nvidia_nemotron_3_nano.py`, `test/registered/models/test_transformers_backend_eval.py`, `test/registered/models/test_transformers_models.py`；技术摘要: 覆盖「[CI] Update est_time for 64 tests based on actual elapsed times」；主要实现面是 `test/registered/models/test_nvidia_nemotron_3_nano.py`, `test/registered/models/test_transformers_backend_eval.py`, `test/registered/models/test_transformers_models.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `test/registered/models/test_nvidia_nemotron_3_nano.py` modified +1/-1 (2 lines); hunks: -4,7 +4,7；`test/registered/models/test_transformers_backend_eval.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7; symbols: TestTransformersBackendEval，涉及 `TestTransformersBackendEval`；`test/registered/models/test_transformers_models.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7；`test/registered/openai_server/function_call/test_anthropic_tool_use.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7。
- 代码 diff 细节:
  - `test/registered/models/test_nvidia_nemotron_3_nano.py` modified +1/-1 (2 lines); hunks: -4,7 +4,7
  - `test/registered/models/test_transformers_backend_eval.py` modified +1/-1 (2 lines); hunks: -7,7 +7,7; symbols: TestTransformersBackendEval
  - `test/registered/models/test_transformers_models.py` modified +1/-1 (2 lines); hunks: -21,7 +21,7
  - `test/registered/openai_server/function_call/test_anthropic_tool_use.py` modified +1/-1 (2 lines); hunks: -25,7 +25,7
  - `test/registered/4-gpu-models/test_nvidia_nemotron_3_super_nvfp4.py` modified +1/-1 (2 lines); hunks: -11,7 +11,7
- 关键代码摘录:

```diff
diff -- test/registered/models/test_nvidia_nemotron_3_nano.py
@@ -4,7 +4,7 @@
-register_cuda_ci(est_time=660, suite="stage-b-test-2-gpu-large")
+register_cuda_ci(est_time=540, suite="stage-b-test-2-gpu-large")
diff -- test/registered/models/test_transformers_backend_eval.py
@@ -7,7 +7,7 @@
-register_cuda_ci(est_time=180, suite="stage-b-test-1-gpu-small")
+register_cuda_ci(est_time=40, suite="stage-b-test-1-gpu-small")
diff -- test/registered/models/test_transformers_models.py
@@ -21,7 +21,7 @@
-register_cuda_ci(est_time=450, suite="stage-b-test-1-gpu-small")
+register_cuda_ci(est_time=260, suite="stage-b-test-1-gpu-small")
diff -- test/registered/openai_server/function_call/test_anthropic_tool_use.py
@@ -25,7 +25,7 @@
-register_cuda_ci(est_time=120, suite="stage-b-test-1-gpu-large")
+register_cuda_ci(est_time=50, suite="stage-b-test-1-gpu-large")
diff -- test/registered/4-gpu-models/test_nvidia_nemotron_3_super_nvfp4.py
@@ -11,7 +11,7 @@
```

- 已读文件:
  - tests: `test/registered/models/test_nvidia_nemotron_3_nano.py` modified +1/-1; `test/registered/models/test_transformers_backend_eval.py` modified +1/-1; `test/registered/models/test_transformers_models.py` modified +1/-1; `test/registered/openai_server/function_call/test_anthropic_tool_use.py` modified +1/-1; `test/registered/4-gpu-models/test_nvidia_nemotron_3_super_nvfp4.py` modified +1/-1; `test/registered/4-gpu-models/test_qwen35_hicache.py` modified +1/-1
- 验证与风险: diff 自带测试面 `test/registered/4-gpu-models/test_nvidia_nemotron_3_super_nvfp4.py`, `test/registered/4-gpu-models/test_qwen35_hicache.py`, `test/registered/4-gpu-models/test_qwen3_30b.py`, `test/registered/4-gpu-models/test_qwen3_next_models.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23001 - Add new Mintlify documentation site (docs_new/)

- 链接: https://github.com/sgl-project/sglang/pull/23001
- 状态/时间: merged / 2026-04-20
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 330 个文件，+80364/-0，可读 patch 68714 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add new Mintlify documentation site (docs_new/)」；模型线: Ring 2.5；类别: 文档/测试/CI；主要 diff: `docs_new/docs/advanced_features/tool_parser.mdx`, `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx`, `docs_new/docs/advanced_features/separate_reasoning.mdx`；技术摘要: 覆盖「Add new Mintlify documentation site (docs_new/)」；主要实现面是 `docs_new/docs/advanced_features/tool_parser.mdx`, `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx`, `docs_new/docs/advanced_features/separate_reasoning.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs/advanced_features/tool_parser.mdx` added +740/-0 (740 lines); hunks: -0,0 +1,740; symbols: get_messages, get_current_weather, convert_dict_to_tool, in，涉及 `get_messages, get_current_weather, convert_dict_to_tool`；`docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx` added +663/-0 (663 lines); hunks: -0,0 +1,663; symbols: CapitalInfo, get_messages，涉及 `CapitalInfo, get_messages`；`docs_new/docs/advanced_features/separate_reasoning.mdx` added +317/-0 (317 lines); hunks: -0,0 +1,317；`docs_new/docs/hardware-platforms/ascend-npus/Support-Features-on-Ascend-NPU.mdx` added +3327/-0 (3327 lines)。
- 代码 diff 细节:
  - `docs_new/docs/advanced_features/tool_parser.mdx` added +740/-0 (740 lines); hunks: -0,0 +1,740; symbols: get_messages, get_current_weather, convert_dict_to_tool, in
  - `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx` added +663/-0 (663 lines); hunks: -0,0 +1,663; symbols: CapitalInfo, get_messages
  - `docs_new/docs/advanced_features/separate_reasoning.mdx` added +317/-0 (317 lines); hunks: -0,0 +1,317
  - `docs_new/docs/hardware-platforms/ascend-npus/Support-Features-on-Ascend-NPU.mdx` added +3327/-0 (3327 lines)
  - `docs_new/docs/hardware-platforms/ascend-npus/Best-Practice-on-Ascend-NPU.mdx` added +2911/-0 (2911 lines)
- 关键代码摘录:

```diff
diff -- docs_new/docs/advanced_features/tool_parser.mdx
@@ -0,0 +1,740 @@
+---
+title: "Tool Parser"
+metatags:
+    description: "SGLang function calling: tool parsers for DeepSeek, Llama, Qwen, Mistral, GLM, Kimi K2. OpenAI-compatible tool use API."
+---
+This guide demonstrates how to use SGLang’s [Function calling](https://platform.openai.com/docs/guides/function-calling) functionality.
diff -- docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx
@@ -0,0 +1,663 @@
+---
+title: "Structured Outputs For Reasoning Models"
+metatags:
+    description: "SGLang structured outputs for reasoning models: free-form thinking with constrained final output for DeepSeek R1, QwQ models."
+---
+When working with reasoning models that use special tokens like `&lt;think&gt;...&lt;/think&gt;` to denote reasoning sections, you might want to allow free-form text within these
diff -- docs_new/docs/advanced_features/separate_reasoning.mdx
@@ -0,0 +1,317 @@
```

- 已读文件:
  - docs: `docs_new/docs/advanced_features/tool_parser.mdx` added +740/-0; `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx` added +663/-0; `docs_new/docs/advanced_features/separate_reasoning.mdx` added +317/-0; `docs_new/docs/hardware-platforms/ascend-npus/Support-Features-on-Ascend-NPU.mdx` added +3327/-0; `docs_new/docs/hardware-platforms/ascend-npus/Best-Practice-on-Ascend-NPU.mdx` added +2911/-0; `docs_new/docs/advanced_features/server_arguments.mdx` added +2871/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/.github/workflows/sync-lmsys-sglang-blogs.yml`, `docs_new/.gitignore`, `docs_new/.mintignore`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #23337 - [Docs] Sync docs_new with legacy docs and update migration redirects

- 链接: https://github.com/sgl-project/sglang/pull/23337
- 状态/时间: merged / 2026-04-21
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 179 个文件，+16004/-8152，可读 patch 23604 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Docs] Sync docs_new with legacy docs and update migration redirects」；模型线: Ring 2.5；类别: 文档/测试/CI；主要 diff: `docs_new/docs/supported-models/multimodal_language_models.mdx`, `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`；技术摘要: 覆盖「[Docs] Sync docs_new with legacy docs and update migration redirects」；主要实现面是 `docs_new/docs/supported-models/multimodal_language_models.mdx`, `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx`, `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/docs/supported-models/multimodal_language_models.mdx` renamed +73/-14 (87 lines); hunks: -1,15 +1,18; -19,11 +22,9 @@ Below the supported models are summarized in a table.；`docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx` modified +23/-23 (46 lines); hunks: -3,17 +3,17 @@ title: "Structured Outputs For Reasoning Models"; -252,9 +252,9 @@ If a you choose to call a function ONLY reply in the followi...；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` renamed +1809/-463 (2272 lines)；`docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_support_features.mdx` renamed +671/-1418 (2089 lines)。
- 代码 diff 细节:
  - `docs_new/docs/supported-models/multimodal_language_models.mdx` renamed +73/-14 (87 lines); hunks: -1,15 +1,18; -19,11 +22,9 @@ Below the supported models are summarized in a table.
  - `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx` modified +23/-23 (46 lines); hunks: -3,17 +3,17 @@ title: "Structured Outputs For Reasoning Models"; -252,9 +252,9 @@ If a you choose to call a function ONLY reply in the followi...
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` renamed +1809/-463 (2272 lines)
  - `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_support_features.mdx` renamed +671/-1418 (2089 lines)
  - `docs_new/docs/advanced_features/server_arguments.mdx` modified +446/-486 (932 lines)
- 关键代码摘录:

```diff
diff -- docs_new/docs/supported-models/multimodal_language_models.mdx
@@ -1,15 +1,18 @@
+---
+title: "Multimodal Language Models"
+metatags:
+  description: "Documentation for Multimodal Language Models"
+---
-<CodeGroup>
diff -- docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx
@@ -3,17 +3,17 @@ title: "Structured Outputs For Reasoning Models"
-When working with reasoning models that use special tokens like `&lt;think&gt;...&lt;/think&gt;` to denote reasoning sections, you might want to allow free-form text within these
+When working with reasoning models that use special tokens like `<think>...</think>` to denote reasoning sections, you might want to allow free-form text within these sections whi
-To enable this feature, use the `--reasoning-parser` flag which decide the think_end_token, such as `&lt;/think&gt;`, when launching the server. You can also specify the reasoning
+To enable this feature, use the `--reasoning-parser` flag which decide the think_end_token, such as `</think>`, when launching the server. You can also specify the reasoning parse
-- [DeepSeek R1 series](https://huggingface.co/collections/deepseek-ai/deepseek-r1-678e1e131c0169c0bc89728d): The reasoning content is wrapped with `&lt;think&gt;` and `&lt;/think&
-- [QwQ](https://huggingface.co/Qwen/QwQ-32B): The reasoning content is wrapped with `&lt;think&gt;` and `&lt;/think&gt;` tags.
diff -- docs_new/docs/hardware-platforms/tpu.mdx
@@ -2,65 +2,67 @@
```

- 已读文件:
  - docs: `docs_new/docs/supported-models/multimodal_language_models.mdx` renamed +73/-14; `docs_new/docs/advanced_features/structured_outputs_for_reasoning_models.mdx` modified +23/-23; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_best_practice.mdx` renamed +1809/-463; `docs_new/docs/hardware-platforms/ascend-npus/ascend_npu_support_features.mdx` renamed +671/-1418; `docs_new/docs/advanced_features/server_arguments.mdx` modified +446/-486; `docs_new/docs/hardware-platforms/tpu.mdx` modified +425/-468
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-Math-V2.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR-2.mdx`, `docs_new/cookbook/autoregressive/DeepSeek/DeepSeek-OCR.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #23732 - Apply should_use_dp_reduce_scatterv guard to remaining MoE models (follow-up to #23731)

- 链接: https://github.com/sgl-project/sglang/pull/23732
- 状态/时间: merged / 2026-04-26
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 13 个文件，+59/-12，可读 patch 290 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Apply should_use_dp_reduce_scatterv guard to remaining MoE models (follow-up to #23731)」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/llada2.py`, `python/sglang/srt/models/hunyuan_v3.py`, `python/sglang/srt/models/bailing_moe_linear.py`；技术摘要: 覆盖「Apply should_use_dp_reduce_scatterv guard to remaining MoE models (follow-up to #23731)」；主要实现面是 `python/sglang/srt/models/llada2.py`, `python/sglang/srt/models/hunyuan_v3.py`, `python/sglang/srt/models/bailing_moe_linear.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/llada2.py` modified +10/-2 (12 lines); hunks: -55,7 +55,11; -379,7 +383,11 @@ def forward_normal(; symbols: forward_normal，涉及 `forward_normal`；`python/sglang/srt/models/hunyuan_v3.py` modified +7/-4 (11 lines); hunks: -34,6 +34,7; -191,10 +192,11 @@ def _forward_single_stream(self, hidden_states: torch.Tens...; symbols: _forward_single_stream, _forward_dual_stream，涉及 `_forward_single_stream, _forward_dual_stream`；`python/sglang/srt/models/bailing_moe_linear.py` modified +7/-1 (8 lines); hunks: -34,6 +34,7; -347,7 +348,12 @@ def forward(; symbols: forward，涉及 `forward`；`python/sglang/srt/models/exaone_moe.py` modified +6/-2 (8 lines); hunks: -47,7 +47,7; -300,7 +300,11 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/llada2.py` modified +10/-2 (12 lines); hunks: -55,7 +55,11; -379,7 +383,11 @@ def forward_normal(; symbols: forward_normal
  - `python/sglang/srt/models/hunyuan_v3.py` modified +7/-4 (11 lines); hunks: -34,6 +34,7; -191,10 +192,11 @@ def _forward_single_stream(self, hidden_states: torch.Tens...; symbols: _forward_single_stream, _forward_dual_stream
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +7/-1 (8 lines); hunks: -34,6 +34,7; -347,7 +348,12 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/exaone_moe.py` modified +6/-2 (8 lines); hunks: -47,7 +47,7; -300,7 +300,11 @@ def forward(; symbols: forward
  - `python/sglang/srt/models/llama4.py` modified +6/-1 (7 lines); hunks: -39,6 +39,7; -145,7 +146,11 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/llada2.py
@@ -55,7 +55,11 @@
-from sglang.srt.layers.moe import get_deepep_mode, get_moe_a2a_backend
+from sglang.srt.layers.moe import (
+    get_deepep_mode,
+    get_moe_a2a_backend,
+    should_use_dp_reduce_scatterv,
+)
diff -- python/sglang/srt/models/hunyuan_v3.py
@@ -34,6 +34,7 @@
+from sglang.srt.layers.moe import should_use_dp_reduce_scatterv
@@ -191,10 +192,11 @@ def _forward_single_stream(self, hidden_states: torch.Tensor) -> torch.Tensor:
-        if self.ep_size > 1:
+        skip_post_reduce = should_use_dp_reduce_scatterv()
+        if self.ep_size > 1 and not skip_post_reduce:
-        if self.tp_size > 1:
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -34,6 +34,7 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/models/llada2.py` modified +10/-2; `python/sglang/srt/models/hunyuan_v3.py` modified +7/-4; `python/sglang/srt/models/bailing_moe_linear.py` modified +7/-1; `python/sglang/srt/models/exaone_moe.py` modified +6/-2; `python/sglang/srt/models/llama4.py` modified +6/-1; `python/sglang/srt/models/sarvam_moe.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe.py`, `python/sglang/srt/models/bailing_moe_linear.py`, `python/sglang/srt/models/deepseek_v2.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23748 - refactor(moe): centralize post-experts all-reduce skip predicate

- 链接: https://github.com/sgl-project/sglang/pull/23748
- 状态/时间: merged / 2026-04-27
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 17 个文件，+134/-132，可读 patch 532 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「refactor(moe): centralize post-experts all-reduce skip predicate」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/sarvam_moe.py`, `python/sglang/srt/models/deepseek_v2.py`；技术摘要: 覆盖「refactor(moe): centralize post-experts all-reduce skip predicate」；主要实现面是 `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/sarvam_moe.py`, `python/sglang/srt/models/deepseek_v2.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/moe/utils.py` modified +33/-0 (33 lines); hunks: -346,6 +346,39 @@ def should_use_dp_reduce_scatterv():; symbols: should_use_dp_reduce_scatterv, should_skip_post_experts_all_reduce, speculative_moe_backend_context，涉及 `should_use_dp_reduce_scatterv, should_skip_post_experts_all_reduce, speculative_moe_backend_context`；`python/sglang/srt/models/sarvam_moe.py` modified +9/-16 (25 lines); hunks: -39,10 +39,7; -373,12 +370,10 @@ def forward_normal_dual_stream(; symbols: forward_normal_dual_stream, forward_normal，涉及 `forward_normal_dual_stream, forward_normal`；`python/sglang/srt/models/deepseek_v2.py` modified +9/-13 (22 lines); hunks: -85,7 +85,7; -651,12 +651,10 @@ def forward_normal_dual_stream(; symbols: forward_normal_dual_stream, _post_combine_hook，涉及 `forward_normal_dual_stream, _post_combine_hook`；`python/sglang/srt/models/glm4_moe.py` modified +9/-13 (22 lines); hunks: -61,7 +61,7; -594,12 +594,10 @@ def forward_normal_dual_stream(; symbols: forward_normal_dual_stream, forward_normal，涉及 `forward_normal_dual_stream, forward_normal`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/moe/utils.py` modified +33/-0 (33 lines); hunks: -346,6 +346,39 @@ def should_use_dp_reduce_scatterv():; symbols: should_use_dp_reduce_scatterv, should_skip_post_experts_all_reduce, speculative_moe_backend_context
  - `python/sglang/srt/models/sarvam_moe.py` modified +9/-16 (25 lines); hunks: -39,10 +39,7; -373,12 +370,10 @@ def forward_normal_dual_stream(; symbols: forward_normal_dual_stream, forward_normal
  - `python/sglang/srt/models/deepseek_v2.py` modified +9/-13 (22 lines); hunks: -85,7 +85,7; -651,12 +651,10 @@ def forward_normal_dual_stream(; symbols: forward_normal_dual_stream, _post_combine_hook
  - `python/sglang/srt/models/glm4_moe.py` modified +9/-13 (22 lines); hunks: -61,7 +61,7; -594,12 +594,10 @@ def forward_normal_dual_stream(; symbols: forward_normal_dual_stream, forward_normal
  - `python/sglang/srt/models/qwen3_moe.py` modified +9/-13 (22 lines); hunks: -50,8 +50,7; -332,20 +331,17 @@ def forward_normal(; symbols: forward_normal
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/moe/utils.py
@@ -346,6 +346,39 @@ def should_use_dp_reduce_scatterv():
+def should_skip_post_experts_all_reduce(
+    *,
+    is_tp_path: bool,
+    use_reduce_scatter: bool = False,
+    should_allreduce_fusion: bool = False,
+) -> bool:
diff -- python/sglang/srt/models/sarvam_moe.py
@@ -39,10 +39,7 @@
-from sglang.srt.layers.moe import (
-    should_use_dp_reduce_scatterv,
-    should_use_flashinfer_cutlass_moe_fp4_allgather,
-)
+from sglang.srt.layers.moe import should_skip_post_experts_all_reduce
@@ -373,12 +370,10 @@ def forward_normal_dual_stream(
diff -- python/sglang/srt/models/deepseek_v2.py
@@ -85,7 +85,7 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/moe/utils.py` modified +33/-0; `python/sglang/srt/models/sarvam_moe.py` modified +9/-16; `python/sglang/srt/models/deepseek_v2.py` modified +9/-13; `python/sglang/srt/models/glm4_moe.py` modified +9/-13; `python/sglang/srt/models/qwen3_moe.py` modified +9/-13; `python/sglang/srt/models/hunyuan_v3.py` modified +13/-7
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/moe/__init__.py`, `python/sglang/srt/layers/moe/utils.py`, `python/sglang/srt/models/bailing_moe.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #21126 - [4/N] Quantization Refactor: AWQ schemes and Kernel call and weight init split

- 链接: https://github.com/sgl-project/sglang/pull/21126
- 状态/时间: merged / 2026-04-30
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 20 个文件，+1419/-1031，可读 patch 2590 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[4/N] Quantization Refactor: AWQ schemes and Kernel call and weight init split」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/layers/quantization/awq.py`, `python/sglang/srt/layers/quantization/awq/awq.py`, `python/sglang/srt/layers/quantization/awq/schemes/awq_moe.py`；技术摘要: 覆盖「[4/N] Quantization Refactor: AWQ schemes and Kernel call and weight init split」；主要实现面是 `python/sglang/srt/layers/quantization/awq.py`, `python/sglang/srt/layers/quantization/awq/awq.py`, `python/sglang/srt/layers/quantization/awq/schemes/awq_moe.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/quantization/awq.py` removed +0/-966 (966 lines); hunks: -1,966 +0,0; symbols: is_layer_skipped_awq, AWQConfig, for, __init__，涉及 `is_layer_skipped_awq, AWQConfig, for`；`python/sglang/srt/layers/quantization/awq/awq.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: is_layer_skipped_awq, AWQConfig, for, __init__，涉及 `is_layer_skipped_awq, AWQConfig, for`；`python/sglang/srt/layers/quantization/awq/schemes/awq_moe.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: AWQMoEScheme, __init__, _init_kernel, create_weights，涉及 `AWQMoEScheme, __init__, _init_kernel`；`python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: AWQLinearScheme, __init__, _init_kernel, create_weights，涉及 `AWQLinearScheme, __init__, _init_kernel`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/quantization/awq.py` removed +0/-966 (966 lines); hunks: -1,966 +0,0; symbols: is_layer_skipped_awq, AWQConfig, for, __init__
  - `python/sglang/srt/layers/quantization/awq/awq.py` added +484/-0 (484 lines); hunks: -0,0 +1,484; symbols: is_layer_skipped_awq, AWQConfig, for, __init__
  - `python/sglang/srt/layers/quantization/awq/schemes/awq_moe.py` added +156/-0 (156 lines); hunks: -0,0 +1,156; symbols: AWQMoEScheme, __init__, _init_kernel, create_weights
  - `python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py` added +110/-0 (110 lines); hunks: -0,0 +1,110; symbols: AWQLinearScheme, __init__, _init_kernel, create_weights
  - `python/sglang/srt/layers/quantization/awq/schemes/awq_marlin.py` added +105/-0 (105 lines); hunks: -0,0 +1,105; symbols: AWQMarlinLinearScheme, __init__, create_weights, process_weights_after_loading
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/quantization/awq.py
@@ -1,966 +0,0 @@
-# SPDX-License-Identifier: Apache-2.0
-from __future__ import annotations
-import logging
-import warnings
-from typing import TYPE_CHECKING, Any, Dict, List, Optional
-import torch
diff -- python/sglang/srt/layers/quantization/awq/awq.py
@@ -0,0 +1,484 @@
+# SPDX-License-Identifier: Apache-2.0
+from __future__ import annotations
+import logging
+import warnings
+from typing import TYPE_CHECKING, Any, Dict, List, Optional
+import torch
diff -- python/sglang/srt/layers/quantization/awq/schemes/awq_moe.py
@@ -0,0 +1,156 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/quantization/awq.py` removed +0/-966; `python/sglang/srt/layers/quantization/awq/awq.py` added +484/-0; `python/sglang/srt/layers/quantization/awq/schemes/awq_moe.py` added +156/-0; `python/sglang/srt/layers/quantization/awq/schemes/awq_linear.py` added +110/-0; `python/sglang/srt/layers/quantization/awq/schemes/awq_marlin.py` added +105/-0; `python/sglang/srt/layers/quantization/awq/schemes/awq_cpu.py` renamed +35/-51
- 验证与风险: diff 自带测试面 `test/registered/quant/test_awq_dequant.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #24333 - nextn subclass owns post_load_weights is_nextn

- 链接: https://github.com/sgl-project/sglang/pull/24333
- 状态/时间: merged / 2026-05-04
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 4 个文件，+30/-25，可读 patch 138 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「nextn subclass owns post_load_weights is_nextn」；模型线: Ring 2.5；类别: 模型实现调整；主要 diff: `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/model_loader/loader.py`；技术摘要: 覆盖「nextn subclass owns post_load_weights is_nextn」；主要实现面是 `python/sglang/srt/models/bailing_moe_nextn.py`, `python/sglang/srt/models/deepseek_nextn.py`, `python/sglang/srt/model_loader/loader.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/bailing_moe_nextn.py` modified +9/-3 (12 lines); hunks: -217,7 +217,8 @@ def __init__(; -243,8 +244,13 @@ def set_embed_and_head(self, embed, head):; symbols: __init__, forward, set_embed_and_head, load_weights，涉及 `__init__, forward, set_embed_and_head`；`python/sglang/srt/models/deepseek_nextn.py` modified +6/-0 (6 lines); hunks: -313,5 +313,11 @@ def forward(; symbols: forward, load_weights, post_load_weights，涉及 `forward, load_weights, post_load_weights`；`python/sglang/srt/model_loader/loader.py` modified +15/-10 (25 lines); hunks: -78,7 +78,6; -286,6 +285,15 @@ def _initialize_model(; symbols: _initialize_model, _post_load_weights, BaseModelLoader, for，涉及 `_initialize_model, _post_load_weights, BaseModelLoader`；`python/sglang/srt/model_loader/utils.py` modified +0/-12 (12 lines); hunks: -247,18 +247,6 @@ def get_architecture_class_name(model_config: ModelConfig)...; symbols: get_architecture_class_name, post_load_weights, should_deepgemm_weight_requant_ue8m0，涉及 `get_architecture_class_name, post_load_weights, should_deepgemm_weight_requant_ue8m0`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_nextn.py` modified +9/-3 (12 lines); hunks: -217,7 +217,8 @@ def __init__(; -243,8 +244,13 @@ def set_embed_and_head(self, embed, head):; symbols: __init__, forward, set_embed_and_head, load_weights
  - `python/sglang/srt/models/deepseek_nextn.py` modified +6/-0 (6 lines); hunks: -313,5 +313,11 @@ def forward(; symbols: forward, load_weights, post_load_weights
  - `python/sglang/srt/model_loader/loader.py` modified +15/-10 (25 lines); hunks: -78,7 +78,6; -286,6 +285,15 @@ def _initialize_model(; symbols: _initialize_model, _post_load_weights, BaseModelLoader, for
  - `python/sglang/srt/model_loader/utils.py` modified +0/-12 (12 lines); hunks: -247,18 +247,6 @@ def get_architecture_class_name(model_config: ModelConfig)...; symbols: get_architecture_class_name, post_load_weights, should_deepgemm_weight_requant_ue8m0
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_nextn.py
@@ -217,7 +217,8 @@ def __init__(
-            self.post_load_weights_func = BailingMoEForCausalLM.post_load_weights
+            # V1 BailingMoeAttention is standard QKV (no kv_b_proj), no fixup needed.
+            self.post_load_weights_func = None
@@ -243,8 +244,13 @@ def set_embed_and_head(self, embed, head):
-    def post_load_weights(self, is_nextn=False, weight_names=None):
-        self.post_load_weights_func(self, is_nextn=is_nextn, weight_names=weight_names)
diff -- python/sglang/srt/models/deepseek_nextn.py
@@ -313,5 +313,11 @@ def forward(
+    def post_load_weights(self, is_nextn=True, weight_names=None):
+        # `is_nextn` is pinned to True for the NextN subclass; the parameter is kept
+        # only because the mixin's `do_load_weights` calls `self.post_load_weights`
+        # with `is_nextn=...` as a kwarg.
+        super().post_load_weights(is_nextn=True, weight_names=weight_names)
diff -- python/sglang/srt/model_loader/loader.py
@@ -78,7 +78,6 @@
-    post_load_weights,
```

- 已读文件:
  - runtime: `python/sglang/srt/models/bailing_moe_nextn.py` modified +9/-3; `python/sglang/srt/models/deepseek_nextn.py` modified +6/-0; `python/sglang/srt/model_loader/loader.py` modified +15/-10; `python/sglang/srt/model_loader/utils.py` modified +0/-12
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/model_loader/loader.py`, `python/sglang/srt/model_loader/utils.py`, `python/sglang/srt/models/bailing_moe_nextn.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23837 - Add Ling_2_6

- 链接: https://github.com/sgl-project/sglang/pull/23837
- 状态/时间: merged / 2026-05-27
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 12 个文件，+813/-68，可读 patch 1107 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add Ling_2_6」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e_down.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20_down.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json`；技术摘要: 覆盖「Add Ling_2_6」；主要实现面是 `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e_down.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20_down.json`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e_down.json` added +164/-0 (164 lines); hunks: -0,0 +1,164；`python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20_down.json` added +164/-0 (164 lines); hunks: -0,0 +1,164；`python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json` added +146/-0 (146 lines); hunks: -0,0 +1,146；`python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20.json` added +146/-0 (146 lines); hunks: -0,0 +1,146。
- 代码 diff 细节:
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e_down.json` added +164/-0 (164 lines); hunks: -0,0 +1,164
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20_down.json` added +164/-0 (164 lines); hunks: -0,0 +1,164
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json` added +146/-0 (146 lines); hunks: -0,0 +1,146
  - `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20.json` added +146/-0 (146 lines); hunks: -0,0 +1,146
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +78/-34 (112 lines); hunks: -57,6 +57,7; -243,9 +244,11 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e_down.json
@@ -0,0 +1,164 @@
+{
+    "1": {
+        "BLOCK_SIZE_M": 16,
+        "BLOCK_SIZE_N": 32,
+        "BLOCK_SIZE_K": 256,
+        "GROUP_SIZE_M": 1,
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20_down.json
@@ -0,0 +1,164 @@
+{
+    "1": {
+        "BLOCK_SIZE_M": 16,
+        "BLOCK_SIZE_N": 32,
+        "BLOCK_SIZE_K": 256,
+        "GROUP_SIZE_M": 1,
diff -- python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json
@@ -0,0 +1,146 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e_down.json` added +164/-0; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20_down.json` added +164/-0; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json` added +146/-0; `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20.json` added +146/-0; `python/sglang/srt/models/bailing_moe_linear.py` modified +78/-34; `python/sglang/srt/model_executor/model_runner_kv_cache_mixin.py` modified +80/-24
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/linear/lightning_backend.py`, `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_5_1/E=256,N=512,device_name=NVIDIA_H20-3e.json`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #26474 - [HotFix][Ling 2.6] Fix HybridLinearAttn dispatcher for Ling-2.6

- 链接: https://github.com/sgl-project/sglang/pull/26474
- 状态/时间: merged / 2026-05-29
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+70/-1，可读 patch 88 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[HotFix][Ling 2.6] Fix HybridLinearAttn dispatcher for Ling-2.6」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`, `test/registered/8-gpu-models/test_ling_2_6_flash.py`；技术摘要: 覆盖「[HotFix][Ling 2.6] Fix HybridLinearAttn dispatcher for Ling-2.6」；主要实现面是 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`, `test/registered/8-gpu-models/test_ling_2_6_flash.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +10/-1 (11 lines); hunks: -811,9 +811,18 @@ def __init__(; symbols: __init__, _is_full_attn，涉及 `__init__, _is_full_attn`；`python/sglang/srt/models/bailing_moe_linear.py` modified +6/-0 (6 lines); hunks: -508,6 +508,12 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/registered/8-gpu-models/test_ling_2_6_flash.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: TestLing26Flash，涉及 `TestLing26Flash`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +10/-1 (11 lines); hunks: -811,9 +811,18 @@ def __init__(; symbols: __init__, _is_full_attn
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-0 (6 lines); hunks: -508,6 +508,12 @@ def __init__(; symbols: __init__
  - `test/registered/8-gpu-models/test_ling_2_6_flash.py` added +54/-0 (54 lines); hunks: -0,0 +1,54; symbols: TestLing26Flash
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -811,9 +811,18 @@ def __init__(
-        # Dispatch by the layer's runtime type
+        # Explicit linear-attention subclass → strong linear signal (KDA, GDN,
+        # Qwen3-Next, Qwen3.5 main linear layers).
+        # Some hybrid models (Ling-2.5/2.6) wrap their linear layers in plain
+        # `RadixAttention` rather than `RadixLinearAttention`. Those wrappers
+        # set `_is_linear_attention=True` on the attn module so we can
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -508,6 +508,12 @@ def __init__(
+        # Marker for HybridLinearAttnBackend._is_full_attn: Bailing wraps
+        # linear-attention layers in a plain RadixAttention, so the
+        # dispatcher can't tell from the type alone that this is a linear
+        # layer (would otherwise default to the full-attn backend, e.g. the
+        # same way MTP/NEXTN draft layers are routed).
+        self.attn._is_linear_attention = True
diff -- test/registered/8-gpu-models/test_ling_2_6_flash.py
@@ -0,0 +1,54 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +10/-1; `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-0
  - tests: `test/registered/8-gpu-models/test_ling_2_6_flash.py` added +54/-0
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_ling_2_6_flash.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #26623 - Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T)

- 链接: https://github.com/sgl-project/sglang/pull/26623
- 状态/时间: merged / 2026-06-02
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+10/-21，可读 patch 62 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T)」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`, `test/registered/8-gpu-models/test_ling_2_6_flash.py`；技术摘要: 覆盖「Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T)」；主要实现面是 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`, `test/registered/8-gpu-models/test_ling_2_6_flash.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +8/-13 (21 lines); hunks: -825,22 +825,17 @@ def __init__(; symbols: __init__, _is_full_attn，涉及 `__init__, _is_full_attn`；`python/sglang/srt/models/bailing_moe_linear.py` modified +0/-6 (6 lines); hunks: -508,12 +508,6 @@ def __init__(; symbols: __init__，涉及 `__init__`；`test/registered/8-gpu-models/test_ling_2_6_flash.py` modified +2/-2 (4 lines); hunks: -3,7 +3,7; -12,7 +12,7; symbols: TestLing26Flash，涉及 `TestLing26Flash`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +8/-13 (21 lines); hunks: -825,22 +825,17 @@ def __init__(; symbols: __init__, _is_full_attn
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-6 (6 lines); hunks: -508,12 +508,6 @@ def __init__(; symbols: __init__
  - `test/registered/8-gpu-models/test_ling_2_6_flash.py` modified +2/-2 (4 lines); hunks: -3,7 +3,7; -12,7 +12,7; symbols: TestLing26Flash
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -825,22 +825,17 @@ def __init__(
-        self, layer: Optional[RadixAttention], layer_id: Optional[int] = None
+        self,
+        layer: Optional[Union[RadixAttention, RadixLinearAttention]],
+        layer_id: Optional[int] = None,
-        # Explicit linear-attention subclass → strong linear signal (KDA, GDN,
-        # Qwen3-Next, Qwen3.5 main linear layers).
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -508,12 +508,6 @@ def __init__(
-        # Marker for HybridLinearAttnBackend._is_full_attn: Bailing wraps
-        # linear-attention layers in a plain RadixAttention, so the
-        # dispatcher can't tell from the type alone that this is a linear
-        # layer (would otherwise default to the full-attn backend, e.g. the
-        # same way MTP/NEXTN draft layers are routed).
-        self.attn._is_linear_attention = True
diff -- test/registered/8-gpu-models/test_ling_2_6_flash.py
@@ -3,7 +3,7 @@
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +8/-13; `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-6
  - tests: `test/registered/8-gpu-models/test_ling_2_6_flash.py` modified +2/-2
- 验证与风险: diff 自带测试面 `test/registered/8-gpu-models/test_ling_2_6_flash.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #27116 - Revert "Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T)"

- 链接: https://github.com/sgl-project/sglang/pull/27116
- 状态/时间: merged / 2026-06-03
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 2 个文件，+19/-8，可读 patch 44 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Revert "Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T)"」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`；技术摘要: 覆盖「Revert "Fix hybrid linear attention misrouting plain-RadixAttention linear layers to the full backend (Ring-2.5-1T)"」；主要实现面是 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +13/-8 (21 lines); hunks: -782,17 +782,22 @@ def __init__(; symbols: __init__, _is_full_attn，涉及 `__init__, _is_full_attn`；`python/sglang/srt/models/bailing_moe_linear.py` modified +6/-0 (6 lines); hunks: -508,6 +508,12 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +13/-8 (21 lines); hunks: -782,17 +782,22 @@ def __init__(; symbols: __init__, _is_full_attn
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-0 (6 lines); hunks: -508,6 +508,12 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -782,17 +782,22 @@ def __init__(
-        self,
-        layer: Optional[Union[RadixAttention, RadixLinearAttention]],
-        layer_id: Optional[int] = None,
+        self, layer: Optional[RadixAttention], layer_id: Optional[int] = None
-        # RadixLinearAttention is unambiguously a linear-attention layer.
-        # Everything else (including plain RadixAttention) must be classified by
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -508,6 +508,12 @@ def __init__(
+        # Marker for HybridLinearAttnBackend._is_full_attn: Bailing wraps
+        # linear-attention layers in a plain RadixAttention, so the
+        # dispatcher can't tell from the type alone that this is a linear
+        # layer (would otherwise default to the full-attn backend, e.g. the
+        # same way MTP/NEXTN draft layers are routed).
+        self.attn._is_linear_attention = True
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +13/-8; `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #27120 - Fix hybrid linear attention dispatch by layer id with draft-worker awareness

- 链接: https://github.com/sgl-project/sglang/pull/27120
- 状态/时间: merged / 2026-06-03
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 3 个文件，+5/-23，可读 patch 56 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Fix hybrid linear attention dispatch by layer id with draft-worker awareness」；模型线: Ring 2.5；类别: 缺陷修复；主要 diff: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/models/bailing_moe_linear.py`；技术摘要: 覆盖「Fix hybrid linear attention dispatch by layer id with draft-worker awareness」；主要实现面是 `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/models/bailing_moe_linear.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +0/-16 (16 lines); hunks: -16,7 +16,6; -784,21 +783,6 @@ def __init__(; symbols: __init__, _is_full_attn，涉及 `__init__, _is_full_attn`；`python/sglang/srt/layers/attention/attention_registry.py` modified +5/-1 (6 lines); hunks: -314,7 +314,11 @@ def attn_backend_wrapper(runner: "ModelRunner", full_attn_b...; symbols: attn_backend_wrapper，涉及 `attn_backend_wrapper`；`python/sglang/srt/models/bailing_moe_linear.py` modified +0/-6 (6 lines); hunks: -508,12 +508,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +0/-16 (16 lines); hunks: -16,7 +16,6; -784,21 +783,6 @@ def __init__(; symbols: __init__, _is_full_attn
  - `python/sglang/srt/layers/attention/attention_registry.py` modified +5/-1 (6 lines); hunks: -314,7 +314,11 @@ def attn_backend_wrapper(runner: "ModelRunner", full_attn_b...; symbols: attn_backend_wrapper
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-6 (6 lines); hunks: -508,12 +508,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py
@@ -16,7 +16,6 @@
-from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
@@ -784,21 +783,6 @@ def __init__(
-        # Explicit linear-attention subclass → strong linear signal (KDA, GDN,
-        # Qwen3-Next, Qwen3.5 main linear layers).
-        if isinstance(layer, RadixLinearAttention):
-            return False
diff -- python/sglang/srt/layers/attention/attention_registry.py
@@ -314,7 +314,11 @@ def attn_backend_wrapper(runner: "ModelRunner", full_attn_backend: "AttentionBac
-        full_attn_layers = cfg.full_attention_layer_ids
+        if runner.is_draft_worker:
+            # FIXME: we assume that MTP/NEXTN always use full-attention.
+            full_attn_layers = [0]
+        else:
+            full_attn_layers = cfg.full_attention_layer_ids
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -508,12 +508,6 @@ def __init__(
```

- 已读文件:
  - runtime: `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py` modified +0/-16; `python/sglang/srt/layers/attention/attention_registry.py` modified +5/-1; `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #23906 - [Refactor] Cuda Graph Runner/Backend Refactor

- 链接: https://github.com/sgl-project/sglang/pull/23906
- 状态/时间: merged / 2026-06-10
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 160 个文件，+5197/-3068，可读 patch 12233 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[Refactor] Cuda Graph Runner/Backend Refactor」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`；技术摘要: 覆盖「[Refactor] Cuda Graph Runner/Backend Refactor」；主要实现面是 `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py`, `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860 (860 lines); hunks: -1,860 +0,0; symbols: freeze_gc, _to_torch, patch_model, get_global_graph_memory_pool，涉及 `freeze_gc, _to_torch, patch_model`；`python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0 (846 lines); hunks: -0,0 +1,846; symbols: PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled, _cache_loc_dtype，涉及 `PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled`；`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463 (757 lines); hunks: -1,4 +1,4; -11,33 +11,36; symbols: _make_graph_key, build_replay_fb_view, _allocate_decode_buffers, get_is_capture_mode，涉及 `_make_graph_key, build_replay_fb_view, _allocate_decode_buffers`；`python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541 (541 lines); hunks: -1,541 +0,0; symbols: BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank, _init_buffers，涉及 `BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank`。
- 代码 diff 细节:
  - `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860 (860 lines); hunks: -1,860 +0,0; symbols: freeze_gc, _to_torch, patch_model, get_global_graph_memory_pool
  - `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0 (846 lines); hunks: -0,0 +1,846; symbols: PrefillCudaGraphRunner, __init__, _is_mamba_track_enabled, _cache_loc_dtype
  - `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463 (757 lines); hunks: -1,4 +1,4; -11,33 +11,36; symbols: _make_graph_key, build_replay_fb_view, _allocate_decode_buffers, get_is_capture_mode
  - `python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541 (541 lines); hunks: -1,541 +0,0; symbols: BreakableCudaGraphRunner, __init__, _has_inactive_dp_rank, _init_buffers
  - `python/sglang/srt/model_executor/runner_utils/buffers.py` added +442/-0 (442 lines); hunks: -0,0 +1,442; symbols: _grouped_foreach_copy_, foreach_copy, DecodeInputBuffers, create
- 关键代码摘录:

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

- 已读文件:
  - runtime: `python/sglang/srt/model_executor/piecewise_cuda_graph_runner.py` removed +0/-860; `python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py` added +846/-0; `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py` renamed +294/-463; `python/sglang/srt/model_executor/breakable_cuda_graph_runner.py` removed +0/-541; `python/sglang/srt/model_executor/runner_utils/buffers.py` added +442/-0; `python/sglang/srt/model_executor/runner_backend/tc_piecewise_cuda_graph_backend.py` added +225/-0
- 验证与风险: diff 自带测试面 `python/sglang/test/doc_patch.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsa_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28567 - Add get_parallel(): a structured accessor for parallel-topology state

- 链接: https://github.com/sgl-project/sglang/pull/28567
- 状态/时间: merged / 2026-06-18
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 184 个文件，+1865/-1727，可读 patch 8932 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「Add get_parallel(): a structured accessor for parallel-topology state」；模型线: Ring 2.5；类别: 模型支持/运行时入口；主要 diff: `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`；技术摘要: 覆盖「Add get_parallel(): a structured accessor for parallel-topology state」；主要实现面是 `python/sglang/srt/models/apertus.py`, `python/sglang/srt/models/solar.py`, `python/sglang/srt/models/gpt_oss.py`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `python/sglang/srt/models/apertus.py` modified +686/-687 (1373 lines); hunks: -1,687 +1,686; symbols: ApertusMLP, __init__, forward, ApertusAttention，涉及 `ApertusMLP, __init__, forward`；`python/sglang/srt/models/solar.py` modified +28/-27 (55 lines); hunks: -1,37 +1,14; -54,6 +31,30; symbols: __init__, forward, load_kv_cache_scales，涉及 `__init__, forward, load_kv_cache_scales`；`python/sglang/srt/models/gpt_oss.py` modified +17/-24 (41 lines); hunks: -28,21 +28,13; -76,6 +68,7; symbols: _resolve_moe_input_pad_multiple, __init__，涉及 `_resolve_moe_input_pad_multiple, __init__`；`python/sglang/srt/models/deepseek_v2.py` modified +14/-23 (37 lines); hunks: -47,9 +47,7; -72,12 +70,6; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/apertus.py` modified +686/-687 (1373 lines); hunks: -1,687 +1,686; symbols: ApertusMLP, __init__, forward, ApertusAttention
  - `python/sglang/srt/models/solar.py` modified +28/-27 (55 lines); hunks: -1,37 +1,14; -54,6 +31,30; symbols: __init__, forward, load_kv_cache_scales
  - `python/sglang/srt/models/gpt_oss.py` modified +17/-24 (41 lines); hunks: -28,21 +28,13; -76,6 +68,7; symbols: _resolve_moe_input_pad_multiple, __init__
  - `python/sglang/srt/models/deepseek_v2.py` modified +14/-23 (37 lines); hunks: -47,9 +47,7; -72,12 +70,6; symbols: __init__
  - `python/sglang/srt/layers/communicator.py` modified +13/-19 (32 lines); hunks: -23,8 +23,6; -44,12 +42,7; symbols: apply_aiter_all_reduce_fusion, init_context, should_fuse_mlp_allreduce_with_next_layer, is_same_group_size
- 关键代码摘录:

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

- 已读文件:
  - runtime: `python/sglang/srt/models/apertus.py` modified +686/-687; `python/sglang/srt/models/solar.py` modified +28/-27; `python/sglang/srt/models/gpt_oss.py` modified +17/-24; `python/sglang/srt/models/deepseek_v2.py` modified +14/-23; `python/sglang/srt/layers/communicator.py` modified +13/-19; `python/sglang/srt/models/qwen3_moe.py` modified +12/-18
- 验证与风险: diff 自带测试面 `python/sglang/test/kits/attention_unittest/attention_methods/dense_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsa_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dsv4_attention.py`, `python/sglang/test/kits/attention_unittest/attention_methods/dual_chunk_attention.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #28697 - [docs] Add B300 cookbook deployment options

- 链接: https://github.com/sgl-project/sglang/pull/28697
- 状态/时间: merged / 2026-06-19
- 反查来源: 保留自原 history/skill 显式引用
- 代码 diff 已读范围: GitHub Pull Request files API 返回 27 个文件，+503/-69，可读 patch 1291 行；本卡优先审计模型相关文件和高变更量文件。
- 动机: 标题「[docs] Add B300 cookbook deployment options」；模型线: Ring 2.5；类别: 性能/后端优化；主要 diff: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`；技术摘要: 覆盖「[docs] Add B300 cookbook deployment options」；主要实现面是 `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`, `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx`。下方保留文件级证据、代码摘录和验证风险。
- 实现要点: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167；`docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {；`docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {；`docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {。
- 代码 diff 细节:
  - `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0 (167 lines); hunks: -0,0 +1,167
  - `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2 (70 lines); hunks: -9,6 +9,11 @@ const lookupData = {; -182,6 +187,66 @@ const lookupData = {
  - `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16 (56 lines); hunks: -4,6 +4,7 @@ export const GLM5Deployment = () => {; -13,6 +14,7 @@ export const GLM5Deployment = () => {
  - `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10 (39 lines); hunks: -3,7 +3,7 @@ export const DeepSeekV32Deployment = () => {; -12,6 +12,7 @@ export const DeepSeekV32Deployment = () => {
  - `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15 (38 lines); hunks: -8,19 +8,19 @@ export const Qwen35Deployment = () => {; -149,7 +149,7 @@ export const Qwen35Deployment = () => {
- 关键代码摘录:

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

- 已读文件:
  - docs: `docs_new/src/snippets/autoregressive/intern-s1-deployment.jsx` added +167/-0; `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx` modified +68/-2; `docs_new/src/snippets/autoregressive/glm-5-deployment.jsx` modified +40/-16; `docs_new/src/snippets/autoregressive/deepseek-v32-deployment.jsx` modified +29/-10; `docs_new/src/snippets/autoregressive/qwen35-deployment.jsx` modified +23/-15; `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx` modified +16/-13
- 验证与风险: 该 PR 主要落在文档/示例 `docs_new/cookbook/autoregressive/InternLM/Intern-S1.mdx`, `docs_new/src/snippets/autoregressive/deepseek-math-v2-deployment.jsx`, `docs_new/src/snippets/autoregressive/deepseek-r1-advanced-deployment.jsx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #30137 - [refactor] Config resolution pipeline: full-stack review (10-PR series, review only)

- 链接: https://github.com/sgl-project/sglang/pull/30137
- 状态/时间: merged / 2026-07-05
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `8fb99bbaf8dc`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 74 个文件，+2035/-628，可读 patch 4159 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -1089,7 +1089,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -1089,7 +1089,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -58,7 +58,7 @@
-from sglang.srt.runtime_context import get_parallel
+from sglang.srt.runtime_context import get_flags, get_parallel
@@ -1089,7 +1089,7 @@ def __init__(
-                    use_attn_tp_group=get_global_server_args().enable_dp_lm_head,
+                    use_attn_tp_group=get_flags().enable_dp_lm_head,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30346 - [refactor] Read resolved config from server_args fields; retire the flags mirror tier

- 链接: https://github.com/sgl-project/sglang/pull/30346
- 状态/时间: merged / 2026-07-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `be32c575983a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 60 个文件，+236/-793，可读 patch 2167 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -1089,7 +1089,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -1089,7 +1089,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -58,7 +58,7 @@
-from sglang.srt.runtime_context import get_flags, get_parallel
+from sglang.srt.runtime_context import get_parallel, get_server_args
@@ -1089,7 +1089,7 @@ def __init__(
-                    use_attn_tp_group=get_flags().enable_dp_lm_head,
+                    use_attn_tp_group=get_server_args().enable_dp_lm_head,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30348 - [refactor] ctx.resources: named slots, stream leases, and workspace buffer leases

- 链接: https://github.com/sgl-project/sglang/pull/30348
- 状态/时间: merged / 2026-07-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `7709a1f358d4`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 45 个文件，+336/-172，可读 patch 1204 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -957,7 +957,7 @@ def __init__(; symbols: __init__, layer_fn，涉及 `__init__, layer_fn`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -58,7 +58,7; -957,7 +957,7 @@ def __init__(; symbols: __init__, layer_fn
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -58,7 +58,7 @@
-from sglang.srt.runtime_context import get_parallel, get_server_args
+from sglang.srt.runtime_context import get_parallel, get_server_args, get_stream
@@ -957,7 +957,7 @@ def __init__(
-        self.alt_stream = torch.cuda.Stream() if _is_cuda else None
+        self.alt_stream = get_stream("alt") if _is_cuda else None
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30493 - [refactor] Retire the legacy config accessor and the remaining process singletons

- 链接: https://github.com/sgl-project/sglang/pull/30493
- 状态/时间: merged / 2026-07-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `1f15308dca98`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 158 个文件，+773/-710，可读 patch 4840 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3 (5 lines); hunks: -59,7 +59,6; -534,7 +533,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3 (5 lines); hunks: -59,7 +59,6; -534,7 +533,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -59,7 +59,6 @@
-from sglang.srt.server_args import get_global_server_args
@@ -534,7 +533,7 @@ def __init__(
-            device=get_global_server_args().device,
+            device=get_server_args().device,
@@ -695,7 +694,7 @@ def __init__(
-            device=get_global_server_args().device,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30802 - [refactor] Move MLP collective flags onto ForwardFlags

- 链接: https://github.com/sgl-project/sglang/pull/30802
- 状态/时间: merged / 2026-07-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `fc2ef3530886`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 37 个文件，+469/-546，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +20/-19 (39 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +20/-19 (39 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +20/-19
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30784 - [Kernel] Migrate scattered quantization kernels to sglang.kernels (RFC #29630, Phase 2.5, 1/7)

- 链接: https://github.com/sgl-project/sglang/pull/30784
- 状态/时间: merged / 2026-07-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `874fc07d9bbb`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 252 个文件，+294/-214，可读 patch 1512 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -9,6 +9,7; -35,7 +36,6。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -9,6 +9,7; -35,7 +36,6
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -9,6 +9,7 @@
+from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
@@ -35,7 +36,6 @@
-from sglang.srt.layers.quantization.fp8_kernel import is_fp8_fnuz
@@ -102,7 +102,7 @@
-    from sglang.srt.layers.quantization.awq.awq_triton import (
+    from sglang.kernels.ops.quantization.awq_triton import (
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #30795 - [Kernel] Relocate vendored fla and mamba kernel trees to sglang.kernels (RFC #29630, Phase 2.5, 7/7)

- 链接: https://github.com/sgl-project/sglang/pull/30795
- 状态/时间: merged / 2026-07-15
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `4aadf94146b1`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 88 个文件，+225/-182，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31814 - config: read resolved config via namespace accessors

- 链接: https://github.com/sgl-project/sglang/pull/31814
- 状态/时间: merged / 2026-07-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `11a4c2d05771`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 162 个文件，+1103/-1209，可读 patch 0 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-9 (14 lines)。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-9 (14 lines)
- 关键代码摘录:

```diff
No textual patch was returned by GitHub for the selected changed files.
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #31816 - config: read parallel config leaves via get_parallel()

- 链接: https://github.com/sgl-project/sglang/pull/31816
- 状态/时间: merged / 2026-07-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `745b2ca45c7f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 61 个文件，+151/-192，可读 patch 1504 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-2 (3 lines); hunks: -57,7 +57,6; -1085,7 +1084,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-2 (3 lines); hunks: -57,7 +57,6; -1085,7 +1084,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -57,7 +57,6 @@
-    get_server_args,
@@ -1085,7 +1084,7 @@ def __init__(
-                    use_attn_tp_group=get_server_args().enable_dp_lm_head,
+                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32100 - Revert RuntimeContext config-namespace reads/roles (#31813–#31817)

- 链接: https://github.com/sgl-project/sglang/pull/32100
- 状态/时间: merged / 2026-07-22
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `f5dcbe8f142f`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 187 个文件，+1432/-1441，可读 patch 9351 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +11/-6 (17 lines); hunks: -12,12 +12,17; -54,9 +59,9; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +11/-6 (17 lines); hunks: -12,12 +12,17; -54,9 +59,9; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -12,12 +12,17 @@
-from sglang.srt.distributed import get_pp_group, tensor_model_parallel_all_reduce
+from sglang.srt.distributed import (
+    get_pp_group,
+    tensor_model_parallel_all_reduce,
+)
-from sglang.srt.layers.dp_attention import is_dp_attention_enabled
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +11/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33013 - config: read resolved config via namespace accessors

- 链接: https://github.com/sgl-project/sglang/pull/33013
- 状态/时间: merged / 2026-07-31
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `55b6769b0ede`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 187 个文件，+1110/-923，可读 patch 7373 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -59,6 +59,7; -529,7 +530,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -59,6 +59,7; -529,7 +530,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -59,6 +59,7 @@
+    get_device,
@@ -529,7 +530,7 @@ def __init__(
-            device=get_server_args().device,
+            device=get_device().device,
@@ -690,7 +691,7 @@ def __init__(
-            device=get_server_args().device,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #33170 - config: route parallel config-leaf reads through get_parallel()

- 链接: https://github.com/sgl-project/sglang/pull/33170
- 状态/时间: merged / 2026-08-01
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `47d8b5b749fd`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 81 个文件，+344/-405，可读 patch 2247 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-8 (10 lines); hunks: -58,13 +58,7; -1090,7 +1084,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-8 (10 lines); hunks: -58,13 +58,7; -1090,7 +1084,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -58,13 +58,7 @@
-from sglang.srt.runtime_context import (
-    get_device,
-    get_forward,
-    get_parallel,
-    get_server_args,
-    get_stream,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #32123 - [Docs] Rename docs_new/ to docs/

- 链接: https://github.com/sgl-project/sglang/pull/32123
- 状态/时间: merged / 2026-08-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`, `docs/src/snippets/autoregressive/ring-25-1t-deployment.jsx`；关联提交 `b819d2fb5bbd`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 491 个文件，+122/-102，可读 patch 741 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` renamed +0/-0 (0 lines)；`docs/src/snippets/autoregressive/ring-25-1t-deployment.jsx` renamed +0/-0 (0 lines)；`python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen，涉及 `gen`；`python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` renamed +0/-0 (0 lines)
  - `docs/src/snippets/autoregressive/ring-25-1t-deployment.jsx` renamed +0/-0 (0 lines)
  - `python/sglang/lang/api.py` modified +1/-1 (2 lines); hunks: -97,7 +97,7 @@ def gen(; symbols: gen
  - `python/sglang/lang/ir.py` modified +1/-1 (2 lines); hunks: -473,7 +473,7 @@ def __init__(; symbols: __init__
  - `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1 (2 lines); hunks: -31,7 +31,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/lang/api.py
@@ -97,7 +97,7 @@ def gen(
-    """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+    """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/lang/ir.py
@@ -473,7 +473,7 @@ def __init__(
-        """Call the model to generate. See the meaning of the arguments in docs_new/docs/basic_usage/sampling_params.mdx"""
+        """Call the model to generate. See the meaning of the arguments in docs/docs/basic_usage/sampling_params.mdx"""
diff -- python/sglang/srt/disaggregation/ascend/transfer_engine.py
@@ -31,7 +31,7 @@ def __init__(
-                "Please install memfabric_hybrid, for details, see docs_new/docs/advanced_features/pd_disaggregation.mdx"
+                "Please install memfabric_hybrid, for details, see docs/docs/advanced_features/pd_disaggregation.mdx"
diff -- python/sglang/srt/sampling/sampling_params.py
@@ -46,7 +46,7 @@ class SamplingParams(msgspec.Struct, kw_only=True, array_like=True):
-    See docs_new/docs/basic_usage/sampling_params.mdx
+    See docs/docs/basic_usage/sampling_params.mdx
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` renamed +0/-0; `docs/src/snippets/autoregressive/ring-25-1t-deployment.jsx` renamed +0/-0
  - runtime: `python/sglang/lang/api.py` modified +1/-1; `python/sglang/lang/ir.py` modified +1/-1; `python/sglang/srt/disaggregation/ascend/transfer_engine.py` modified +1/-1; `python/sglang/srt/sampling/sampling_params.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/lang/api.py`, `python/sglang/lang/ir.py`, `python/sglang/srt/disaggregation/ascend/transfer_engine.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36250 - config: spell the parallel config tier at the call site

- 链接: https://github.com/sgl-project/sglang/pull/36250
- 状态/时间: merged / 2026-08-26
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `8005df61d32c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 136 个文件，+1037/-799，可读 patch 4465 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1 (2 lines); hunks: -1084,7 +1084,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1 (2 lines); hunks: -1084,7 +1084,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -1084,7 +1084,7 @@ def __init__(
-                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
+                    use_attn_tp_group=get_parallel().config.enable_dp_lm_head,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #36620 - config: a parallel leaf with no live counterpart is read bare

- 链接: https://github.com/sgl-project/sglang/pull/36620
- 状态/时间: merged / 2026-08-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `ca1d7ed8e64c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 125 个文件，+343/-405，可读 patch 2510 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1 (2 lines); hunks: -1084,7 +1084,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1 (2 lines); hunks: -1084,7 +1084,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -1084,7 +1084,7 @@ def __init__(
-                    use_attn_tp_group=get_parallel().config.enable_dp_lm_head,
+                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37086 - [Config] Round 5.1: the published-side readers ask the bags, and a platform fact gets one address

- 链接: https://github.com/sgl-project/sglang/pull/37086
- 状态/时间: merged / 2026-08-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `7e751153eb59`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 148 个文件，+1585/-1114，可读 patch 7577 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +8/-3 (11 lines); hunks: -58,7 +58,13; -72,7 +78,6; symbols: DsV3MLA，涉及 `DsV3MLA`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +8/-3 (11 lines); hunks: -58,7 +58,13; -72,7 +78,6; symbols: DsV3MLA
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -58,7 +58,13 @@
-from sglang.srt.runtime_context import get_device, get_forward, get_parallel, get_stream
+from sglang.srt.runtime_context import (
+    get_device,
+    get_forward,
+    get_parallel,
+    get_platform,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +8/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37210 - [CI][RFC] Replace black-jupyter with ruff-format

- 链接: https://github.com/sgl-project/sglang/pull/37210
- 状态/时间: merged / 2026-09-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `28262c20df6f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1411 个文件，+7767/-8177，可读 patch 38144 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +12/-19 (31 lines); hunks: -164,7 +164,6 @@ def inner_func(; -233,7 +232,6 @@ def forward(self, hidden_states):; symbols: inner_func, BailingMLP, __init__, forward，涉及 `inner_func, BailingMLP, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +12/-19 (31 lines); hunks: -164,7 +164,6 @@ def inner_func(; -233,7 +232,6 @@ def forward(self, hidden_states):; symbols: inner_func, BailingMLP, __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -164,7 +164,6 @@ def inner_func(
@@ -233,7 +232,6 @@ def forward(self, hidden_states):
@@ -296,7 +294,9 @@ def __init__(
-            ), "score_function and correction_bias should be in 2 combination (softmax, None) or (sigmoid, not None)"
+            ), (
+                "score_function and correction_bias should be in 2 combination (softmax, None) or (sigmoid, not None)"
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +12/-19
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #37436 - [Test] Consolidate test cleanup and CI taxonomy (net -11.4K lines)

- 链接: https://github.com/sgl-project/sglang/pull/37436
- 状态/时间: merged / 2026-09-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `test/registered/e2e/models_large/test_ring_2_5_1t.py`；关联提交 `4d23a4fa6d06`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 199 个文件，+1186/-11813，可读 patch 14286 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `test/registered/e2e/models_large/test_ring_2_5_1t.py` renamed +0/-0 (0 lines)；`.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40 (80 lines); hunks: -119,17 +119,16 @@ jobs:; -192,13 +191,13 @@ jobs:；`python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides，涉及 `_minicpm_sala_overrides`；`python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2 (3 lines); hunks: -5,8 +5,7。
- 代码 diff 细节:
  - `test/registered/e2e/models_large/test_ring_2_5_1t.py` renamed +0/-0 (0 lines)
  - `.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40 (80 lines); hunks: -119,17 +119,16 @@ jobs:; -192,13 +191,13 @@ jobs:
  - `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2 (4 lines); hunks: -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any)...; symbols: _minicpm_sala_overrides
  - `python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2 (3 lines); hunks: -5,8 +5,7
  - `python/sglang/srt/server_args.py` modified +1/-2 (3 lines); hunks: -797,8 +797,7 @@ def m3_fp8_attn_gemm_enabled(args) -> bool:; symbols: m3_fp8_attn_gemm_enabled, _underscore_field_names
- 关键代码摘录:

```diff
diff -- .github/workflows/pr-test-multimodal-gen.yml
@@ -119,17 +119,16 @@ jobs:
-          CONTINUE_ON_ERROR_FLAG: ${{ inputs.continue_on_error == 'true' && '--continue-on-error' || '' }}
-          PARTITION_PLAN_JSON: ${{ needs.compute-diffusion-partitions.outputs.plan-1gpu }}
+          DIFFUSION_CONTINUE_ON_ERROR: ${{ inputs.continue_on_error }}
+          DIFFUSION_PARTITION_ID: ${{ matrix.part }}
+          DIFFUSION_TOTAL_PARTITIONS: ${{ needs.compute-diffusion-partitions.outputs['partition-count-1gpu'] }}
+          DIFFUSION_PARTITION_PLAN_JSON: ${{ needs.compute-diffusion-partitions.outputs.plan-1gpu }}
diff -- python/sglang/srt/arg_groups/model_overrides/minicpm.py
@@ -33,8 +33,8 @@ def _minicpm_sala_overrides(server_args: Any, hf_config: Any) -> dict:
-        # Literal keys keep the written-field set statically derivable; a loop
-        # variable hides it from the census in test_chain_read_ratchet.py.
+        # Keep the three backend decisions explicit so each resolved field is
+        # easy to review independently.
diff -- python/sglang/srt/arg_groups/model_overrides/__init__.py
@@ -5,8 +5,7 @@
-the order of the imports below. ``test_model_override_split.py`` forbids the
-overlap, which is why this list needs no particular order.
```

- 提取文件（未人工审阅）:
  - tests: `test/registered/e2e/models_large/test_ring_2_5_1t.py` renamed +0/-0
  - runtime: `.github/workflows/pr-test-multimodal-gen.yml` modified +40/-40; `python/sglang/srt/arg_groups/model_overrides/minicpm.py` modified +2/-2; `python/sglang/srt/arg_groups/model_overrides/__init__.py` modified +1/-2; `python/sglang/srt/server_args.py` modified +1/-2
- 验证与风险: 选中的变更文件包含测试 `test/registered/e2e/models_large/test_ring_2_5_1t.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #32114 - Delete cutlass_mla, non-Marlin GPTQ, AWQ AOT kernel, and Dual Chunk Flash Attention

- 链接: https://github.com/sgl-project/sglang/pull/32114
- 状态/时间: merged / 2026-09-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `c0b790cf7fe6`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 71 个文件，+48/-12654，可读 patch 13321 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1 (2 lines); hunks: -98,7 +98,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1 (2 lines); hunks: -98,7 +98,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -98,7 +98,7 @@
-    from sgl_kernel import awq_dequantize
+    from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40068 - Read process groups through the runtime context

- 链接: https://github.com/sgl-project/sglang/pull/40068
- 状态/时间: merged / 2026-09-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `afe71f4b9e9c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 165 个文件，+569/-608，可读 patch 4904 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3 (5 lines); hunks: -13,7 +13,6; -923,7 +922,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3 (5 lines); hunks: -13,7 +13,6; -923,7 +922,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -13,7 +13,6 @@
-    get_pp_group,
@@ -923,7 +922,7 @@ def __init__(
-        self.pp_group = get_pp_group()
+        self.pp_group = get_parallel().pp_group
@@ -1069,7 +1068,7 @@ def __init__(
-        self.pp_group = get_pp_group()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40868 - [Fix] Stop deferring the last layer's FFN all-reduce in five models

- 链接: https://github.com/sgl-project/sglang/pull/40868
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `e31cbc01a293`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 8 个文件，+217/-4，可读 patch 299 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-0 (1 lines); hunks: -835,6 +835,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-0 (1 lines); hunks: -835,6 +835,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -835,6 +835,7 @@ def __init__(
+            is_last_layer=(is_nextn or layer_id == config.num_hidden_layers - 1),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40871 - [Refactor] Move eleven more MoE models to LayerCommunicator.ffn_exit

- 链接: https://github.com/sgl-project/sglang/pull/40871
- 状态/时间: merged / 2026-09-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `ab0c31bd94f3`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 11 个文件，+30/-238，可读 patch 456 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-19 (21 lines); hunks: -59,7 +59,6; -884,25 +883,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-19 (21 lines); hunks: -59,7 +59,6; -884,25 +883,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -59,7 +59,6 @@
-    get_forward,
@@ -884,25 +883,9 @@ def forward(
-        fuse_mlp_allreduce = (
-            self.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(
-                forward_batch
-            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-19
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41079 - [Fix] Complete the deferred FFN all-reduce before a pipeline-parallel send

- 链接: https://github.com/sgl-project/sglang/pull/41079
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `928e683f948a`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 23 个文件，+285/-30，可读 patch 631 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-1 (7 lines); hunks: -18,7 +18,11; -1008,6 +1012,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-1 (7 lines); hunks: -18,7 +18,11; -1008,6 +1012,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -18,7 +18,11 @@
-from sglang.srt.layers.communicator import LayerCommunicator, LayerScatterModes
+from sglang.srt.layers.communicator import (
+    LayerCommunicator,
+    LayerScatterModes,
+    complete_deferred_allreduce,
+)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41081 - [Refactor] Pass each layer stack's output through a communicator exit

- 链接: https://github.com/sgl-project/sglang/pull/41081
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `5df1667077ab`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 33 个文件，+470/-210，可读 patch 1021 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-2 (6 lines); hunks: -21,7 +21,6; -1011,8 +1010,11 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-2 (6 lines); hunks: -21,7 +21,6; -1011,8 +1010,11 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -21,7 +21,6 @@
-    complete_deferred_allreduce,
@@ -1011,8 +1010,11 @@ def forward(
+        last_layer = self.layers[self.end_layer - 1]
+        hidden_states, residual = last_layer.layer_communicator.finish_layer_stack(
+            hidden_states, residual, forward_batch
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41097 - [Refactor] Share the MoE output all-reduce between models

- 链接: https://github.com/sgl-project/sglang/pull/41097
- 状态/时间: merged / 2026-09-24
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `62ae032c4601`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 21 个文件，+226/-171，可读 patch 810 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-8 (10 lines); hunks: -12,9 +12,6; -33,7 +30,7; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-8 (10 lines); hunks: -12,9 +12,6; -33,7 +30,7; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -12,9 +12,6 @@
-from sglang.srt.distributed import (
-    tensor_model_parallel_all_reduce,
-)
@@ -33,7 +30,7 @@
-from sglang.srt.layers.moe import should_skip_post_experts_all_reduce
+from sglang.srt.layers.moe import reduce_moe_output
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-8
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41194 - [Fix] Plan NextN / MTP draft layers as one-layer models and fix the Bailing V2 NextN draft

- 链接: https://github.com/sgl-project/sglang/pull/41194
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `1409f469be46`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 6 个文件，+91/-16，可读 patch 180 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -781,7 +781,7 @@ def __init__(; -815,7 +815,8 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -781,7 +781,7 @@ def __init__(; -815,7 +815,8 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -781,7 +781,7 @@ def __init__(
-        is_moe_layer = self._is_layer_sparse(config, self.layer_id)
+        is_moe_layer = self._is_layer_sparse(config, self.layer_id, is_nextn=is_nextn)
@@ -815,7 +815,8 @@ def __init__(
-            num_layers=config.num_hidden_layers,
+            # A NextN draft is a one-layer model.
+            num_layers=1 if is_nextn else config.num_hidden_layers,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41199 - [Refactor] Take a layer's last-layer fact from its scatter-mode plan

- 链接: https://github.com/sgl-project/sglang/pull/41199
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `26a3214cdae3`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+46/-57，可读 patch 419 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-1 (1 lines); hunks: -832,7 +832,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-1 (1 lines); hunks: -832,7 +832,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -832,7 +832,6 @@ def __init__(
-            is_last_layer=(is_nextn or layer_id == config.num_hidden_layers - 1),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41215 - [Test] Remove dead eval modules and point GSM8K/MMLU docs to sgl-eval

- 链接: https://github.com/sgl-project/sglang/pull/41215
- 状态/时间: merged / 2026-09-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`；关联提交 `f337f01b80db`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 80 个文件，+394/-2388，可读 patch 3592 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +10/-1 (11 lines); hunks: -250,9 +250,18 @@ sglang serve \；`python/sglang/srt/debug_utils/text_comparator.py` modified +1/-1 (2 lines); hunks: -9,7 +9,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +10/-1 (11 lines); hunks: -250,9 +250,18 @@ sglang serve \
  - `python/sglang/srt/debug_utils/text_comparator.py` modified +1/-1 (2 lines); hunks: -9,7 +9,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx
@@ -250,9 +250,18 @@ sglang serve \
-python3 benchmark/gsm8k/bench_sglang.py --temperature 1.2 --top-p 0.8 --max-new-tokens 32768 --num-questions 200 --tokenizer-path inclusionAI/Ring-2.5-1T --enable-thinking
+sgl-eval run gsm8k \
+  --base-url http://127.0.0.1:30000/v1 \
+  --num-examples 200 \
+  --num-threads 64 \
+  --temperature 1.2 \
diff -- python/sglang/srt/debug_utils/text_comparator.py
@@ -9,7 +9,7 @@
-* The output from `gsm8k/bench_sglang.py --raw-result-file FILE_NAME` (or mmlu)
+* Legacy benchmark JSONL with prompt_id, prompt, output, and correct fields
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +10/-1
  - runtime: `python/sglang/srt/debug_utils/text_comparator.py` modified +1/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/debug_utils/text_comparator.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41443 - [Refactor] Replace LayerScatterModes with LayerFacts and remove ScatterMode

- 链接: https://github.com/sgl-project/sglang/pull/41443
- 状态/时间: merged / 2026-09-27
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `81f27fb3a71d`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 49 个文件，+294/-471，可读 patch 2258 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-3 (6 lines); hunks: -17,7 +17,7; -813,7 +813,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-3 (6 lines); hunks: -17,7 +17,7; -813,7 +813,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -17,7 +17,7 @@
-    LayerScatterModes,
+    LayerFacts,
@@ -813,7 +813,7 @@ def __init__(
-        self.layer_scatter_modes = LayerScatterModes.init_new(
+        self.layer_facts = LayerFacts.init_new(
@@ -828,7 +828,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41548 - [Refactor] Centralize decoder output access

- 链接: https://github.com/sgl-project/sglang/pull/41548
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `6f72cc3b642c`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 52 个文件，+750/-298，可读 patch 2013 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -983,8 +983,9 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -983,8 +983,9 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -983,8 +983,9 @@ def forward(
-            hidden_states = pp_proxy_tensors["hidden_states"]
-            residual = pp_proxy_tensors["residual"]
+            hidden_states, residual = self.layers[
+                self.start_layer
+            ].layer_communicator.from_pp(pp_proxy_tensors)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41549 - [Refactor] Carry residual state across stage boundaries

- 链接: https://github.com/sgl-project/sglang/pull/41549
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `42f58b4da700`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+1599/-239，可读 patch 3840 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -19,6 +19,7; -980,12 +981,12 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -19,6 +19,7; -980,12 +981,12 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -19,6 +19,7 @@
+from sglang.srt.layers.communicator.residual import batch as residual_batch
@@ -980,12 +981,12 @@ def forward(
-            residual = None
+            residual = residual_batch.start(forward_batch)
-            ].layer_communicator.from_pp(pp_proxy_tensors)
+            ].layer_communicator.from_pp(pp_proxy_tensors, forward_batch)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41551 - [Refactor] Select reduction fusion at the consumer

- 链接: https://github.com/sgl-project/sglang/pull/41551
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `acffb0d20d4e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 44 个文件，+639/-396，可读 patch 2029 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-1 (5 lines); hunks: -1008,7 +1008,10 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-1 (5 lines); hunks: -1008,7 +1008,10 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -1008,7 +1008,10 @@ def forward(
-            hidden_states, residual, forward_batch
+            hidden_states,
+            residual,
+            forward_batch,
+            preserve_declared=not self.pp_group.is_last_rank,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41552 - [Refactor] Construct independent decoder stage boundaries

- 链接: https://github.com/sgl-project/sglang/pull/41552
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `49b5e76e4504`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 79 个文件，+5180/-2316，可读 patch 11521 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +37/-48 (85 lines); hunks: -16,8 +16,9; -814,26 +815,28 @@ def __init__(; symbols: __init__, _is_layer_sparse, forward, shared_moe_coefficient_loader，涉及 `__init__, _is_layer_sparse, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +37/-48 (85 lines); hunks: -16,8 +16,9; -814,26 +815,28 @@ def __init__(; symbols: __init__, _is_layer_sparse, forward, shared_moe_coefficient_loader
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -16,8 +16,9 @@
-    LayerCommunicator,
-    LayerFacts,
+    declare_attn,
+    declare_ffn,
+    make_stages,
@@ -814,26 +815,28 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +37/-48
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41554 - [Refactor] Retire the layer facade and simplify boundary internals

- 链接: https://github.com/sgl-project/sglang/pull/41554
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `701213c867a9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 101 个文件，+3076/-6027，可读 patch 13073 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -57,7 +57,7; -1007,7 +1007,7 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2 (4 lines); hunks: -57,7 +57,7; -1007,7 +1007,7 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -57,7 +57,7 @@
-from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA, DeepseekV2MLP, _is_hip
+from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA, DeepseekV2MLP
@@ -1007,7 +1007,7 @@ def forward(
-            hidden_states = residual_batch.finish(hidden_states, forward_batch)
+            hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41555 - [Refactor] Rename the module to layer_boundary

- 链接: https://github.com/sgl-project/sglang/pull/41555
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `de9f850b36db`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 124 个文件，+810/-803，可读 patch 4630 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +11/-11 (22 lines); hunks: -15,15 +15,15; -820,7 +820,7 @@ def __init__(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +11/-11 (22 lines); hunks: -15,15 +15,15; -820,7 +820,7 @@ def __init__(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -15,15 +15,15 @@
-from sglang.srt.layers.communicator import (
+from sglang.srt.layers.dp_attention import (
+    is_dp_attention_enabled,
+)
+from sglang.srt.layers.layer_boundary import (
-from sglang.srt.layers.communicator.residual import batch as residual_batch
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +11/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #40980 - [Fix] MoE: require TopK layer_id to ensure routed expert captures

- 链接: https://github.com/sgl-project/sglang/pull/40980
- 状态/时间: merged / 2026-09-29
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `3d4953839c39`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 23 个文件，+34/-2，可读 patch 267 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-0 (1 lines); hunks: -298,6 +298,7 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-0 (1 lines); hunks: -298,6 +298,7 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -298,6 +298,7 @@ def __init__(
+            layer_id=self.layer_id,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41750 - [Refactor] Rename layer boundary protocols, contracts and helpers

- 链接: https://github.com/sgl-project/sglang/pull/41750
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `01b5f572b7b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 109 个文件，+2240/-2243，可读 patch 11748 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-3 (8 lines); hunks: -830,11 +830,13 @@ def __init__(; -1010,7 +1012,7 @@ def forward(; symbols: __init__, forward，涉及 `__init__, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-3 (8 lines); hunks: -830,11 +830,13 @@ def __init__(; -1010,7 +1012,7 @@ def forward(; symbols: __init__, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -830,11 +830,13 @@ def __init__(
-                    next_sparse=is_next_layer_moe_layer,
+                    next_layer_sparse=is_next_layer_moe_layer,
-            previous=declare_ffn(sparse=is_previous_moe_layer, next_sparse=is_moe_layer)
+            previous=declare_ffn(
+                sparse=is_previous_moe_layer, next_layer_sparse=is_moe_layer
+            )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41812 - [Refactor] Drop model placement attributes and parameters nothing reads

- 链接: https://github.com/sgl-project/sglang/pull/41812
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `a09aedf1ca5e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 56 个文件，+1/-124，可读 patch 765 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-1 (1 lines); hunks: -246,7 +246,6 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-1 (1 lines); hunks: -246,7 +246,6 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -246,7 +246,6 @@ def __init__(
-        self.tp_rank = get_parallel().tp_rank
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +0/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #41816 - [Refactor] Add make_pp_layers so models stop handing their PP position down

- 链接: https://github.com/sgl-project/sglang/pull/41816
- 状态/时间: merged / 2026-09-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `e7f6a9931363`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 50 个文件，+183/-192，可读 patch 1334 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-4 (6 lines); hunks: -78,7 +78,7; -951,11 +951,9 @@ def layer_fn(idx, prefix):; symbols: layer_fn，涉及 `layer_fn`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-4 (6 lines); hunks: -78,7 +78,7; -951,11 +951,9 @@ def layer_fn(idx, prefix):; symbols: layer_fn
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -78,7 +78,7 @@
-    make_layers,
+    make_pp_layers,
@@ -951,11 +951,9 @@ def layer_fn(idx, prefix):
-        self.layers, self.start_layer, self.end_layer = make_layers(
+        self.layers, self.start_layer, self.end_layer = make_pp_layers(
-            pp_rank=self.pp_group.rank_in_group,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42301 - [Refactor] Let stage boundaries complete every stage-output sum

- 链接: https://github.com/sgl-project/sglang/pull/42301
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `b157d548bb3a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 63 个文件，+617/-524，可读 patch 2868 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -32,7 +32,6; -365,7 +364,6 @@ def forward(; symbols: forward, __init__，涉及 `forward, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -32,7 +32,6; -365,7 +364,6 @@ def forward(; symbols: forward, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -32,7 +32,6 @@
-from sglang.srt.layers.moe import reduce_moe_output
@@ -365,7 +364,6 @@ def forward(
-        final_hidden_states = reduce_moe_output(final_hidden_states)
@@ -671,6 +669,7 @@ def __init__(
+            reduce_results=False,
@@ -792,6 +791,7 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42312 - [Refactor] Drop the reduction-skip mechanisms stage boundaries no longer use

- 链接: https://github.com/sgl-project/sglang/pull/42312
- 状态/时间: merged / 2026-10-03
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `7be5e3473cdb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 73 个文件，+290/-429，可读 patch 1678 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3 (5 lines); hunks: -883,9 +883,8 @@ def forward(; symbols: forward，涉及 `forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3 (5 lines); hunks: -883,9 +883,8 @@ def forward(; symbols: forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -883,9 +883,8 @@ def forward(
-        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
-            hidden_states = self.mlp(hidden_states)
-        hidden_states = ffn_exit.finish(hidden_states)
+        hidden_states = self.mlp(hidden_states)
+        hidden_states = self.ffn_boundary.finish(hidden_states, forward_batch)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-3
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42481 - [Refactor] Build layer stacks in order with append_stages

- 链接: https://github.com/sgl-project/sglang/pull/42481
- 状态/时间: merged / 2026-10-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `1f299e9f2f34`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 96 个文件，+1848/-1293，可读 patch 5539 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-9 (11 lines); hunks: -19,9 +19,9; -783,7 +783,6 @@ def __init__(; symbols: __init__, _is_layer_sparse，涉及 `__init__, _is_layer_sparse`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-9 (11 lines); hunks: -19,9 +19,9; -783,7 +783,6 @@ def __init__(; symbols: __init__, _is_layer_sparse
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -19,9 +19,9 @@
+    append_stages,
-    make_stages,
@@ -783,7 +783,6 @@ def __init__(
-        is_previous_moe_layer = self._is_layer_sparse(config, self.layer_id - 1)
@@ -821,7 +820,7 @@ def __init__(
-        self.attn_boundary, self.ffn_boundary = make_stages(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-9
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42426 - [Refactor] Let linear layers select their parallel group

- 链接: https://github.com/sgl-project/sglang/pull/42426
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `4c5130ac5ab9`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 28 个文件，+832/-177，可读 patch 1816 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-6 (9 lines); hunks: -459,8 +459,7 @@ def __init__(; -473,17 +472,15 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-6 (9 lines); hunks: -459,8 +459,7 @@ def __init__(; -473,17 +472,15 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -459,8 +459,7 @@ def __init__(
-            tp_rank=self.tp_rank,
-            tp_size=self.tp_size,
+            parallel_group="attn_tp",
@@ -473,17 +472,15 @@ def __init__(
-            tp_rank=self.tp_rank,
-            tp_size=self.tp_size,
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-6
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #42589 - [Refactor] Load auxiliary and expert checkpoints using owner partitions

- 链接: https://github.com/sgl-project/sglang/pull/42589
- 状态/时间: merged / 2026-10-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `5e12831cec1c`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 17 个文件，+1025/-119，可读 patch 1445 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-5 (10 lines); hunks: -386,17 +386,17 @@ def __init__(; symbols: __init__, weight_loader，涉及 `__init__, weight_loader`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-5 (10 lines); hunks: -386,17 +386,17 @@ def __init__(; symbols: __init__, weight_loader
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -386,17 +386,17 @@ def __init__(
+        self.tp_size = get_parallel().attn_tp_size
+        self.tp_rank = get_parallel().attn_tp_rank
-    @staticmethod
+        self,
-        tp_size = get_parallel().attn_tp_size
-        tp_rank = get_parallel().attn_tp_rank
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +5/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #43460 - [Refactor] Declare every model's stages from a shared function and drop the meta-device neighbour build

- 链接: https://github.com/sgl-project/sglang/pull/43460
- 状态/时间: merged / 2026-10-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `234ccba7f625`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 65 个文件，+1404/-1072，可读 patch 4300 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +21/-14 (35 lines); hunks: -779,8 +779,7 @@ def __init__(; -818,22 +817,27 @@ def __init__(; symbols: __init__, stage_facts, _is_layer_sparse, layer_fn，涉及 `__init__, stage_facts, _is_layer_sparse`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +21/-14 (35 lines); hunks: -779,8 +779,7 @@ def __init__(; -818,22 +817,27 @@ def __init__(; symbols: __init__, stage_facts, _is_layer_sparse, layer_fn
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -779,8 +779,7 @@ def __init__(
-        is_moe_layer = self._is_layer_sparse(config, self.layer_id, is_nextn=is_nextn)
-        is_next_layer_moe_layer = self._is_layer_sparse(config, self.layer_id + 1)
+        attn, ffn = self.stage_facts(config, self.layer_id, is_nextn=is_nextn)
@@ -818,22 +817,27 @@ def __init__(
-            (
-                declare_attn(),
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +21/-14
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44690 - [Refactor] kernels/diffusion/tests: Prune dead code and fix tests that never ran

- 链接: https://github.com/sgl-project/sglang/pull/44690
- 状态/时间: merged / 2026-10-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `329072d99a7e`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 414 个文件，+3701/-26357，可读 patch 39414 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-1 (3 lines); hunks: -12,6 +12,7; -1159,7 +1160,7 @@ def post_load_weights(self, is_nextn=False, weight_names=N...; symbols: post_load_weights，涉及 `post_load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-1 (3 lines); hunks: -12,6 +12,7; -1159,7 +1160,7 @@ def post_load_weights(self, is_nextn=False, weight_names=N...; symbols: post_load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -12,6 +12,7 @@
+from sglang.srt.environ import envs
@@ -1159,7 +1160,7 @@ def post_load_weights(self, is_nextn=False, weight_names=None):
-                            and get_bool_env_var("SGL_USE_DEEPGEMM_BMM", "false")
+                            and envs.SGLANG_USE_DEEPGEMM_BMM.get()
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #44993 - [Refactor] moe: Derive layer contracts from the selected quant method

- 链接: https://github.com/sgl-project/sglang/pull/44993
- 状态/时间: merged / 2026-10-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `4f8f06faf3ac`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 95 个文件，+2599/-372，可读 patch 4583 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +17/-11 (28 lines); hunks: -97,17 +97,6; -318,6 +307,10 @@ def __init__(; symbols: __init__, post_load_weights，涉及 `__init__, post_load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +17/-11 (28 lines); hunks: -97,17 +97,6; -318,6 +307,10 @@ def __init__(; symbols: __init__, post_load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -97,17 +97,6 @@
-if _is_cuda:
-    from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize
-elif _is_cpu and _is_cpu_amx_available:
-    pass
-elif _is_hip:
-    from sglang.kernels.ops.quantization.awq_triton import (
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +17/-11
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45662 - [Fix] bailing: Renormalize top-k routing weights by default for Ling-2.5/2.6

- 链接: https://github.com/sgl-project/sglang/pull/45662
- 状态/时间: merged / 2026-10-21
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `aa5880e2b8f7`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 1 个文件，+3/-1，可读 patch 11 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-1 (4 lines); hunks: -237,7 +237,9 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-1 (4 lines); hunks: -237,7 +237,9 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -237,7 +237,9 @@ def __init__(
-        self.norm_expert_prob = getattr(config, "norm_topk_prob", False)
+        # The reference modeling always renormalizes the top-k weights, and the
+        # Ling-2.5/2.6 configs carry no norm_topk_prob key.
+        self.norm_expert_prob = getattr(config, "norm_topk_prob", True)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #45917 - [Fix] moe: Preserve CUTLASS routing metadata and execution budgets

- 链接: https://github.com/sgl-project/sglang/pull/45917
- 状态/时间: merged / 2026-10-23
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `ac3db731b3f9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 32 个文件，+3220/-205，可读 patch 4184 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-1 (5 lines); hunks: -312,7 +312,10 @@ def __init__(; symbols: __init__，涉及 `__init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-1 (5 lines); hunks: -312,7 +312,10 @@ def __init__(; symbols: __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -312,7 +312,10 @@ def __init__(
-        self.topk.bind_runner_backend(self.experts.runner_backend)
+        self.topk.bind_runner_backend(
+            self.experts.runner_backend,
+            routing_method_type=self.experts.routing_method_type,
+        )
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #38719 - [Fix] moe: Preserve FP32 router precision across model gates

- 链接: https://github.com/sgl-project/sglang/pull/38719
- 状态/时间: merged / 2026-11-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `c35f89fc9a26`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 5 个文件，+8/-22，可读 patch 73 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-4 (5 lines); hunks: -214,10 +214,7 @@ def __init__(; symbols: __init__, forward, BailingMoE，涉及 `__init__, forward, BailingMoE`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-4 (5 lines); hunks: -214,10 +214,7 @@ def __init__(; symbols: __init__, forward, BailingMoE
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -214,10 +214,7 @@ def __init__(
-        logits = F.linear(hidden_states.to(self.weight.dtype), self.weight, None).to(
-            hidden_states.dtype
-        )
-        return logits
+        return F.linear(hidden_states.to(self.weight.dtype), self.weight, None)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +1/-4
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48781 - [Refactor] utils: Split `common.py` into topic modules and owner packages

- 链接: https://github.com/sgl-project/sglang/pull/48781
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `6b13469f91d6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 586 个文件，+6036/-5598，可读 patch 13352 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-5 (9 lines); hunks: -50,6 +50,8; -58,7 +60,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-5 (9 lines); hunks: -50,6 +50,8; -58,7 +60,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -50,6 +50,8 @@
+from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.layer_list import make_pp_layers
@@ -58,7 +60,7 @@
-from sglang.srt.models.utils import WeightsMapper
+from sglang.srt.models.utils import WeightsMapper, bind_or_assign
@@ -67,8 +69,6 @@
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +4/-5
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48399 - [Refactor] env: Dispatch on the GPU architecture instead of env vars that restate it

- 链接: https://github.com/sgl-project/sglang/pull/48399
- 状态/时间: merged / 2026-11-06
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `27bc1a0615b6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 111 个文件，+494/-717，可读 patch 3440 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-1 (3 lines); hunks: -9,6 +9,7; -1166,7 +1167,7 @@ def post_load_weights(self, is_nextn=False, weight_names=N...; symbols: post_load_weights，涉及 `post_load_weights`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-1 (3 lines); hunks: -9,6 +9,7; -1166,7 +1167,7 @@ def post_load_weights(self, is_nextn=False, weight_names=N...; symbols: post_load_weights
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -9,6 +9,7 @@
+from sglang.kernels.arch import current_arch
@@ -1166,7 +1167,7 @@ def post_load_weights(self, is_nextn=False, weight_names=None):
-                            and not deep_gemm_wrapper.DEEPGEMM_BLACKWELL
+                            and current_arch().is_sm(9)
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #48629 - [Perf] models: use fused apply_qk_norm in Exaone, HunYuan-V3, AfMoE, and BailingMoE

- 链接: https://github.com/sgl-project/sglang/pull/48629
- 状态/时间: merged / 2026-11-13
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `822e3e2dd1bb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 6 个文件，+64/-57，可读 patch 295 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +12/-13 (25 lines); hunks: -61,7 +61,7; -616,9 +616,11 @@ def __init__(; symbols: __init__, _apply_qk_norm, forward，涉及 `__init__, _apply_qk_norm, forward`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +12/-13 (25 lines); hunks: -61,7 +61,7; -616,9 +616,11 @@ def __init__(; symbols: __init__, _apply_qk_norm, forward
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -61,7 +61,7 @@
-from sglang.srt.models.utils import WeightsMapper, bind_or_assign
+from sglang.srt.models.utils import WeightsMapper, apply_qk_norm, bind_or_assign
@@ -616,9 +616,11 @@ def __init__(
+        alt_stream: Optional[torch.cuda.Stream] = None,
+        self.alt_stream = alt_stream
@@ -690,17 +692,6 @@ def __init__(
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +12/-13
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50823 - [Feat] xpu: Consolidate simple XPU enablements

- 链接: https://github.com/sgl-project/sglang/pull/50823
- 状态/时间: merged / 2026-11-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `2510a8b7bc21`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 12 个文件，+254/-21，可读 patch 450 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-1 (4 lines); hunks: -79,12 +79,14; -107,7 +109,7; symbols: DsV3MLA, __init__，涉及 `DsV3MLA, __init__`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-1 (4 lines); hunks: -79,12 +79,14; -107,7 +109,7; symbols: DsV3MLA, __init__
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -79,12 +79,14 @@
+    is_xpu,
+_is_xpu = is_xpu()
@@ -107,7 +109,7 @@
-        if kwargs["rope_scaling"]:
+        if kwargs["rope_scaling"] and not _is_xpu:
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-1
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #50804 - [Refactor] models: Fix silent failures and prune dead code in srt models and layers (2/4)

- 链接: https://github.com/sgl-project/sglang/pull/50804
- 状态/时间: merged / 2026-11-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `b1ef3a60797a`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 311 个文件，+3324/-5988，可读 patch 15825 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +23/-116 (139 lines); hunks: -2,7 +2,7; -60,50 +60,30; symbols: DsV3MLA, __init__, is_linear_layer, is_pp_missing_parameter，涉及 `DsV3MLA, __init__, is_linear_layer`；`test/registered/unit/models/test_bailing_moe_linear.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: _EmbeddingOnlyModel, __init__, TestBailingMoELinearTiedLMHead, setUp，涉及 `_EmbeddingOnlyModel, __init__, TestBailingMoELinearTiedLMHead`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +23/-116 (139 lines); hunks: -2,7 +2,7; -60,50 +60,30; symbols: DsV3MLA, __init__, is_linear_layer, is_pp_missing_parameter
  - `test/registered/unit/models/test_bailing_moe_linear.py` added +83/-0 (83 lines); hunks: -0,0 +1,83; symbols: _EmbeddingOnlyModel, __init__, TestBailingMoELinearTiedLMHead, setUp
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -2,7 +2,7 @@
-from typing import Callable, Iterable, Optional, Set, Tuple, Union
+from typing import Iterable, Optional, Set, Tuple, Union
@@ -60,50 +60,30 @@
+from sglang.srt.models.bailing_moe import BailingMoEGate
-    get_platform,
-    get_bool_env_var,
diff -- test/registered/unit/models/test_bailing_moe_linear.py
@@ -0,0 +1,83 @@
+"""Unit tests for srt/models/bailing_moe_linear.py."""
+import unittest
+from types import SimpleNamespace
+from unittest.mock import patch
+import torch
+from torch import nn
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +23/-116
  - tests: `test/registered/unit/models/test_bailing_moe_linear.py` added +83/-0
- 验证与风险: 选中的变更文件包含测试 `test/registered/unit/models/test_bailing_moe_linear.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #52304 - [Fix] awq: Match modules_to_not_convert against a fused layer's shards

- 链接: https://github.com/sgl-project/sglang/pull/52304
- 状态/时间: merged / 2026-11-28
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `1840464670c9`
- 提取的 diff 范围（不是人工审计）: GitHub GraphQL 文件列表与上游统一 diff 返回 10 个文件，+580/-19，可读 patch 760 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-0 (2 lines); hunks: -916,6 +916,8 @@ class BailingMoELinearForCausalLM(nn.Module):; symbols: BailingMoELinearForCausalLM，涉及 `BailingMoELinearForCausalLM`。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-0 (2 lines); hunks: -916,6 +916,8 @@ class BailingMoELinearForCausalLM(nn.Module):; symbols: BailingMoELinearForCausalLM
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -916,6 +916,8 @@ class BailingMoELinearForCausalLM(nn.Module):
+        # Both attention variants load qkv_proj from one query_key_value.
+        "attention.qkv_proj": ["attention.query_key_value"],
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +2/-0
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #54271 - [Doc] cookbook: Browse models by modality and use case from page tags

- 链接: https://github.com/sgl-project/sglang/pull/54271
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`；关联提交 `ae39f65932c2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 210 个文件，+1404/-215，可读 patch 3140 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7。
- 代码 diff 细节:
  - `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +1/-0 (1 lines); hunks: -2,6 +2,7
- 关键代码摘录:

```diff
diff -- docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx
@@ -2,6 +2,7 @@
+modalities: [text]
```

- 提取文件（未人工审阅）:
  - docs: `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +1/-0
- 验证与风险: 该 PR 主要落在文档/示例 `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`；验证重点是文档命令仍能映射到当前 CLI 参数和模型仓库名。

### PR #55842 - [Refactor] layers: Move shared helpers out of model modules to their owners

- 链接: https://github.com/sgl-project/sglang/pull/55842
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `a64280166190`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 57 个文件，+854/-1102，可读 patch 2985 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -37,6 +37,7; -51,7 +52,7。
- 代码 diff 细节:
  - `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2 (5 lines); hunks: -37,6 +37,7; -51,7 +52,7
- 关键代码摘录:

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -37,6 +37,7 @@
+from sglang.srt.layers.qk_norm import apply_qk_norm
@@ -51,7 +52,7 @@
-from sglang.srt.layers.utils.common import add_prefix
+from sglang.srt.layers.utils.common import add_prefix, bind_or_assign
@@ -62,7 +63,7 @@
-from sglang.srt.models.utils import WeightsMapper, apply_qk_norm, bind_or_assign
```

- 提取文件（未人工审阅）:
  - runtime: `python/sglang/srt/models/bailing_moe_linear.py` modified +3/-2
- 验证与风险: runtime 路径改动集中在 `python/sglang/srt/models/bailing_moe_linear.py`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

### PR #56084 - [Refactor] model_loader: Move WeightsMapper and AutoWeightsLoader out of models/utils.py

- 状态/时间: merged / 2026-12-07T22:50:30Z

加载器与模型实现以前通过 models 包取得权重名映射和自动加载器，现在统一从 model_loader.auto_loader 引入。应同时检查模块导入与使用重映射名称的权重加载。此次迁移本身不能用来估计服务速度变化。

`from sglang.srt.model_loader.auto_loader import WeightsMapper` · [改动源码: `python/sglang/srt/layers/quantization/base_config.py`](https://github.com/sgl-project/sglang/blob/ff9b508f36b3d6ab5a26ec63e902e2a2389325a5/python/sglang/srt/layers/quantization/base_config.py) · [完整补丁 1,231 行，42 个文件，+290/−286](https://github.com/sgl-project/sglang/pull/56084/files)

### PR #57938 - [Doc] cookbook: Link recipe and directory tags to matching models

- 链接: https://github.com/sgl-project/sglang/pull/57938
- 状态/时间: merged / 2026-12-14
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`；关联提交 `3babbdb3af84`
- 自动提取（不是人工审计）: GitHub files API，198 个文件，+956/-577，可读补丁 3352 行。

- `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +3/-0 (3 lines); hunks: -3,8 +3,11 @@ title: Ring-2.5-1T

```diff
diff -- docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx
@@ -3,8 +3,11 @@ title: Ring-2.5-1T
+capabilities: [moe, reasoning, tool-calling]
+<div className="not-prose sgc-recipe-tags"><a href="/cookbook/browse/by-modality#text">Text</a><a href="/cookbook/browse/by-modality?tag=moe">MoE</a><a href="/cookbook/browse/by-m
```

### PR #58989 - [Doc] cookbook: Deprecate legacy pickers, polish HIG layout, and clean website copy

- 链接: https://github.com/sgl-project/sglang/pull/58989
- 状态/时间: merged / 2026-12-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`, `docs/src/snippets/configs/inclusionAI/ring-25-1t.jsx`；关联提交 `6db9b2958649`
- 自动提取（不是人工审计）: GitHub files API，268 个文件，+17824/-17086，可读补丁 38126 行。

- `docs/src/snippets/configs/inclusionAI/ring-25-1t.jsx` added +285/-0 (285 lines); hunks: -0,0 +1,285
- `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +3/-2 (5 lines); hunks: -52,9 +52,10 @@ This section provides deployment configurations optimized for...

```diff
diff -- docs/src/snippets/configs/inclusionAI/ring-25-1t.jsx
@@ -0,0 +1,285 @@
+// Migrated from legacy ring-25-1t-deployment.jsx to unified <Deployment /> config.
+export const config = (() => {
+  // Config mirrors sgl-cookbook src/components/autoregressive/Ring25ConfigGenerator/index.js.
+  //
+  // GPU requirements:
+  //   H200 / B200 / B300 / GB200 / GB300 / MI355X: single-node (tp per platform)
diff -- docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx
@@ -52,9 +52,10 @@ This section provides deployment configurations optimized for different hardware
-import { Ring251TDeployment } from '/src/snippets/autoregressive/ring-25-1t-deployment.jsx'
+import { Deployment } from "/src/snippets/_deployment.jsx";
+import { config } from "/src/snippets/configs/inclusionAI/ring-25-1t.jsx";
-<Ring251TDeployment />
+<Deployment config={config} />
```

### PR #59086 - [Refactor] kernels: Share SM120 MLA dispatch and speculative verification setup

- 链接: https://github.com/sgl-project/sglang/pull/59086
- 状态/时间: merged / 2026-12-20
- 反查来源: `git log --name-only -- <model-files>` 反查到 `python/sglang/srt/models/bailing_moe_linear.py`；关联提交 `38aa6c343b0e`
- 自动提取（不是人工审计）: GitHub files API，331 个文件，+7634/-15000，可读补丁 36306 行。

- `python/sglang/srt/models/bailing_moe_linear.py` modified +6/-76 (82 lines); hunks: -63,6 +63,10; -179,28 +183,7 @@ def __init__(; symbols: __init__

```diff
diff -- python/sglang/srt/models/bailing_moe_linear.py
@@ -63,6 +63,10 @@
+from sglang.srt.models.bailing_moe_common import (
+    init_bailing_attention,
+    init_bailing_gate,
+)
@@ -179,28 +183,7 @@ def __init__(
-        self.num_expert_group = getattr(config, "n_group", 0)
```

### PR #61350 - [Doc] docs: Unify Cookbook overviews, refine modals, tables, and HIG

- 链接: https://github.com/sgl-project/sglang/pull/61350
- 状态/时间: merged / 2026-12-25
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx`；关联提交 `d9a2c2366552`
- 自动提取（不是人工审计）: GitHub files API，144 个文件，+4467/-1972，可读补丁 3540 行。

- `docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx` modified +2/-3 (5 lines); hunks: -127,8 +127,7 @@ for chunk in response:; -180,7 +179,7 @@ Alternatively, using the fraction:

```diff
diff -- docs/cookbook/autoregressive/InclusionAI/Ring-2.5-1T.mdx
@@ -127,8 +127,7 @@ for chunk in response:
-<details>
-<summary>Output Example</summary>
+<Accordion title="Output Example">
@@ -180,7 +179,7 @@ Alternatively, using the fraction:
-</details>
+</Accordion>
```

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
