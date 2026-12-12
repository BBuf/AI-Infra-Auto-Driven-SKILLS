# TensorRT-LLM Mistral Large 4 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/source/deployment-guide/deployment-guide-for-mistral-large-4-on-trtllm.md` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/configs/mistral_large4.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/common.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/draft.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_ds_mla_sparse_decode_kernel.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693), [#23408](https://github.com/NVIDIA/TensorRT-LLM/pull/23408) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_indexer_k_cache_update_kernel.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_indexer_q_side_fused_kernel.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_lamport.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_radix_topk_decode.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tep/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tep/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tep/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/weights.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/activation/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/activation/gelu_erf.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/activation/tanh_softcap.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/convert_req_index_to_global.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/cute_dsl_ds_mla_sparse_decode.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/cute_dsl_fp8_paged_mqa_logits.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/cute_dsl_gvr_topk_prefill.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/cute_dsl_indexer_k_cache_update.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/cute_dsl_indexer_q_side_fused.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/cute_dsl_radix_topk_decode.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/ds_mla_dequant_gather.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/ds_mla_rope_append.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/flash_mla_sparse_decode.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/flash_mla_sparse_prefill.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/fp8_mqa_logits.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/indexer_k_cache_gather_op.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/indexer_topk_decode.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/ssmax_indexer_q_side_fused.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/ssmax_scaling.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/ssmax_scaling_fused_q.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/attention/triton_fp8_mqa_logits.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/cache/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/cache/cache_manager.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/comm/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/comm/cute_dsl_allreduce_add_rmsnorm.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/gemm/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/gemm/cute_dsl_fp8_block_scale_linear.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/gemm/cute_dsl_fused_fp8_block_scale_linear.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/gemm/fp8_prequantized_swap_ab_gemm.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/gemm/low_m_cublas_mm.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/moe/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/moe/renorm_moe_routing_op.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/norm/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/norm/layer_norm.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/quantization/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/quantization/fp8_quantize_1x128_packed_ue8m0.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/vision/__init__.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/ops/vision/pixtral_rope_2d.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/routing.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/vision.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weight_table.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weights_dep.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weights_tep.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/weights_tp.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| `tensorrt_llm/llmapi/reasoning/mistral_large_4.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
| ... | 88 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8)（2026-12-12）
- git 追溯 PR 数: 7
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 7
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) | merged | [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` |
| 2026-12-07 | [#23408](https://github.com/NVIDIA/TensorRT-LLM/pull/23408) | merged | [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py` |
| 2026-12-08 | [#23373](https://github.com/NVIDIA/TensorRT-LLM/pull/23373) | merged | [None][test] Fix Mistral Large 4 GB300 perf-sanity wiring and add AgentX Pareto cases | `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` |
| 2026-12-09 | [#23379](https://github.com/NVIDIA/TensorRT-LLM/pull/23379) | merged | [None][refactor] Complete llmapi/engine_client and executor layering file moves | `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`, `tensorrt_llm/executor/result.py`, `tensorrt_llm/llmapi/engine_client/result.py` |
| 2026-12-10 | [#23124](https://github.com/NVIDIA/TensorRT-LLM/pull/23124) | merged | [None][perf] Shorten decode CUDA graph capture at startup | `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` |
| 2026-12-10 | [#23628](https://github.com/NVIDIA/TensorRT-LLM/pull/23628) | merged | [TRTLLM-18614][feat] Add GenerationExecutorGrpcProxy as a gRPC peer of the ZMQ executor proxy | `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`, `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` |
| 2026-12-11 | [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263) | merged | [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107) | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` |

## 逐 PR diff 审计卡

### PR #21693 - [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21693
- 状态/时间: merged / 2026-12-04
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-mistral-large-4-on-trtllm.md`, `tensorrt_llm/_torch/configs/mistral_large4.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/common.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/draft.py` 等 165 个文件；关联提交 `55e235f0637b`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 246 个文件，+49538/-156，可读 patch 46432 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0 (4751 lines)；`tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0 (1779 lines); hunks: -0,0 +1,1779; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2，涉及 `_prefill_logits_budget, _step_common, _layer_views`；`tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0 (1759 lines); hunks: -0,0 +1,1759; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2，涉及 `_prefill_logits_budget, _step_common, _layer_views`；`tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0 (1719 lines); hunks: -0,0 +1,1719; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state，涉及 `_layer_views, MistralLarge4TpModelingV2, __init__`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0 (4751 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0 (1779 lines); hunks: -0,0 +1,1779; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0 (1759 lines); hunks: -0,0 +1,1759; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0 (1719 lines); hunks: -0,0 +1,1719; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` added +1674/-0 (1674 lines); hunks: -0,0 +1,1674; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py
@@ -0,0 +1,1779 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: mistral-large-4-nvfp4 / sm_103 / dep, native text and image inference.
+72 layers, hidden 6144, 64 query heads. Attention is MLA without a q-LoRA (`wq` straight to
+64 x 128), a 512-wide latent plus a 64-wide rope key, and DeepSeek Sparse Attention: an
+indexer on the 44 `index_sharing == 'full'` layers selects 2048 positions per query row and
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py
@@ -0,0 +1,1759 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""ModelingV2 target: mistral-large-4-nvfp4 / sm_107 / dep, native text and image inference.
+72 layers, hidden 6144, 64 query heads. Attention is MLA without a q-LoRA (`wq` straight to
+64 x 128), a 512-wide latent plus a 64-wide rope key, and DeepSeek Sparse Attention: an
+indexer on the 44 `index_sharing == 'full'` layers selects 2048 positions per query row and
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py
@@ -0,0 +1,1719 @@
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` added +1674/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/modeling.py` added +1669/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py` added +1353/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23408 - [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports

- 状态/时间: merged / 2026-12-07T08:53:39Z

Mistral Large 4 的融合 FP8 量化/GEMV 文件仍从旧包加载 Blackwell PTX 工具。两处导入改为迁移后的 kernels 包。应先导入目标模块并构建 Blackwell 特化，再核验 GEMV 数值。

`from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import mma_sync` · [改动源码: `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/47be4fd2ea4bd7c271560d613c42e7f7b4940d87/tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py) · [完整补丁 15 行，1 个文件，+2/−2](https://github.com/NVIDIA/TensorRT-LLM/pull/23408/files)

### PR #23373 - [None][test] Fix Mistral Large 4 GB300 perf-sanity wiring and add AgentX Pareto cases

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23373
- 状态/时间: merged / 2026-12-08
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` 等 6 个文件；关联提交 `fbf13a49fe09`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 9 个文件，+416/-3，可读 patch 497 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138；`tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138；`tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0 (65 lines); hunks: -0,0 +1,65；`tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138
  - `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0 (65 lines); hunks: -0,0 +1,65
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml
@@ -0,0 +1,138 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Mistral Large 4 NVFP4 (MistralLarge4ForCausalLM) on GB300, AgentX agentic
+# trace-replay benchmark — high-concurrency peak-throughput Pareto frontier point
+# (`a_2p1d_c360a` from final_bd54aa6bb3_x90):
+#   - 2P1D: 2 x DEP4 ctx (2 nodes, 8 GPUs) + 1 x DEP8 gen (2 nodes, 8 GPUs) = 16 GPUs,
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml
@@ -0,0 +1,138 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+# Mistral Large 4 NVFP4 (MistralLarge4ForCausalLM) on GB300, AgentX agentic
+# trace-replay benchmark — medium-concurrency Pareto frontier point
+# (`b_dep4_2xtp4_c64` from final_bd54aa6bb3_x90):
+#   - 1P2D: 1 x DEP4 ctx (1 node, 4 GPUs) + 2 x TP4 gen (2 nodes, 8 GPUs) = 12 GPUs,
diff -- tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml
@@ -0,0 +1,65 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` renamed +1/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23379 - [None][refactor] Complete llmapi/engine_client and executor layering file moves

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23379
- 状态/时间: merged / 2026-12-09
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`；关联提交 `b2ae439b0d05`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 177 个文件，+7212/-6233，可读 patch 16231 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1 (2 lines); hunks: -29,11 +29,11；`tensorrt_llm/executor/result.py` modified +52/-1500 (1552 lines); hunks: -1,1516 +1,68; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__，涉及 `_SpecDecCounters, CompletionOutput, __getstate__`；`tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__，涉及 `_SpecDecCounters, CompletionOutput, __getstate__`；`tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414 (1477 lines); hunks: -1,1418 +1,67; symbols: _is_forwarded_env, MPINodeState, task, is_initialized，涉及 `_is_forwarded_env, MPINodeState, task`。
- 代码 diff 细节:
  - `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1 (2 lines); hunks: -29,11 +29,11
  - `tensorrt_llm/executor/result.py` modified +52/-1500 (1552 lines); hunks: -1,1516 +1,68; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__
  - `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__
  - `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414 (1477 lines); hunks: -1,1418 +1,67; symbols: _is_forwarded_env, MPINodeState, task, is_initialized
  - `tensorrt_llm/executor/mpi_session.py` added +1418/-0 (1418 lines); hunks: -0,0 +1,1418; symbols: _is_forwarded_env, MPINodeState, task, is_initialized
- 关键代码摘录:

```diff
diff -- tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py
@@ -29,11 +29,11 @@
+from tensorrt_llm.executor.mpi_session import get_mpi_world_size, split_mpi_env
-from tensorrt_llm.llmapi.mpi_session import get_mpi_world_size, split_mpi_env
diff -- tensorrt_llm/executor/result.py
@@ -1,1516 +1,68 @@
-import asyncio
-import dataclasses
-import json
-import math
-import time
-import traceback
diff -- tensorrt_llm/llmapi/engine_client/result.py
@@ -0,0 +1,1517 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+import asyncio
+import dataclasses
```

- 提取文件（未人工审阅）:
  - tests: `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1
  - runtime: `tensorrt_llm/executor/result.py` modified +52/-1500; `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0; `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414; `tensorrt_llm/executor/mpi_session.py` added +1418/-0; `tensorrt_llm/llmapi/engine_client/ray_executor.py` added +1019/-0; `tensorrt_llm/executor/ray/executor.py` modified +13/-995
- 验证与风险: 选中的变更文件包含测试 `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23124 - [None][perf] Shorten decode CUDA graph capture at startup

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23124
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`；关联提交 `ef6f0449afa5`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 86 个文件，+2174/-195，可读 patch 3601 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1 (2 lines); hunks: -14,7 +14,7 @@ hardware:；`tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:；`tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:；`tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4 (49 lines); hunks: -38,6 +38,7; -203,7 +204,8; symbols: _build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks, _layer_attention，涉及 `_build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks`。
- 代码 diff 细节:
  - `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1 (2 lines); hunks: -14,7 +14,7 @@ hardware:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4 (49 lines); hunks: -38,6 +38,7; -203,7 +204,8; symbols: _build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks, _layer_attention
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py` modified +33/-2 (35 lines); hunks: -5647,8 +5647,8 @@ class K3DSparkWorker(SpecWorkerBase):; -6653,6 +6653,37 @@ def _seed_generation_slot(self, slot: int, position: int,...; symbols: K3DSparkWorker, __init__, _seed_generation_slot, _reseed_warmup_generation_slots
- 关键代码摘录:

```diff
diff -- tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml
@@ -14,7 +14,7 @@ hardware:
-  server_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772
+  server_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772 TLLM_CUDA_GRAPH_SKIP_CAPTURE_PASS_EAGE
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml
@@ -40,7 +40,7 @@ environment:
-  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772
+  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772 TLLM_CUDA_GRAPH_S
diff -- tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml
@@ -40,7 +40,7 @@ environment:
-  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772
+  worker_env_var: TLLM_LOG_LEVEL=INFO TRTLLM_SERVER_DISABLE_GC=1 TRTLLM_WORKER_DISABLE_GC=1 ENROOT_ALLOW_DEV=yes TLLM_SPEC_DECODE_FORCE_NUM_ACCEPTED_TOKENS=1.772 TLLM_CUDA_GRAPH_S
diff -- tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py
@@ -38,6 +38,7 @@
+from tensorrt_llm._torch.attention.backends.sparse.dsa.indexer import IndexerPrefillChunkMetadata
@@ -203,7 +204,8 @@
-    per-row KV windows."""
+    per-row KV windows, and the indexer's prefill chunks."""
```

- 提取文件（未人工审阅）:
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py` modified +33/-2; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py` modified +31/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py` modified +10/-0
- 验证与风险: 选中的变更文件包含测试 `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23628 - [TRTLLM-18614][feat] Add GenerationExecutorGrpcProxy as a gRPC peer of the ZMQ executor proxy

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23628
- 状态/时间: merged / 2026-12-10
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`；关联提交 `48b814138dcb`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 19 个文件，+5834/-91，可读 patch 3821 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1 (4 lines); hunks: -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mis...; symbols: test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4，涉及 `test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4`；`tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0 (1 lines); hunks: -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):; symbols: _llm，涉及 `_llm`；`tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0 (2608 lines)；`tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1 (128 lines); hunks: -49,6 +49,18; -196,7 +208,13 @@ async def __anext__(self) -> DecodedRow:; symbols: _retry_scope_for_phase, __anext__, SessionClient, __init__，涉及 `_retry_scope_for_phase, __anext__, SessionClient`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1 (4 lines); hunks: -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mis...; symbols: test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0 (1 lines); hunks: -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):; symbols: _llm
  - `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0 (2608 lines)
  - `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1 (128 lines); hunks: -49,6 +49,18; -196,7 +208,13 @@ async def __anext__(self) -> DecodedRow:; symbols: _retry_scope_for_phase, __anext__, SessionClient, __init__
  - `tensorrt_llm/llmapi/engine_client/zmq_wire.py` modified +104/-24 (128 lines); hunks: -26,7 +26,7; -64,6 +64,23; symbols: proxy_decode_raw_frame, finalize_step_responses, _finalize_group
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py
@@ -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4(
-    llm_module.BaseLLM._try_load_hf_model_config(SimpleNamespace(args=args))
+    llm_module.BaseLLM._try_load_hf_model_config(
+        SimpleNamespace(args=args, _hf_model_dir=None, _is_remote_engine_frontend=False)
+    )
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py
@@ -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):
+        _is_remote_engine_frontend=False,
diff -- tensorrt_llm/llmapi/engine_client/grpc/session.py
@@ -49,6 +49,18 @@
+_KNOWN_FINISH_REASONS: frozenset[int] = frozenset(
+    {
+        int(pb.common_pb2.FINISH_REASON_NOT_FINISHED),
+        int(pb.common_pb2.FINISH_REASON_END_ID),
+        int(pb.common_pb2.FINISH_REASON_STOP_SEQUENCE),
+        int(pb.common_pb2.FINISH_REASON_LENGTH),
diff -- tensorrt_llm/llmapi/engine_client/zmq_wire.py
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1; `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0
  - runtime: `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0; `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1; `tensorrt_llm/llmapi/engine_client/zmq_wire.py` modified +104/-24; `tensorrt_llm/llmapi/llm.py` modified +97/-16; `tensorrt_llm/llmapi/engine_client/executor.py` modified +95/-15; `tensorrt_llm/llmapi/engine_client/grpc/request_mapper.py` modified +63/-9
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22263 - [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107)

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22263
- 状态/时间: merged / 2026-12-11
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`；关联提交 `cd49dcbf4497`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 261 个文件，+15449/-9287，可读 patch 31396 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9 (11 lines); hunks: -41,14 +41,8 @@ def prebuild(; -58,8 +52,7 @@ def prebuild(; symbols: prebuild，涉及 `prebuild`；`tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1 (10 lines); hunks: -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):; symbols: sample，涉及 `sample`；`tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0 (2 lines); hunks: -55,7 +55,9 @@ def _sample_block_draft_tokens(; symbols: _sample_block_draft_tokens，涉及 `_sample_block_draft_tokens`。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9 (11 lines); hunks: -41,14 +41,8 @@ def prebuild(; -58,8 +52,7 @@ def prebuild(; symbols: prebuild
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1 (10 lines); hunks: -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):; symbols: sample
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0 (2 lines); hunks: -55,7 +55,9 @@ def _sample_block_draft_tokens(; symbols: _sample_block_draft_tokens
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py
@@ -41,14 +41,8 @@ def prebuild(
-    setter = getattr(dspark, "set_ancestral_block_override", None)
-    if (
-        why is None
-        and setter is not None
-        and owner is not None
-        and owner is not draw_ancestral_block
diff -- tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py
@@ -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):
+    # Called as DFlashWorker's draft loop calls it, ``logits_refined`` included.
-        draft, logits, draft_hidden_flat, {"first_prev_tokens": anchors}, metadata, 0, 2
+        draft,
+        logits,
+        draft_hidden_flat,
+        {"first_prev_tokens": anchors},
diff -- tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py
@@ -55,7 +55,9 @@ def _sample_block_draft_tokens(
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
