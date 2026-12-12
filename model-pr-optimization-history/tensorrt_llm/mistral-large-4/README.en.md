# TensorRT-LLM Mistral Large 4 Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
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

## PR Coverage Summary

- Git timeline checked through [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8) on 2026-12-12
- Git-traced PRs: 7
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 7
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) | merged | [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` |
| 2026-12-07 | [#23408](https://github.com/NVIDIA/TensorRT-LLM/pull/23408) | merged | [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py` |
| 2026-12-08 | [#23373](https://github.com/NVIDIA/TensorRT-LLM/pull/23373) | merged | [None][test] Fix Mistral Large 4 GB300 perf-sanity wiring and add AgentX Pareto cases | `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` |
| 2026-12-09 | [#23379](https://github.com/NVIDIA/TensorRT-LLM/pull/23379) | merged | [None][refactor] Complete llmapi/engine_client and executor layering file moves | `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`, `tensorrt_llm/executor/result.py`, `tensorrt_llm/llmapi/engine_client/result.py` |
| 2026-12-10 | [#23124](https://github.com/NVIDIA/TensorRT-LLM/pull/23124) | merged | [None][perf] Shorten decode CUDA graph capture at startup | `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` |
| 2026-12-10 | [#23628](https://github.com/NVIDIA/TensorRT-LLM/pull/23628) | merged | [TRTLLM-18614][feat] Add GenerationExecutorGrpcProxy as a gRPC peer of the ZMQ executor proxy | `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`, `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` |
| 2026-12-11 | [#22263](https://github.com/NVIDIA/TensorRT-LLM/pull/22263) | merged | [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107) | `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` |

## Per-PR Diff Audit Cards

### PR #21693 - [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21693
- Status/date: merged / 2026-12-04
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-mistral-large-4-on-trtllm.md`, `tensorrt_llm/_torch/configs/mistral_large4.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/common.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/draft.py` and 165 files; associated commits `55e235f0637b`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 246 files, +49538/-156, 46432 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0 (4751 lines); `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0 (1779 lines); hunks: -0,0 +1,1779; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2, touching `_prefill_logits_budget, _step_common, _layer_views`; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0 (1759 lines); hunks: -0,0 +1,1759; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2, touching `_prefill_logits_budget, _step_common, _layer_views`; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0 (1719 lines); hunks: -0,0 +1,1719; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state, touching `_layer_views, MistralLarge4TpModelingV2, __init__`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0 (4751 lines)
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0 (1779 lines); hunks: -0,0 +1,1779; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0 (1759 lines); hunks: -0,0 +1,1759; symbols: _prefill_logits_budget, _step_common, _layer_views, MistralLarge4DepModelingV2
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0 (1719 lines); hunks: -0,0 +1,1719; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` added +1674/-0 (1674 lines); hunks: -0,0 +1,1674; symbols: _layer_views, MistralLarge4TpModelingV2, __init__, initialize_dummy_state
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py` added +4751/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py` added +1779/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` added +1759/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__tp/modeling.py` added +1719/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/modeling.py` added +1674/-0; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tep/modeling.py` added +1669/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py` added +1353/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__tp/test_modeling_v2_weight_manifest.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23408 - [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports

- Status/date: merged / 2026-12-07T08:53:39Z

The Mistral Large 4 fused FP8 quantize/GEMV helper still imported Blackwell PTX utilities from their retired package. Both imports follow the relocated kernels package. Import the target module and build its Blackwell specialization before testing GEMV output; the patch changes package resolution.

`from tensorrt_llm._torch.kernels.blackwell.cute_ptx_utils import mma_sync` · [Changed source: `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py`](https://github.com/NVIDIA/TensorRT-LLM/blob/47be4fd2ea4bd7c271560d613c42e7f7b4940d87/tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py) · [Full patch, 15 lines, 1 files, +2/−2](https://github.com/NVIDIA/TensorRT-LLM/pull/23408/files)

### PR #23373 - [None][test] Fix Mistral Large 4 GB300 perf-sanity wiring and add AgentX Pareto cases

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23373
- Status/date: merged / 2026-12-08
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` and 6 files; associated commits `fbf13a49fe09`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 9 files, +416/-3, 497 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0 (65 lines); hunks: -0,0 +1,65; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:.
- Code diff details:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0 (138 lines); hunks: -0,0 +1,138
  - `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0 (65 lines); hunks: -0,0 +1,65
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0 (2 lines); hunks: -71,6 +71,7 @@ worker_config:; -101,6 +102,7 @@ worker_config:
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml` added +138/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml` added +138/-0; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml` added +65/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +2/-0; `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` renamed +1/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con360_ctx2_dep4_gen1_dep8_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_agentx_con64_ctx1_dep4_gen2_tp4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_agentx_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23379 - [None][refactor] Complete llmapi/engine_client and executor layering file moves

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23379
- Status/date: merged / 2026-12-09
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`; associated commits `b2ae439b0d05`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 177 files, +7212/-6233, 16231 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1 (2 lines); hunks: -29,11 +29,11; `tensorrt_llm/executor/result.py` modified +52/-1500 (1552 lines); hunks: -1,1516 +1,68; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__, touching `_SpecDecCounters, CompletionOutput, __getstate__`; `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__, touching `_SpecDecCounters, CompletionOutput, __getstate__`; `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414 (1477 lines); hunks: -1,1418 +1,67; symbols: _is_forwarded_env, MPINodeState, task, is_initialized, touching `_is_forwarded_env, MPINodeState, task`.
- Code diff details:
  - `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1 (2 lines); hunks: -29,11 +29,11
  - `tensorrt_llm/executor/result.py` modified +52/-1500 (1552 lines); hunks: -1,1516 +1,68; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__
  - `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0 (1517 lines); hunks: -0,0 +1,1517; symbols: _SpecDecCounters, CompletionOutput, __getstate__, __setstate__
  - `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414 (1477 lines); hunks: -1,1418 +1,67; symbols: _is_forwarded_env, MPINodeState, task, is_initialized
  - `tensorrt_llm/executor/mpi_session.py` added +1418/-0 (1418 lines); hunks: -0,0 +1,1418; symbols: _is_forwarded_env, MPINodeState, task, is_initialized
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py` modified +1/-1
  - runtime: `tensorrt_llm/executor/result.py` modified +52/-1500; `tensorrt_llm/llmapi/engine_client/result.py` added +1517/-0; `tensorrt_llm/llmapi/mpi_session.py` modified +63/-1414; `tensorrt_llm/executor/mpi_session.py` added +1418/-0; `tensorrt_llm/llmapi/engine_client/ray_executor.py` added +1019/-0; `tensorrt_llm/executor/ray/executor.py` modified +13/-995
- Risk and verification: The selected diff files include tests in `tests/integration/defs/accuracy/test_mistral_large4_disaggregated.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23124 - [None][perf] Shorten decode CUDA graph capture at startup

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23124
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`; associated commits `ef6f0449afa5`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 86 files, +2174/-195, 3601 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1 (2 lines); hunks: -14,7 +14,7 @@ hardware:; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:; `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4 (49 lines); hunks: -38,6 +38,7; -203,7 +204,8; symbols: _build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks, _layer_attention, touching `_build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks`.
- Code diff details:
  - `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1 (2 lines); hunks: -14,7 +14,7 @@ hardware:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:
  - `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1 (2 lines); hunks: -40,7 +40,7 @@ environment:
  - `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4 (49 lines); hunks: -38,6 +38,7; -203,7 +204,8; symbols: _build_step_args, _ctx_uncached_token_indptrs, _indexer_prefill_chunks, _layer_attention
  - `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py` modified +33/-2 (35 lines); hunks: -5647,8 +5647,8 @@ class K3DSparkWorker(SpecWorkerBase):; -6653,6 +6653,37 @@ def _seed_generation_slot(self, slot: int, position: int,...; symbols: K3DSparkWorker, __init__, _seed_generation_slot, _reseed_warmup_generation_slots
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml` modified +1/-1; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1; `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml` modified +1/-1
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/glm_moe_dsa/glm_5_2_nvfp4__sm_103__tep4/modeling.py` modified +45/-4; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/kimi_k3_nvfp4__sm_107__helix16_moetp16ep1/modeling.py` modified +33/-2; `tensorrt_llm/_torch/modeling_v2/models/kimi_k3_vl/dspark/worker.py` modified +31/-0; `tensorrt_llm/_torch/modeling_v2/models/deepseek_v41/ops/residual/hc_mega_boundary.py` modified +10/-5; `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kimi_k31_pro_mxfp4__sm_103__dep/modeling.py` modified +10/-0
- Risk and verification: The selected diff files include tests in `tests/scripts/perf-sanity/aggregated/gb300_mistral_large_4_nvfp4_grace_blackwell.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con1024_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`, `tests/scripts/perf-sanity/disaggregated/gb300_mistral-large-4-nvfp4_8k1k_con64_ctx1_dep4_gen1_dep4_dspark3_ccb-NIXL.yaml`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23628 - [TRTLLM-18614][feat] Add GenerationExecutorGrpcProxy as a gRPC peer of the ZMQ executor proxy

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23628
- Status/date: merged / 2026-12-10
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`; associated commits `48b814138dcb`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 19 files, +5834/-91, 3821 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1 (4 lines); hunks: -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mis...; symbols: test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4, touching `test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4`; `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0 (1 lines); hunks: -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):; symbols: _llm, touching `_llm`; `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0 (2608 lines); `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1 (128 lines); hunks: -49,6 +49,18; -196,7 +208,13 @@ async def __anext__(self) -> DecodedRow:; symbols: _retry_scope_for_phase, __anext__, SessionClient, __init__, touching `_retry_scope_for_phase, __anext__, SessionClient`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1 (4 lines); hunks: -58,7 +58,9 @@ def test_hf_config_lookup_names_the_native_format_only_for_mis...; symbols: test_hf_config_lookup_names_the_native_format_only_for_mistral_large_4
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0 (1 lines); hunks: -66,6 +66,7 @@ def _llm(model_dir, checkpoint_format, generation_config="auto"):; symbols: _llm
  - `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0 (2608 lines)
  - `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1 (128 lines); hunks: -49,6 +49,18; -196,7 +208,13 @@ async def __anext__(self) -> DecodedRow:; symbols: _retry_scope_for_phase, __anext__, SessionClient, __init__
  - `tensorrt_llm/llmapi/engine_client/zmq_wire.py` modified +104/-24 (128 lines); hunks: -26,7 +26,7; -64,6 +64,23; symbols: proxy_decode_raw_frame, finalize_step_responses, _finalize_group
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py` modified +3/-1; `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py` modified +1/-0
  - runtime: `tensorrt_llm/llmapi/engine_client/grpc_proxy.py` added +2608/-0; `tensorrt_llm/llmapi/engine_client/grpc/session.py` modified +127/-1; `tensorrt_llm/llmapi/engine_client/zmq_wire.py` modified +104/-24; `tensorrt_llm/llmapi/llm.py` modified +97/-16; `tensorrt_llm/llmapi/engine_client/executor.py` modified +95/-15; `tensorrt_llm/llmapi/engine_client/grpc/request_mapper.py` modified +63/-9
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_scope.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/test_native_frontend.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22263 - [None][feat] Mass merge back MiniMax-M3.1-Flash runtime optimizations for Rubin (SM107)

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22263
- Status/date: merged / 2026-12-11
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py`, `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`; associated commits `cd49dcbf4497`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 261 files, +15449/-9287, 31396 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9 (11 lines); hunks: -41,14 +41,8 @@ def prebuild(; -58,8 +52,7 @@ def prebuild(; symbols: prebuild, touching `prebuild`; `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1 (10 lines); hunks: -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):; symbols: sample, touching `sample`; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0 (2 lines); hunks: -55,7 +55,9 @@ def _sample_block_draft_tokens(; symbols: _sample_block_draft_tokens, touching `_sample_block_draft_tokens`.
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9 (11 lines); hunks: -41,14 +41,8 @@ def prebuild(; -58,8 +52,7 @@ def prebuild(; symbols: prebuild
  - `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1 (10 lines); hunks: -79,8 +79,16 @@ def sample(refined, spec_metadata, batch_size, *, num_contexts):; symbols: sample
  - `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0 (2 lines); hunks: -55,7 +55,9 @@ def _sample_block_draft_tokens(; symbols: _sample_block_draft_tokens
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/ops/prob1_worker.py` modified +2/-9; `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` modified +2/-0
  - tests: `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py` modified +9/-1
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/mistral_large4/dspark/test_dspark_worker.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
