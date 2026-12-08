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
| `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/dspark/worker.py` | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) |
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
| ... | 85 more files omitted from table; all were used for git tracing. |

## PR Coverage Summary

- Git timeline checked through [a08399bed391](https://github.com/NVIDIA/TensorRT-LLM/commit/a08399bed39147c05f87b7aefe81bf9f8ecc6ecc) on 2026-12-08
- Git-traced PRs: 2
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 2
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) | merged | [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` |
| 2026-12-07 | [#23408](https://github.com/NVIDIA/TensorRT-LLM/pull/23408) | merged | [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py` |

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

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
