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

## PR 覆盖总览

- Git 时间线核对至 [a08399bed391](https://github.com/NVIDIA/TensorRT-LLM/commit/a08399bed39147c05f87b7aefe81bf9f8ecc6ecc)（2026-12-08）
- git 追溯 PR 数: 2
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 2
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-12-04 | [#21693](https://github.com/NVIDIA/TensorRT-LLM/pull/21693) | merged | [None][feat] Mistral Large 4: carry feat/mistral-large-4 onto main | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_tp4_allreduce_fused_rms_kernel.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_103__dep/modeling.py`, `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/mistral_large_4_nvfp4__sm_107__dep/modeling.py` |
| 2026-12-07 | [#23408](https://github.com/NVIDIA/TensorRT-LLM/pull/23408) | merged | [https://nvbugs/7201582][fix] Correct fused FP8 GEMV helper imports | `tensorrt_llm/_torch/modeling_v2/models/mistral_large4/kernels/_fused_fp8_quant_gemv.py` |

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

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
