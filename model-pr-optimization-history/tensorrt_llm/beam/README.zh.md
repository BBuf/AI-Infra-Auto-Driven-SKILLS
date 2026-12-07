# TensorRT-LLM Reflection Beam 模型 PR 优化历史

## 模型实现文件覆盖

| 文件 | git 追溯到的 PR |
| --- | --- |
| `docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/_torch/configs/beam.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286), [#23399](https://github.com/NVIDIA/TensorRT-LLM/pull/23399) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_constants.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_load.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/layout_bf16.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/loader_bf16.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/_validation.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/dispatch_combine.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/component.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/expert.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/layout.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/limits.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/loader.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/model.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/modeling.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/weights.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/activation/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/activation/beam_logit_softcap.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/activation/swiglu_fp32.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/attention/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/attention/beam_neox_rope.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/attention/beam_nope_query_scale.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/attention/beam_output_gate.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/moe/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/moe/beam_dispatch_combine.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/moe/beam_grouped_topk_router.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/norm/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/norm/beam_rmsnorm_fp32.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/residual/__init__.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/ops/residual/beam_depth_residual.py` | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tensorrt_llm/_torch/modeling_v2/models/beam/routing.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/_torch/models/checkpoints/beam/__init__.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/_torch/models/checkpoints/beam/checkpoint_loader.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tensorrt_llm/serve/extensions/beam.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tests/integration/defs/accuracy/modeling_v2/beam/__init__.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tests/integration/defs/accuracy/modeling_v2/beam/full_model_nvfp4__sm_103__tp4/__init__.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tests/integration/defs/accuracy/modeling_v2/beam/full_model_nvfp4__sm_103__tp4/test_accuracy.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tests/integration/defs/beam/README.md` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/__init__.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/__init__.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/moe/__init__.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/moe/_moe_reference.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/moe/moe.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/moe/test_moe.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473), [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) |
| `tests/integration/defs/beam/_components/six_layer_model/__init__.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/six_layer_model/generation.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/six_layer_model/model.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/six_layer_model/test_cached_generation.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/six_layer_model/test_small_model_prefill.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/sparse_block/__init__.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/sparse_block/_sparse_block_reference.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/sparse_block/block.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/integration/defs/beam/_components/sparse_block/test_sparse_block.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473), [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) |
| `tests/integration/defs/beam/test_distributed_loading.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/scripts/beam_component_qa.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473), [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) |
| `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py` | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/README.md` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471), [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/__init__.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/__init__.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/_dense_block_reference.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471), [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473), [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/__init__.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471), [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/expert.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/test_expert.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/__init__.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471), [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/router.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471), [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) |
| `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472), [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473), [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) |
| `tests/unittest/_torch/modeling_v2/models/beam/_dispatch_combine_cases.py` | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471), [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) |
| ... | 30 more files omitted from table; all were used for git tracing. |

## PR 覆盖总览

- Git 时间线核对至 [7a6a9d4fb713](https://github.com/NVIDIA/TensorRT-LLM/commit/7a6a9d4fb7137f52e61e8f981620b260a0f1281d)（2026-12-07）
- git 追溯 PR 数: 6
- 原文档显式引用补充 PR 数: 0
- 当前文档总 PR 数: 6
- 文件追溯命令: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- diff 清单来源: GitHub PR 文件元数据及可取得的补丁；新生成条目不是人工审计

## 时间线

| 日期 | PR | 状态 | 标题 | 主要文件 |
| --- | --- | --- | --- | --- |
| 2026-11-12 | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471) | merged | [TRTLLM-17360][feat] Add Beam StairCase operators and model components | `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` |
| 2026-11-17 | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) | merged | [TRTLLM-17822][refactor] Move modeling_v2 out of _torch/_experimental | `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` |
| 2026-11-19 | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) | merged | [TRTLLM-17361][test] Add the consolidated Beam StairCase test suite | `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` |
| 2026-11-30 | [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) | merged | [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks | `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` |
| 2026-12-02 | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) | merged | [TRTLLM-17362][feat] Integrate Beam with standard serving and public evaluation | `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py`, `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` |
| 2026-12-07 | [#23399](https://github.com/NVIDIA/TensorRT-LLM/pull/23399) | merged | [https://nvbugs/7192261][fix] Correct Beam README relative links | `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` |

## 逐 PR diff 审计卡

### PR #21471 - [TRTLLM-17360][feat] Add Beam StairCase operators and model components

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21471
- 状态/时间: merged / 2026-11-12
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/unittest/_torch/modeling_v2/models/beam/_components/README.md`, `tests/unittest/_torch/modeling_v2/models/beam/_components/__init__.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/__init__.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/__init__.py` 等 27 个文件；关联提交 `08b8c22500e2`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 77 个文件，+9473/-13，可读 patch 9675 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` added +537/-0 (537 lines); hunks: -0,0 +1,537; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer，涉及 `config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention`；`tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py` added +420/-0 (420 lines); hunks: -0,0 +1,420; symbols: matrix_case, _logit, _row, _set_group，涉及 `matrix_case, _logit, _row`；`tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` added +350/-0 (350 lines); hunks: -0,0 +1,350; symbols: numerical_state, assert_numerical_controls, numerical_controls, golden，涉及 `numerical_state, assert_numerical_controls, numerical_controls`；`tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: weight_shapes, _attribute, check_config, BeamSparseBlockBf16Sm103Tp1，涉及 `weight_shapes, _attribute, check_config`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` added +537/-0 (537 lines); hunks: -0,0 +1,537; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py` added +420/-0 (420 lines); hunks: -0,0 +1,420; symbols: matrix_case, _logit, _row, _set_group
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` added +350/-0 (350 lines); hunks: -0,0 +1,350; symbols: numerical_state, assert_numerical_controls, numerical_controls, golden
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: weight_shapes, _attribute, check_config, BeamSparseBlockBf16Sm103Tp1
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py` added +282/-0 (282 lines); hunks: -0,0 +1,282; symbols: weight_shapes, _attribute, check_config, BeamDenseBlockBf16Sm103Tp1
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py
@@ -0,0 +1,537 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CPU component, cache geometry and checkpoint contracts; no engine registration."""
+import ast
+from importlib.util import resolve_name
+from pathlib import Path
diff -- tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py
@@ -0,0 +1,420 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""Inputs and comparison rules shared by the Beam MoE router's tests.
+Everything here is generated on the CPU from fixed seeds, so the bytes a test routes are
+the same on every machine and can be checked against routes captured elsewhere.
+Matrix cases, per seed: a CPU generator seeded with it draws the FP32 router weight
diff -- tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py
@@ -0,0 +1,350 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` added +537/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py` added +420/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` added +350/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py` added +303/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py` added +282/-0; `tests/unittest/_torch/modeling_v2/models/beam/_dispatch_combine_cases.py` added +226/-0
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/beam/ops/moe/beam_grouped_topk_router.py` added +189/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22286 - [TRTLLM-17822][refactor] Move modeling_v2 out of _torch/_experimental

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22286
- 状态/时间: merged / 2026-11-17
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`, `tensorrt_llm/_torch/modeling_v2/models/beam/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_constants.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_load.py` 等 51 个文件；关联提交 `384ad7fa1c39`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 2094 个文件，+3235/-3951，可读 patch 20243 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +18/-22 (40 lines); hunks: -9,10 +9,10; -150,7 +150,7 @@ def test_benign_config_metadata_and_supported_optional_value...; symbols: test_benign_config_metadata_and_supported_optional_values, recipe_specs, test_shared_quantization_shapes_and_exclusions，涉及 `test_benign_config_metadata_and_supported_optional_values, recipe_specs, test_shared_quantization_shapes_and_exclusions`；`tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py` renamed +10/-16 (26 lines); hunks: -42,32 +42,26；`tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` renamed +8/-12 (20 lines); hunks: -56,25 +56,21；`tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/attention/m3_msa_attention.py` renamed +8/-8 (16 lines); hunks: -8,20 +8,20。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +18/-22 (40 lines); hunks: -9,10 +9,10; -150,7 +150,7 @@ def test_benign_config_metadata_and_supported_optional_value...; symbols: test_benign_config_metadata_and_supported_optional_values, recipe_specs, test_shared_quantization_shapes_and_exclusions
  - `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py` renamed +10/-16 (26 lines); hunks: -42,32 +42,26
  - `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` renamed +8/-12 (20 lines); hunks: -56,25 +56,21
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/attention/m3_msa_attention.py` renamed +8/-8 (16 lines); hunks: -8,20 +8,20
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/attention/m3_msa_attention.py` renamed +8/-8 (16 lines); hunks: -8,20 +8,20
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py
@@ -9,10 +9,10 @@
-from tensorrt_llm._torch._experimental.modeling_v2.models import beam
-from tensorrt_llm._torch._experimental.modeling_v2.models.beam._tp4 import layout_bf16 as layout
-from tensorrt_llm._torch._experimental.modeling_v2.models.beam._tp4 import loader_bf16 as loader
-from tensorrt_llm._torch._experimental.modeling_v2.models.beam.full_model_nvfp4__sm_103__tp4.model import (
+from tensorrt_llm._torch.modeling_v2.models import beam
+from tensorrt_llm._torch.modeling_v2.models.beam._tp4 import layout_bf16 as layout
diff -- tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py
@@ -42,32 +42,26 @@
-from tensorrt_llm._torch._experimental.modeling_v2._router_index import (
+from tensorrt_llm._torch.attention.backends.trtllm import TrtllmAttentionMetadata
+from tensorrt_llm._torch.distributed import AllReduce, allgather
+from tensorrt_llm._torch.modeling_v2._router_index import (
-from tensorrt_llm._torch._experimental.modeling_v2.catalog.gemm.cublas_mm import cublas_mm
-from tensorrt_llm._torch._experimental.modeling_v2.catalog.norm.flashinfer_rmsnorm import (
diff -- tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py
@@ -56,25 +56,21 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +18/-22; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py` modified +7/-9; `tests/unittest/_torch/modeling_v2/models/beam/_components/six_layer_model/model.py` modified +7/-9
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py` renamed +10/-16; `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` renamed +8/-12; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/attention/m3_msa_attention.py` renamed +8/-8; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/attention/m3_msa_attention.py` renamed +8/-8; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/attention/m3_msa_attention.py` renamed +6/-8
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/six_layer_model/model.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21472 - [TRTLLM-17361][test] Add the consolidated Beam StairCase test suite

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21472
- 状态/时间: merged / 2026-11-19
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`, `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/layout_bf16.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/loader_bf16.py` 等 48 个文件；关联提交 `2aa5c89f0e4f`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 52 个文件，+9823/-225，可读 patch 10576 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` added +865/-0 (865 lines); hunks: -0,0 +1,865; symbols: router_config, ieee_fp32, _execution_state, route_hashes，涉及 `router_config, ieee_fp32, _execution_state`；`tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` added +817/-0 (817 lines); hunks: -0,0 +1,817; symbols: block_config, ieee_fp32, compare, release_generated_state，涉及 `block_config, ieee_fp32, compare`；`tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` added +670/-0 (670 lines); hunks: -0,0 +1,670; symbols: fp32_gemm_probe, math_state, ieee_fp32_session, tensor_sha256，涉及 `fp32_gemm_probe, math_state, ieee_fp32_session`；`tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py` added +653/-0 (653 lines); hunks: -0,0 +1,653; symbols: model_config, recipe, e2m1, e4m3，涉及 `model_config, recipe, e2m1`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` added +865/-0 (865 lines); hunks: -0,0 +1,865; symbols: router_config, ieee_fp32, _execution_state, route_hashes
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` added +817/-0 (817 lines); hunks: -0,0 +1,817; symbols: block_config, ieee_fp32, compare, release_generated_state
  - `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` added +670/-0 (670 lines); hunks: -0,0 +1,670; symbols: fp32_gemm_probe, math_state, ieee_fp32_session, tensor_sha256
  - `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py` added +653/-0 (653 lines); hunks: -0,0 +1,653; symbols: model_config, recipe, e2m1, e4m3
  - `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout.py` added +558/-0 (558 lines); hunks: -0,0 +1,558; symbols: model_config, e4m3, bf16_bits_of_float, bf16_value
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py
@@ -0,0 +1,865 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GPU tests for the Beam MoE router component of block 3: bf16 / sm_103 / tp1.
+Configuration under test, fixed in ``_router_cases.py``: 256 experts in
+8 groups of 32, 4 groups kept, 8 experts per token, hidden 5120; FP32 router weight and
+correction bias, BF16 already-normalized input; one sm_103 GPU; eager; generated
diff -- tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py
@@ -0,0 +1,817 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""GPU tests for the Beam dense block 0 component: bf16 / sm_103 / tp1.
+Configuration under test: block 0 (sliding attention,
+dense MLP) at hidden 5120, intermediate 20480 and 48 q / 8 kv heads of 128; bf16
+weights and activations with the source model's fp32 steps; one sm_103 GPU; eager,
diff -- tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py
@@ -0,0 +1,670 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` added +865/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` added +817/-0; `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` added +670/-0; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py` added +653/-0; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout.py` added +558/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/_dense_block_reference.py` added +501/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #22656 - [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/22656
- 状态/时间: merged / 2026-11-30
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tests/integration/defs/beam/_components/moe/test_moe.py`, `tests/integration/defs/beam/_components/sparse_block/test_sparse_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` 等 6 个文件；关联提交 `6610b4154cb6`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 105 个文件，+8035/-2093，可读 patch 12363 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` modified +1/-2 (3 lines); hunks: -31,8 +31,7；`tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` modified +2/-1 (3 lines); hunks: -35,6 +35,7; -48,7 +49,7；`tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` modified +2/-1 (3 lines); hunks: -39,6 +39,7; -50,7 +51,7；`tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py` modified +2/-1 (3 lines); hunks: -198,7 +198,8 @@ def test_rejects_provider_outputs_outside_the_contract(; symbols: test_rejects_provider_outputs_outside_the_contract, test_wrapper_matches_source_combination，涉及 `test_rejects_provider_outputs_outside_the_contract, test_wrapper_matches_source_combination`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` modified +1/-2 (3 lines); hunks: -31,8 +31,7
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` modified +2/-1 (3 lines); hunks: -35,6 +35,7; -48,7 +49,7
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` modified +2/-1 (3 lines); hunks: -39,6 +39,7; -50,7 +51,7
  - `tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py` modified +2/-1 (3 lines); hunks: -198,7 +198,8 @@ def test_rejects_provider_outputs_outside_the_contract(; symbols: test_rejects_provider_outputs_outside_the_contract, test_wrapper_matches_source_combination
  - `tests/integration/defs/beam/_components/moe/test_moe.py` modified +2/-1 (3 lines); hunks: -30,6 +30,7; -40,7 +41,7
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py
@@ -31,8 +31,7 @@
-    __extra_import_path__ = ["~/tests/integration/defs"]
-    from beam._components.moe.moe import BeamMoeBf16Sm103Tp1
+    from integration.defs.beam._components.moe.moe import BeamMoeBf16Sm103Tp1
diff -- tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py
@@ -35,6 +35,7 @@
+import importlib
@@ -48,7 +49,7 @@
-    import tensorrt_llm._torch.models.modeling_beam as builtin_beam
+    builtin_beam = importlib.import_module("tensorrt_llm._torch.models.modeling_beam")
diff -- tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py
@@ -39,6 +39,7 @@
+import importlib
@@ -50,7 +51,7 @@
-    import tensorrt_llm._torch.models.modeling_beam as builtin_beam
+    builtin_beam = importlib.import_module("tensorrt_llm._torch.models.modeling_beam")
diff -- tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` modified +1/-2; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` modified +2/-1; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` modified +2/-1; `tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py` modified +2/-1; `tests/integration/defs/beam/_components/moe/test_moe.py` modified +2/-1; `tests/integration/defs/beam/_components/sparse_block/test_sparse_block.py` modified +2/-1
  - runtime: `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #21473 - [TRTLLM-17362][feat] Integrate Beam with standard serving and public evaluation

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/21473
- 状态/时间: merged / 2026-12-02
- 反查来源: `git log --name-only -- <model-files>` 反查到 `docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md`, `examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml`, `tensorrt_llm/_torch/configs/beam.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`, `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/limits.py` 等 31 个文件；关联提交 `d0a6a2763577`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 71 个文件，+8323/-512，可读 patch 9577 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py` added +694/-0 (694 lines); hunks: -0,0 +1,694; symbols: beam_rms_norm, beam_rope_cos_sin, _rotate_half, beam_apply_rotary，涉及 `beam_rms_norm, beam_rope_cos_sin, _rotate_half`；`tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py` added +481/-0 (481 lines); hunks: -0,0 +1,481; symbols: test_request_rejected_before_batch_execution, test_default_weight_loader_is_refused_explicitly, test_checkpoint_digests_follow_diagnostic_mode, test_cache_allows_estimator_and_short_sequence_geometry，涉及 `test_request_rejected_before_batch_execution, test_default_weight_loader_is_refused_explicitly, test_checkpoint_digests_follow_diagnostic_mode`；`tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +12/-334 (346 lines); hunks: -2,74 +2,23; -100,14 +49,14 @@ def read(buf, fd, offset, length):; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer，涉及 `config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention`；`tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: test_unsupported_engine_option_is_refused, test_engine_reports_all_refusals_and_accepts_auto_enum, route_setup, test_route_requires_loader_before_reading_checkpoint，涉及 `test_unsupported_engine_option_is_refused, test_engine_reports_all_refusals_and_accepts_auto_enum, route_setup`。
- 代码 diff 细节:
  - `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py` added +694/-0 (694 lines); hunks: -0,0 +1,694; symbols: beam_rms_norm, beam_rope_cos_sin, _rotate_half, beam_apply_rotary
  - `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py` added +481/-0 (481 lines); hunks: -0,0 +1,481; symbols: test_request_rejected_before_batch_execution, test_default_weight_loader_is_refused_explicitly, test_checkpoint_digests_follow_diagnostic_mode, test_cache_allows_estimator_and_short_sequence_geometry
  - `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +12/-334 (346 lines); hunks: -2,74 +2,23; -100,14 +49,14 @@ def read(buf, fd, offset, length):; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer
  - `tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: test_unsupported_engine_option_is_refused, test_engine_reports_all_refusals_and_accepts_auto_enum, route_setup, test_route_requires_loader_before_reading_checkpoint
  - `tensorrt_llm/_torch/configs/beam.py` added +225/-0 (225 lines); hunks: -0,0 +1,225; symbols: _default_layer_types, _default_mlp_layer_types, _normalize_rope_parameters, BeamConfig
- 关键代码摘录:

```diff
diff -- tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py
@@ -0,0 +1,694 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+#
+# Licensed under the Apache License, Version 2.0 (the "License");
+# you may not use this file except in compliance with the License.
+# You may obtain a copy of the License at
diff -- tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py
@@ -0,0 +1,481 @@
+# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
+# SPDX-License-Identifier: Apache-2.0
+"""CPU contracts for the routed Beam NVFP4 target and its checkpoint loader."""
+__extra_import_path__ = [".."]
+import json
+from collections import OrderedDict
diff -- tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py
@@ -2,74 +2,23 @@
```

- 提取文件（未人工审阅）:
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py` added +694/-0; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py` added +481/-0; `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +12/-334; `tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py` added +244/-0; `tests/unittest/llmapi/test_beam_reasoning_parser.py` added +200/-0
  - runtime: `tensorrt_llm/_torch/configs/beam.py` added +225/-0; `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/modeling.py` added +222/-0; `tensorrt_llm/_torch/modeling_v2/models/beam/routing.py` added +155/-0
- 验证与风险: 选中的变更文件包含测试 `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py`, `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py`；如果继续改同一模型，优先复跑这些测试并补一个最小 launch/accuracy smoke。

### PR #23399 - [https://nvbugs/7192261][fix] Correct Beam README relative links

- 链接: https://github.com/NVIDIA/TensorRT-LLM/pull/23399
- 状态/时间: merged / 2026-12-07
- 反查来源: `git log --name-only -- <model-files>` 反查到 `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`；关联提交 `1946bed211e1`
- 提取的 diff 范围（不是人工审计）: GitHub Pull Request files API 返回 1 个文件，+2/-2，可读 patch 15 行；API patch 可能被截断或缺失，用作优化证据前须人工阅读完整 diff。
- 动机: 待人工核验；标题和文件清单仅供发现 PR，不构成已核验的动机。
- 实现变更清单（机器提取）: `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` modified +2/-2 (4 lines); hunks: -25,12 +25,12 @@ The same settings can be supplied to `LLM()`; advanced calle...。
- 代码 diff 细节:
  - `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` modified +2/-2 (4 lines); hunks: -25,12 +25,12 @@ The same settings can be supplied to `LLM()`; advanced calle...
- 关键代码摘录:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/beam/README.md
@@ -25,12 +25,12 @@ The same settings can be supplied to `LLM()`; advanced callers may pass an expli
-See the [deployment guide](../../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md)
+See the [deployment guide](../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md)
-[public evaluator](../../../../../../examples/llm-api/gsm8k_eval/README.md) also
+[public evaluator](../../../../../examples/llm-api/gsm8k_eval/README.md) also
```

- 提取文件（未人工审阅）:
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` modified +2/-2
- 验证与风险: runtime 路径改动集中在 `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`；风险点是权重加载、并行切分、attention/MoE 后端和 parser 输出，需要至少做一次真实 checkpoint 或等价 mock smoke。

## 补漏结论

- 验收规则: 每个 PR 卡片必须保留反查来源、diff 范围、实现要点、代码摘录、已读文件和验证风险。
- 如果新模型文件落在当前过滤规则之外，先补文件过滤规则，再重新执行本轮 `git log --name-only -- <model-files>` 追溯。
