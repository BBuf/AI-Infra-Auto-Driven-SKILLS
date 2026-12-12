# TensorRT-LLM Reflection Beam Model PR Optimization History

## Implementation File Coverage

| File | Git-traced PRs |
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

## PR Coverage Summary

- Git timeline checked through [5ca4b6f85795](https://github.com/NVIDIA/TensorRT-LLM/commit/5ca4b6f8579528218bab3286deb1a70df9c33de8) on 2026-12-12
- Git-traced PRs: 6
- Extra PRs preserved from existing docs: 0
- Total PRs in this document: 6
- File trace command: `git log --first-parent --diff-merges=first-parent --name-only -- <model-files>`
- Diff inventory source: GitHub pull request file metadata and available patch text; generated entries are not manual audits

## Timeline

| Date | PR | State | Title | Main files |
| --- | --- | --- | --- | --- |
| 2026-11-12 | [#21471](https://github.com/NVIDIA/TensorRT-LLM/pull/21471) | merged | [TRTLLM-17360][feat] Add Beam StairCase operators and model components | `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` |
| 2026-11-17 | [#22286](https://github.com/NVIDIA/TensorRT-LLM/pull/22286) | merged | [TRTLLM-17822][refactor] Move modeling_v2 out of _torch/_experimental | `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` |
| 2026-11-19 | [#21472](https://github.com/NVIDIA/TensorRT-LLM/pull/21472) | merged | [TRTLLM-17361][test] Add the consolidated Beam StairCase test suite | `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` |
| 2026-11-30 | [#22656](https://github.com/NVIDIA/TensorRT-LLM/pull/22656) | merged | [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks | `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` |
| 2026-12-02 | [#21473](https://github.com/NVIDIA/TensorRT-LLM/pull/21473) | merged | [TRTLLM-17362][feat] Integrate Beam with standard serving and public evaluation | `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py`, `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` |
| 2026-12-07 | [#23399](https://github.com/NVIDIA/TensorRT-LLM/pull/23399) | merged | [https://nvbugs/7192261][fix] Correct Beam README relative links | `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` |

## Per-PR Diff Audit Cards

### PR #21471 - [TRTLLM-17360][feat] Add Beam StairCase operators and model components

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21471
- Status/date: merged / 2026-11-12
- Trace source: `git log --name-only -- <model-files>` found it through `tests/unittest/_torch/modeling_v2/models/beam/_components/README.md`, `tests/unittest/_torch/modeling_v2/models/beam/_components/__init__.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/__init__.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/__init__.py` and 27 files; associated commits `08b8c22500e2`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 77 files, +9473/-13, 9675 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` added +537/-0 (537 lines); hunks: -0,0 +1,537; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer, touching `config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention`; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py` added +420/-0 (420 lines); hunks: -0,0 +1,420; symbols: matrix_case, _logit, _row, _set_group, touching `matrix_case, _logit, _row`; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` added +350/-0 (350 lines); hunks: -0,0 +1,350; symbols: numerical_state, assert_numerical_controls, numerical_controls, golden, touching `numerical_state, assert_numerical_controls, numerical_controls`; `tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: weight_shapes, _attribute, check_config, BeamSparseBlockBf16Sm103Tp1, touching `weight_shapes, _attribute, check_config`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` added +537/-0 (537 lines); hunks: -0,0 +1,537; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py` added +420/-0 (420 lines); hunks: -0,0 +1,420; symbols: matrix_case, _logit, _row, _set_group
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` added +350/-0 (350 lines); hunks: -0,0 +1,350; symbols: numerical_state, assert_numerical_controls, numerical_controls, golden
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py` added +303/-0 (303 lines); hunks: -0,0 +1,303; symbols: weight_shapes, _attribute, check_config, BeamSparseBlockBf16Sm103Tp1
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py` added +282/-0 (282 lines); hunks: -0,0 +1,282; symbols: weight_shapes, _attribute, check_config, BeamDenseBlockBf16Sm103Tp1
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` added +537/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py` added +420/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py` added +350/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py` added +303/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py` added +282/-0; `tests/unittest/_torch/modeling_v2/models/beam/_dispatch_combine_cases.py` added +226/-0
  - runtime: `tensorrt_llm/_torch/_experimental/modeling_v2/models/beam/ops/moe/beam_grouped_topk_router.py` added +189/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/_router_cases.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_expert/_expert_cases.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/sparse_block/block.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22286 - [TRTLLM-17822][refactor] Move modeling_v2 out of _torch/_experimental

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22286
- Status/date: merged / 2026-11-17
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`, `tensorrt_llm/_torch/modeling_v2/models/beam/__init__.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_constants.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_load.py` and 51 files; associated commits `384ad7fa1c39`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 2094 files, +3235/-3951, 20243 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +18/-22 (40 lines); hunks: -9,10 +9,10; -150,7 +150,7 @@ def test_benign_config_metadata_and_supported_optional_value...; symbols: test_benign_config_metadata_and_supported_optional_values, recipe_specs, test_shared_quantization_shapes_and_exclusions, touching `test_benign_config_metadata_and_supported_optional_values, recipe_specs, test_shared_quantization_shapes_and_exclusions`; `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py` renamed +10/-16 (26 lines); hunks: -42,32 +42,26; `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` renamed +8/-12 (20 lines); hunks: -56,25 +56,21; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/attention/m3_msa_attention.py` renamed +8/-8 (16 lines); hunks: -8,20 +8,20.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +18/-22 (40 lines); hunks: -9,10 +9,10; -150,7 +150,7 @@ def test_benign_config_metadata_and_supported_optional_value...; symbols: test_benign_config_metadata_and_supported_optional_values, recipe_specs, test_shared_quantization_shapes_and_exclusions
  - `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py` renamed +10/-16 (26 lines); hunks: -42,32 +42,26
  - `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` renamed +8/-12 (20 lines); hunks: -56,25 +56,21
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/attention/m3_msa_attention.py` renamed +8/-8 (16 lines); hunks: -8,20 +8,20
  - `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/attention/m3_msa_attention.py` renamed +8/-8 (16 lines); hunks: -8,20 +8,20
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +18/-22; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py` modified +7/-9; `tests/unittest/_torch/modeling_v2/models/beam/_components/six_layer_model/model.py` modified +7/-9
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py` renamed +10/-16; `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py` renamed +8/-12; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp2/ops/attention/m3_msa_attention.py` renamed +8/-8; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp8/ops/attention/m3_msa_attention.py` renamed +8/-8; `tensorrt_llm/_torch/modeling_v2/models/minimax_m3/minimax_m3_nvfp4__sm_107__tp4/ops/attention/m3_msa_attention.py` renamed +6/-8
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/six_layer_model/model.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21472 - [TRTLLM-17361][test] Add the consolidated Beam StairCase test suite

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21472
- Status/date: merged / 2026-11-19
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`, `tensorrt_llm/_torch/modeling_v2/models/beam/_attention.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/component_bf16.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/layout_bf16.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/_tp4/loader_bf16.py` and 48 files; associated commits `2aa5c89f0e4f`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 52 files, +9823/-225, 10576 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` added +865/-0 (865 lines); hunks: -0,0 +1,865; symbols: router_config, ieee_fp32, _execution_state, route_hashes, touching `router_config, ieee_fp32, _execution_state`; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` added +817/-0 (817 lines); hunks: -0,0 +1,817; symbols: block_config, ieee_fp32, compare, release_generated_state, touching `block_config, ieee_fp32, compare`; `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` added +670/-0 (670 lines); hunks: -0,0 +1,670; symbols: fp32_gemm_probe, math_state, ieee_fp32_session, tensor_sha256, touching `fp32_gemm_probe, math_state, ieee_fp32_session`; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py` added +653/-0 (653 lines); hunks: -0,0 +1,653; symbols: model_config, recipe, e2m1, e4m3, touching `model_config, recipe, e2m1`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` added +865/-0 (865 lines); hunks: -0,0 +1,865; symbols: router_config, ieee_fp32, _execution_state, route_hashes
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` added +817/-0 (817 lines); hunks: -0,0 +1,817; symbols: block_config, ieee_fp32, compare, release_generated_state
  - `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` added +670/-0 (670 lines); hunks: -0,0 +1,670; symbols: fp32_gemm_probe, math_state, ieee_fp32_session, tensor_sha256
  - `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py` added +653/-0 (653 lines); hunks: -0,0 +1,653; symbols: model_config, recipe, e2m1, e4m3
  - `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout.py` added +558/-0 (558 lines); hunks: -0,0 +1,558; symbols: model_config, e4m3, bf16_bits_of_float, bf16_value
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` added +865/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` added +817/-0; `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` added +670/-0; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py` added +653/-0; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout.py` added +558/-0; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/_dense_block_reference.py` added +501/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_checkpoint_layout_nvfp4.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #22656 - [None][test] Support to check the compatibility between mocks and production definitions in advisory type checks

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/22656
- Status/date: merged / 2026-11-30
- Trace source: `git log --name-only -- <model-files>` found it through `tests/integration/defs/beam/_components/moe/test_moe.py`, `tests/integration/defs/beam/_components/sparse_block/test_sparse_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` and 6 files; associated commits `6610b4154cb6`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 105 files, +8035/-2093, 12363 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` modified +1/-2 (3 lines); hunks: -31,8 +31,7; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` modified +2/-1 (3 lines); hunks: -35,6 +35,7; -48,7 +49,7; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` modified +2/-1 (3 lines); hunks: -39,6 +39,7; -50,7 +51,7; `tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py` modified +2/-1 (3 lines); hunks: -198,7 +198,8 @@ def test_rejects_provider_outputs_outside_the_contract(; symbols: test_rejects_provider_outputs_outside_the_contract, test_wrapper_matches_source_combination, touching `test_rejects_provider_outputs_outside_the_contract, test_wrapper_matches_source_combination`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` modified +1/-2 (3 lines); hunks: -31,8 +31,7
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` modified +2/-1 (3 lines); hunks: -35,6 +35,7; -48,7 +49,7
  - `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` modified +2/-1 (3 lines); hunks: -39,6 +39,7; -50,7 +51,7
  - `tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py` modified +2/-1 (3 lines); hunks: -198,7 +198,8 @@ def test_rejects_provider_outputs_outside_the_contract(; symbols: test_rejects_provider_outputs_outside_the_contract, test_wrapper_matches_source_combination
  - `tests/integration/defs/beam/_components/moe/test_moe.py` modified +2/-1 (3 lines); hunks: -30,6 +30,7; -40,7 +41,7
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py` modified +1/-2; `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py` modified +2/-1; `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py` modified +2/-1; `tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py` modified +2/-1; `tests/integration/defs/beam/_components/moe/test_moe.py` modified +2/-1; `tests/integration/defs/beam/_components/sparse_block/test_sparse_block.py` modified +2/-1
  - runtime: `tensorrt_llm/_torch/pyexecutor/llm_request.py` modified +8/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/beam/_beam_component_support.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/dense_block/test_dense_block.py`, `tests/unittest/_torch/modeling_v2/models/beam/_components/moe_router/test_router.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_dispatch_combine.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #21473 - [TRTLLM-17362][feat] Integrate Beam with standard serving and public evaluation

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/21473
- Status/date: merged / 2026-12-02
- Trace source: `git log --name-only -- <model-files>` found it through `docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md`, `examples/configs/curated/beam-nvfp4-bf16kv-baseline.yaml`, `tensorrt_llm/_torch/configs/beam.py`, `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`, `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/limits.py` and 31 files; associated commits `d0a6a2763577`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 71 files, +8323/-512, 9577 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py` added +694/-0 (694 lines); hunks: -0,0 +1,694; symbols: beam_rms_norm, beam_rope_cos_sin, _rotate_half, beam_apply_rotary, touching `beam_rms_norm, beam_rope_cos_sin, _rotate_half`; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py` added +481/-0 (481 lines); hunks: -0,0 +1,481; symbols: test_request_rejected_before_batch_execution, test_default_weight_loader_is_refused_explicitly, test_checkpoint_digests_follow_diagnostic_mode, test_cache_allows_estimator_and_short_sequence_geometry, touching `test_request_rejected_before_batch_execution, test_default_weight_loader_is_refused_explicitly, test_checkpoint_digests_follow_diagnostic_mode`; `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +12/-334 (346 lines); hunks: -2,74 +2,23; -100,14 +49,14 @@ def read(buf, fd, offset, length):; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer, touching `config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention`; `tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: test_unsupported_engine_option_is_refused, test_engine_reports_all_refusals_and_accepts_auto_enum, route_setup, test_route_requires_loader_before_reading_checkpoint, touching `test_unsupported_engine_option_is_refused, test_engine_reports_all_refusals_and_accepts_auto_enum, route_setup`.
- Code diff details:
  - `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py` added +694/-0 (694 lines); hunks: -0,0 +1,694; symbols: beam_rms_norm, beam_rope_cos_sin, _rotate_half, beam_apply_rotary
  - `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py` added +481/-0 (481 lines); hunks: -0,0 +1,481; symbols: test_request_rejected_before_batch_execution, test_default_weight_loader_is_refused_explicitly, test_checkpoint_digests_follow_diagnostic_mode, test_cache_allows_estimator_and_short_sequence_geometry
  - `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +12/-334 (346 lines); hunks: -2,74 +2,23; -100,14 +49,14 @@ def read(buf, fd, offset, length):; symbols: config, test_cache_allows_estimator_and_short_sequence_geometry, test_cache_rejects_incompatible_retention, test_prefetch_failure_is_raised_in_consumer
  - `tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py` added +244/-0 (244 lines); hunks: -0,0 +1,244; symbols: test_unsupported_engine_option_is_refused, test_engine_reports_all_refusals_and_accepts_auto_enum, route_setup, test_route_requires_loader_before_reading_checkpoint
  - `tensorrt_llm/_torch/configs/beam.py` added +225/-0 (225 lines); hunks: -0,0 +1,225; symbols: _default_layer_types, _default_mlp_layer_types, _normalize_rope_parameters, BeamConfig
- Key code excerpts:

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

- Extracted files (not manually reviewed):
  - tests: `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py` added +694/-0; `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py` added +481/-0; `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py` modified +12/-334; `tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py` added +244/-0; `tests/unittest/llmapi/test_beam_reasoning_parser.py` added +200/-0
  - runtime: `tensorrt_llm/_torch/configs/beam.py` added +225/-0; `tensorrt_llm/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/modeling.py` added +222/-0; `tensorrt_llm/_torch/modeling_v2/models/beam/routing.py` added +155/-0
- Risk and verification: The selected diff files include tests in `tests/unittest/_torch/modeling_v2/models/beam/_beam_reference.py`, `tests/unittest/_torch/modeling_v2/models/beam/full_model_nvfp4__sm_103__tp4/test_target_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_component_contracts.py`, `tests/unittest/_torch/modeling_v2/models/beam/test_engine_contracts.py`; future changes in this area should rerun those tests plus a minimal launch or accuracy smoke.

### PR #23399 - [https://nvbugs/7192261][fix] Correct Beam README relative links

- Link: https://github.com/NVIDIA/TensorRT-LLM/pull/23399
- Status/date: merged / 2026-12-07
- Trace source: `git log --name-only -- <model-files>` found it through `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`; associated commits `1946bed211e1`
- Extracted diff scope (not a manual audit): GitHub Pull Request files API returned 1 files, +2/-2, 15 readable patch lines; API patches may be truncated or absent; inspect the full diff before using this entry as optimization evidence.
- Motivation: Manual review pending; the PR title and file inventory below are discovery evidence, not an inferred rationale.
- Key implementation inventory (machine-extracted): `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` modified +2/-2 (4 lines); hunks: -25,12 +25,12 @@ The same settings can be supplied to `LLM()`; advanced calle....
- Code diff details:
  - `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` modified +2/-2 (4 lines); hunks: -25,12 +25,12 @@ The same settings can be supplied to `LLM()`; advanced calle...
- Key code excerpts:

```diff
diff -- tensorrt_llm/_torch/modeling_v2/models/beam/README.md
@@ -25,12 +25,12 @@ The same settings can be supplied to `LLM()`; advanced callers may pass an expli
-See the [deployment guide](../../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md)
+See the [deployment guide](../../../../../docs/source/deployment-guide/deployment-guide-for-beam-on-trtllm.md)
-[public evaluator](../../../../../../examples/llm-api/gsm8k_eval/README.md) also
+[public evaluator](../../../../../examples/llm-api/gsm8k_eval/README.md) also
```

- Extracted files (not manually reviewed):
  - runtime: `tensorrt_llm/_torch/modeling_v2/models/beam/README.md` modified +2/-2
- Risk and verification: Runtime changes concentrate in `tensorrt_llm/_torch/modeling_v2/models/beam/README.md`; regression risk is weight loading, parallel sharding, attention/MoE backend selection, and parser output.

## Gap-Closure Notes

- Acceptance rule: every PR card must keep trace source, diff scope, implementation notes, code excerpts, reviewed files, and verification risk.
- If new model files fall outside the current filters, add the file filter first and rerun the same `git log --name-only -- <model-files>` trace.
